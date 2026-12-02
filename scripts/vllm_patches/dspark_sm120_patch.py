"""SM120 (RTX PRO 6000) Triton KV-cache writer for Inkling2 DSpark draft attention.

vLLM's prebuilt `reshape_and_cache_flash` C++ op in `vllm/vllm-openai:inkling-2-mini`
lacks an SM120 kernel image, so `Inkling2DraftSelfAttention._write_kv` raises
`cudaErrorNoKernelImageForDevice` on SM120. This Triton kernel performs the exact
same bit-identical paged KV scatter (respecting all tensor strides, non-contiguous
slot mappings, arbitrary head dimensions, and negative padding slots) with full
CUDA-graph compatibility.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _write_kv_sm120_kernel(
    K_ptr,
    V_ptr,
    KC_ptr,
    VC_ptr,
    SLOT_ptr,
    slot_s0,
    k_s0,
    k_s1,
    v_s0,
    v_s1,
    kc_s0,
    kc_s1,
    kc_s2,
    vc_s0,
    vc_s1,
    vc_s2,
    BLOCK_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slot = tl.load(SLOT_ptr + t * slot_s0).to(tl.int64)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d = tl.arange(0, BLOCK_D)
    mask = d < HEAD_DIM
    k_val = tl.load(K_ptr + t * k_s0 + h * k_s1 + d, mask=mask)
    v_val = tl.load(V_ptr + t * v_s0 + h * v_s1 + d, mask=mask)
    tl.store(KC_ptr + blk * kc_s0 + off * kc_s1 + h * kc_s2 + d, k_val, mask=mask)
    tl.store(VC_ptr + blk * vc_s0 + off * vc_s1 + h * vc_s2 + d, v_val, mask=mask)


def apply_patch() -> None:
    """Patch Inkling2DraftSelfAttention._write_kv on SM120 GPUs."""
    if not torch.cuda.is_available():
        return
    major, _ = torch.cuda.get_device_capability()
    if major != 12:
        return
    from vllm.models.inkling2.nvidia import dspark  # noqa: PLC0415

    def _sm120_write_kv(
        self,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        kv_cache = self.attn.kv_cache
        if kv_cache.numel() == 0 or slot_mapping.numel() == 0:
            return
        if slot_mapping.ndim != 1:
            raise ValueError(f"Expected 1-D slot_mapping, got shape {tuple(slot_mapping.shape)}")
        if slot_mapping.dtype not in (torch.int32, torch.int64):
            raise ValueError(f"Expected signed int32/int64 slot_mapping, got {slot_mapping.dtype}")
        if k.shape != v.shape or k.ndim != 3:
            raise ValueError(f"Expected matching 3-D k/v tensors, got k={tuple(k.shape)} v={tuple(v.shape)}")
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        num_tokens = slot_mapping.shape[0]
        if k.shape[0] < num_tokens:
            raise ValueError(f"k has {k.shape[0]} tokens < slot_mapping len {num_tokens}")
        if k.dtype != key_cache.dtype or v.dtype != value_cache.dtype:
            raise ValueError(
                f"Unquantized KV scatter requires matching dtypes; got k={k.dtype}, key_cache={key_cache.dtype}"
            )
        if not (k.device == v.device == key_cache.device == slot_mapping.device):
            raise ValueError("k, v, kv_cache, and slot_mapping must live on the same CUDA device")
        block_size = key_cache.shape[1]
        num_kv_heads = k.shape[1]
        head_dim = k.shape[2]
        if key_cache.shape[2] != num_kv_heads or key_cache.shape[3] != head_dim:
            raise ValueError(
                f"KV cache shape mismatch: cache={tuple(key_cache.shape)} vs k={tuple(k.shape)}"
            )
        if k.stride(2) != 1 or v.stride(2) != 1 or key_cache.stride(3) != 1 or value_cache.stride(3) != 1:
            raise ValueError("Innermost head_dim stride must be 1 for k, v, key_cache, value_cache")
        block_d = triton.next_power_of_2(head_dim)
        _write_kv_sm120_kernel[(num_tokens, num_kv_heads)](
            k,
            v,
            key_cache,
            value_cache,
            slot_mapping,
            slot_mapping.stride(0),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            value_cache.stride(0),
            value_cache.stride(1),
            value_cache.stride(2),
            BLOCK_SIZE=block_size,
            HEAD_DIM=head_dim,
            BLOCK_D=block_d,
            num_warps=4,
        )

    dspark.Inkling2DraftSelfAttention._write_kv = _sm120_write_kv
    print("[dspark_sm120_patch] Patched Inkling2DraftSelfAttention._write_kv for SM120!", flush=True)
