"""SM120 (RTX PRO 6000) Triton KV-cache writer for Inkling2 DSpark draft attention.

vLLM's prebuilt `reshape_and_cache_flash` C++ op in `vllm/vllm-openai:inkling-2-mini`
lacks an SM120 kernel image, so `Inkling2DraftSelfAttention._write_kv` raises
`cudaErrorNoKernelImageForDevice` on SM120. This Triton kernel performs the exact
same bit-identical paged KV scatter (respecting strides and slot_mapping < 0) with
full CUDA-graph compatibility.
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
):
    t = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    slot = tl.load(SLOT_ptr + t).to(tl.int64)
    if slot < 0:
        return
    blk = slot // BLOCK_SIZE
    off = slot % BLOCK_SIZE
    d = tl.arange(0, HEAD_DIM)
    k_val = tl.load(K_ptr + t * k_s0 + h * k_s1 + d)
    v_val = tl.load(V_ptr + t * v_s0 + h * v_s1 + d)
    tl.store(KC_ptr + blk * kc_s0 + off * kc_s1 + h * kc_s2 + d, k_val)
    tl.store(VC_ptr + blk * vc_s0 + off * vc_s1 + h * vc_s2 + d, v_val)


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
        key_cache, value_cache = kv_cache.transpose(1, 2).split(self.head_dim, dim=-1)
        num_tokens = slot_mapping.shape[0]
        block_size = key_cache.shape[1]
        num_kv_heads = k.shape[1]
        head_dim = k.shape[2]
        assert k.stride(2) == 1 and v.stride(2) == 1
        assert key_cache.stride(3) == 1 and value_cache.stride(3) == 1
        _write_kv_sm120_kernel[(num_tokens, num_kv_heads)](
            k,
            v,
            key_cache,
            value_cache,
            slot_mapping,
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
            num_warps=4,
        )

    dspark.Inkling2DraftSelfAttention._write_kv = _sm120_write_kv
    print("[dspark_sm120_patch] Patched Inkling2DraftSelfAttention._write_kv for SM120!", flush=True)
