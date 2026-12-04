"""``torch.nn.functional.grouped_mm`` with a backward that materializes the broadcast (zero-stride) grads SM100+
rejects (``"Invalid strides/sizes, got [0, 0, 0]"``), offsets cast to the int32 the kernel requires, and a
zero-host-sync persistent Triton 2D×3D grouped GEMM on SM120+ (Blackwell workstation GPUs where PyTorch's
``GroupMM.cu`` lacks a native CUTLASS kernel and otherwise falls back to a serial per-expert host-sync loop)."""

from __future__ import annotations

import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from torch.autograd import Function

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except Exception:  # pragma: no cover - CPU-only environments without triton
    triton = None
    tl = None
    _HAS_TRITON = False

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128


@lru_cache(maxsize=16)
def _device_sm_info(device_index: int) -> tuple[int, int]:
    props = torch.cuda.get_device_properties(device_index)
    return int(props.major), int(props.multi_processor_count)


def _triton_grouped_mm_enabled(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    override = os.environ.get("HALO_TRITON_GROUPED_MM")
    if override is not None:
        return override.strip().lower() not in ("0", "false", "no", "off", "")
    major, _ = _device_sm_info(device.index if device.index is not None else torch.cuda.current_device())
    # PyTorch GroupMM.cu has native CUTLASS kernels on SM90 (Hopper) and SM100/103 (datacenter Blackwell),
    # but falls back to a serial per-expert DtoH-sync loop on SM120+ (RTX PRO 6000 / GeForce Blackwell).
    return major >= 12


if _HAS_TRITON:

    @triton.jit
    def _grouped_gemm_2d3d_kernel(
        A_ptr,
        B_ptr,
        C_ptr,
        Offs_ptr,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        E,
        N,
        K,
        NUM_SMS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        tile_idx = pid
        tile_base = 0
        prev_end = 0

        for e in range(E):
            end = tl.load(Offs_ptr + e)
            m_e = end - prev_end
            if m_e > 0:
                num_m_tiles = tl.cdiv(m_e, BLOCK_M)
                num_tiles_e = num_m_tiles * num_n_tiles
                while tile_idx >= tile_base and tile_idx < tile_base + num_tiles_e:
                    local_tile = tile_idx - tile_base
                    num_in_group = GROUP_M * num_n_tiles
                    group_id = local_tile // num_in_group
                    first_m = group_id * GROUP_M
                    group_size_m = tl.minimum(num_m_tiles - first_m, GROUP_M)
                    rem = local_tile % num_in_group
                    tm = first_m + (rem % group_size_m)
                    tn = rem // group_size_m

                    offs_m = prev_end + tm * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = tn * BLOCK_N + tl.arange(0, BLOCK_N)
                    mask_m = offs_m < end
                    mask_n = offs_n < N

                    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    b_e_ptr = B_ptr + e * stride_be
                    for k0 in range(0, K, BLOCK_K):
                        offs_k = k0 + tl.arange(0, BLOCK_K)
                        if EVEN_K:
                            a = tl.load(
                                A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                                mask=mask_m[:, None],
                                other=0.0,
                            )
                            b = tl.load(
                                b_e_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                                mask=mask_n[None, :],
                                other=0.0,
                            )
                        else:
                            mask_k = offs_k < K
                            a = tl.load(
                                A_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak,
                                mask=mask_m[:, None] & mask_k[None, :],
                                other=0.0,
                            )
                            b = tl.load(
                                b_e_ptr + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
                                mask=mask_k[:, None] & mask_n[None, :],
                                other=0.0,
                            )
                        acc = tl.dot(a, b, acc)

                    tl.store(
                        C_ptr + offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn,
                        acc.to(C_ptr.dtype.element_ty),
                        mask=mask_m[:, None] & mask_n[None, :],
                    )
                    tile_idx += NUM_SMS
                tile_base += num_tiles_e
            prev_end = end


def _triton_grouped_mm_2d3d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    M, K = mat_a.shape
    E, _, N = mat_b.shape
    out = torch.empty((M, N), device=mat_a.device, dtype=mat_a.dtype)
    if M == 0 or E == 0 or N == 0:
        return out
    if K == 0:
        out.zero_()
        return out

    offs_c = offs if offs.is_contiguous() else offs.contiguous()
    dev_idx = mat_a.device.index if mat_a.device.index is not None else torch.cuda.current_device()
    _, num_sms = _device_sm_info(dev_idx)

    avg_m = M // E
    block_m = 64 if avg_m < 160 else 128
    if N >= 2048:
        block_n, num_warps = 256, 8
    elif N >= 128:
        block_n, num_warps = 128, 8 if block_m == 128 else 4
    else:
        block_n, num_warps = 64, 4
    block_k = 64 if K >= 64 else 32
    even_k = (K % block_k) == 0

    _grouped_gemm_2d3d_kernel[(num_sms,)](
        mat_a,
        mat_b,
        out,
        offs_c,
        mat_a.stride(0),
        mat_a.stride(1),
        mat_b.stride(0),
        mat_b.stride(1),
        mat_b.stride(2),
        out.stride(0),
        out.stride(1),
        E,
        N,
        K,
        NUM_SMS=num_sms,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=4,
        EVEN_K=even_k,
        num_warps=num_warps,
        num_stages=3,
    )
    return out


def _dispatch_grouped_mm(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor:
    if (
        offs is not None
        and mat_a.ndim == 2
        and mat_b.ndim == 3
        and offs.ndim == 1
        and mat_a.dtype == mat_b.dtype
        and mat_a.dtype in (torch.bfloat16, torch.float16)
        and mat_a.shape[1] == mat_b.shape[1]
        and mat_b.shape[0] == offs.shape[0]
        and _triton_grouped_mm_enabled(mat_a.device)
    ):
        return _triton_grouped_mm_2d3d(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = _dispatch_grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = F.grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return _dispatch_grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)
