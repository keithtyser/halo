"""Unit and numerical parity tests for Inkling-2-Mini fused Triton kernels and SM120 Triton grouped_mm."""

from __future__ import annotations

import os
import pytest
import torch
import torch.nn.functional as F

from halo.kernels.grouped_mm import grouped_mm
from halo.kernels.inkling2_fused import (
    fused_attn_res,
    fused_dual_rmsnorm_cat,
    fused_message_mix,
    fused_softcapped_swiglu,
    fused_softcapped_swiglu_packed,
)


def _eager_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, cg: float, cu: float) -> torch.Tensor:
    dt = gate.dtype
    gf, uf = gate.float(), up.float()
    return (torch.tanh(gf / cg) * cg * torch.sigmoid(gf) * torch.tanh(uf / cu) * cu).to(dt)


def _eager_attn_res(block_states: torch.Tensor, partial: torch.Tensor, queries: torch.Tensor, eps: float) -> torch.Tensor:
    stacked = torch.cat([block_states, partial.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.pow(2).mean(-1, keepdim=True) + eps)
    h = stacked.shape[-1]
    q = queries.float()
    w = (stacked @ q.T * (h**-0.5)).softmax(dim=-2)
    return w.transpose(-1, -2) @ stacked


def test_softcapped_swiglu_cpu_fallback():
    torch.manual_seed(0)
    gu = torch.randn(4, 16, 64, dtype=torch.bfloat16)
    g, u = gu.chunk(2, dim=-1)
    ref = _eager_softcapped_swiglu(g, u, 4.0, 25.0)
    out_split = fused_softcapped_swiglu(g, u, 4.0, 25.0)
    out_packed = fused_softcapped_swiglu_packed(gu, 4.0, 25.0)
    assert torch.equal(out_split, ref)
    assert torch.equal(out_packed, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_softcapped_swiglu_cuda_fwd_bwd_parity():
    torch.manual_seed(1)
    gu = torch.randn(2, 512, 2304, device="cuda", dtype=torch.bfloat16) * 2.0
    dy = torch.randn(2, 512, 1152, device="cuda", dtype=torch.bfloat16)

    gu0 = gu.clone().requires_grad_(True)
    g0, u0 = gu0.chunk(2, dim=-1)
    y0 = _eager_softcapped_swiglu(g0, u0, 4.0, 25.0)
    y0.backward(dy)

    gu1 = gu.clone().requires_grad_(True)
    y1 = fused_softcapped_swiglu_packed(gu1, 4.0, 25.0)
    y1.backward(dy)

    assert (y0 - y1).abs().max().item() <= 1e-2
    assert F.cosine_similarity(gu0.grad.float().flatten().unsqueeze(0), gu1.grad.float().flatten().unsqueeze(0)).item() > 0.99999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("K", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("Q", [1, 3, 4])
def test_attn_res_cuda_fwd_bwd_parity(K: int, Q: int):
    torch.manual_seed(10 * K + Q)
    B, T, H = 1, 128, 2304
    eps = 1e-6
    blocks = torch.randn(B, T, K, H, device="cuda", dtype=torch.bfloat16)
    partial = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    queries = torch.randn(Q, H, device="cuda", dtype=torch.float32) * 0.2
    do = torch.randn(B, T, Q, H, device="cuda", dtype=torch.float32)

    b0, p0, q0 = [x.clone().requires_grad_(True) for x in (blocks, partial, queries)]
    o0 = _eager_attn_res(b0, p0, q0, eps)
    o0.backward(do)

    b1, p1, q1 = [x.clone().requires_grad_(True) for x in (blocks, partial, queries)]
    o1 = fused_attn_res(b1, p1, q1, eps=eps)
    o1.backward(do)

    assert (o0 - o1).abs().max().item() < 1e-4
    assert F.cosine_similarity(p0.grad.float().flatten().unsqueeze(0), p1.grad.float().flatten().unsqueeze(0)).item() > 0.99995
    if K == 0:
        assert q0.grad.abs().max().item() < 1e-6 and q1.grad.abs().max().item() < 1e-6
    else:
        assert F.cosine_similarity(q0.grad.float().flatten().unsqueeze(0), q1.grad.float().flatten().unsqueeze(0)).item() > 0.99995
        assert F.cosine_similarity(b0.grad.float().flatten().unsqueeze(0), b1.grad.float().flatten().unsqueeze(0)).item() > 0.99995


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_message_gate_ops_cuda_fwd_bwd_parity():
    torch.manual_seed(7)
    B, T, H = 1, 256, 2304
    eps = 1e-6
    h = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    m = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(B, T, 2 * H, device="cuda", dtype=torch.bfloat16)

    def rms(x):
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)

    h0, m0 = h.clone().requires_grad_(True), m.clone().requires_grad_(True)
    y0 = torch.cat([rms(h0), rms(m0)], dim=-1).to(torch.bfloat16)
    y0.backward(dy)

    h1, m1 = h.clone().requires_grad_(True), m.clone().requires_grad_(True)
    y1 = fused_dual_rmsnorm_cat(h1, m1, eps, torch.bfloat16)
    y1.backward(dy)

    assert (y0 - y1).abs().mean().item() < 1e-5
    assert F.cosine_similarity(h0.grad.float().flatten().unsqueeze(0), h1.grad.float().flatten().unsqueeze(0)).item() > 0.99999
    assert F.cosine_similarity(m0.grad.float().flatten().unsqueeze(0), m1.grad.float().flatten().unsqueeze(0)).item() > 0.99999

    f_raw = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    m_raw = torch.randn(B, T, H, device="cuda", dtype=torch.bfloat16)
    do = torch.randn(B, T, H, device="cuda", dtype=torch.float32)

    h0, m0, f0, g0 = [x.clone().requires_grad_(True) for x in (h, m, f_raw, m_raw)]
    o0 = (1.0 - torch.tanh(f0.float())) * h0.float() + torch.tanh(g0.float()) * m0.float()
    o0.backward(do)

    h1, m1, f1, g1 = [x.clone().requires_grad_(True) for x in (h, m, f_raw, m_raw)]
    o1 = fused_message_mix(h1, m1, f1, g1)
    o1.backward(do)

    assert (o0 - o1).abs().max().item() < 1e-5
    for a, b in ((h0.grad, h1.grad), (m0.grad, m1.grad), (f0.grad, f1.grad), (g0.grad, g1.grad)):
        assert F.cosine_similarity(a.float().flatten().unsqueeze(0), b.float().flatten().unsqueeze(0)).item() > 0.99999


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("M,K,N", [(0, 256, 256), (4096, 2304, 2304), (4096, 1152, 2304), (1024, 144, 192)])
def test_triton_grouped_mm_2d3d_parity(M: int, K: int, N: int, monkeypatch):
    torch.manual_seed(123)
    E = 16
    if M == 0:
        offs = torch.zeros(E, device="cuda", dtype=torch.int32)
    else:
        probs = torch.linspace(0.0, 1.0, E, device="cuda") ** 2
        probs[0] = 0.0
        probs[E // 2] = 0.0
        probs[-1] = 0.0
        counts = torch.multinomial(probs, M, replacement=True).bincount(minlength=E)
        offs = counts.cumsum(0).to(torch.int32)

    a = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * 0.2
    b = torch.randn(E, K, N, device="cuda", dtype=torch.bfloat16) * 0.2
    dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16) * 0.2

    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "0")
    a0 = a.clone().requires_grad_(True)
    y0 = grouped_mm(a0, b, offs=offs)
    if M > 0:
        y0.backward(dy)

    monkeypatch.setenv("HALO_TRITON_GROUPED_MM", "1")
    a1 = a.clone().requires_grad_(True)
    y1 = grouped_mm(a1, b, offs=offs)
    if M > 0:
        y1.backward(dy)

    assert y0.shape == y1.shape == (M, N)
    if M > 0:
        assert F.cosine_similarity(y0.float().flatten().unsqueeze(0), y1.float().flatten().unsqueeze(0)).item() > 0.99999
        assert F.cosine_similarity(a0.grad.float().flatten().unsqueeze(0), a1.grad.float().flatten().unsqueeze(0)).item() > 0.99999
