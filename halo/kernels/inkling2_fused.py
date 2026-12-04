"""Fused Triton kernels for Inkling 2 / Inkling-2-Mini hot FP32/elementwise ops.

Exact FP32 arithmetic matching upstream transformers (within <= 1 BF16 ULP), eliminating
eager multi-pass FP32 HBM allocations in:
  1. Inkling2SoftcappedSwiGLU (forward + analytical backward, packed [N, 2M] or split (g, u))
  2. Inkling2BlockAttentionResidual / Inkling2LoopBlockAttentionResidual
  3. Inkling2LoopMessageAttentionResidual
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

try:
    from triton.language.extra.cuda import libdevice as _libdevice
except Exception:
    _libdevice = None


# ---------------------------------------------------------------------------
# 1. Fused SoftcappedSwiGLU:
#    y = bf16( c_g * tanh(g / c_g) * sigmoid(g) * c_u * tanh(u / c_u) )
# ---------------------------------------------------------------------------

@triton.jit
def _softcapped_swiglu_fwd_kernel(
    G_ptr,
    U_ptr,
    Y_ptr,
    stride_g_row,
    stride_u_row,
    stride_y_row,
    M,
    inv_cg: tl.constexpr,
    cg: tl.constexpr,
    inv_cu: tl.constexpr,
    cu: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M

    g = tl.load(G_ptr + row * stride_g_row + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + row * stride_u_row + offs, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * inv_cg)
    tu = tl.extra.cuda.libdevice.tanh(u * inv_cu)
    sig = tl.sigmoid(g)
    y = (cg * tg) * sig * (cu * tu)

    tl.store(Y_ptr + row * stride_y_row + offs, y.to(Y_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softcapped_swiglu_bwd_kernel(
    G_ptr,
    U_ptr,
    DY_ptr,
    DG_ptr,
    DU_ptr,
    stride_g_row,
    stride_u_row,
    stride_dy_row,
    stride_dg_row,
    stride_du_row,
    M,
    inv_cg: tl.constexpr,
    cg: tl.constexpr,
    inv_cu: tl.constexpr,
    cu: tl.constexpr,
    BLOCK_M: tl.constexpr,
):
    row = tl.program_id(0)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK_M + tl.arange(0, BLOCK_M)
    mask = offs < M

    g = tl.load(G_ptr + row * stride_g_row + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U_ptr + row * stride_u_row + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY_ptr + row * stride_dy_row + offs, mask=mask, other=0.0).to(tl.float32)

    tg = tl.extra.cuda.libdevice.tanh(g * inv_cg)
    tu = tl.extra.cuda.libdevice.tanh(u * inv_cu)
    sig = tl.sigmoid(g)

    ag = cg * tg
    au = cu * tu
    dtg = 1.0 - tg * tg
    dtu = 1.0 - tu * tu

    dg = dy * (dtg * sig + ag * sig * (1.0 - sig)) * au
    du = dy * (ag * sig) * dtu

    tl.store(DG_ptr + row * stride_dg_row + offs, dg.to(DG_ptr.dtype.element_ty), mask=mask)
    tl.store(DU_ptr + row * stride_du_row + offs, du.to(DU_ptr.dtype.element_ty), mask=mask)


def _swiglu_block_m(M: int) -> int:
    if M >= 256:
        return 256
    return max(32, triton.next_power_of_2(M))


class _FusedSoftcappedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, up: torch.Tensor, cg: float, cu: float) -> torch.Tensor:
        orig_shape = gate.shape
        M = orig_shape[-1]
        g2 = gate.reshape(-1, M)
        u2 = up.reshape(-1, M)
        if g2.stride(-1) != 1:
            g2 = g2.contiguous()
        if u2.stride(-1) != 1:
            u2 = u2.contiguous()
        N = g2.shape[0]
        y = torch.empty((N, M), device=g2.device, dtype=g2.dtype)
        if N > 0 and M > 0:
            BLOCK_M = _swiglu_block_m(M)
            grid = (N, triton.cdiv(M, BLOCK_M))
            _softcapped_swiglu_fwd_kernel[grid](
                g2, u2, y,
                g2.stride(0), u2.stride(0), y.stride(0),
                M,
                1.0 / cg, cg, 1.0 / cu, cu,
                BLOCK_M=BLOCK_M,
                num_warps=4,
            )
        ctx.save_for_backward(g2, u2)
        ctx.orig_shape = orig_shape
        ctx.cg = cg
        ctx.cu = cu
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        g2, u2 = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        M = orig_shape[-1]
        N = g2.shape[0]
        dy2 = grad_output.reshape(-1, M)
        if dy2.stride(-1) != 1:
            dy2 = dy2.contiguous()
        dg = torch.empty((N, M), device=g2.device, dtype=g2.dtype)
        du = torch.empty((N, M), device=u2.device, dtype=u2.dtype)
        if N > 0 and M > 0:
            BLOCK_M = _swiglu_block_m(M)
            grid = (N, triton.cdiv(M, BLOCK_M))
            _softcapped_swiglu_bwd_kernel[grid](
                g2, u2, dy2, dg, du,
                g2.stride(0), u2.stride(0), dy2.stride(0), dg.stride(0), du.stride(0),
                M,
                1.0 / ctx.cg, ctx.cg, 1.0 / ctx.cu, ctx.cu,
                BLOCK_M=BLOCK_M,
                num_warps=4,
            )
        return dg.view(orig_shape), du.view(orig_shape), None, None


class _FusedSoftcappedSwiGLUPacked(torch.autograd.Function):
    """Fused SoftcappedSwiGLU directly on [..., 2M] gate_up, returning [..., M] and writing [..., 2M] grad."""

    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, cg: float, cu: float) -> torch.Tensor:
        orig_shape = gate_up.shape
        M2 = orig_shape[-1]
        M = M2 // 2
        gu2 = gate_up.reshape(-1, M2)
        if gu2.stride(-1) != 1:
            gu2 = gu2.contiguous()
        N = gu2.shape[0]
        g2 = gu2[:, :M]
        u2 = gu2[:, M:]
        y = torch.empty((N, M), device=gu2.device, dtype=gu2.dtype)
        if N > 0 and M > 0:
            BLOCK_M = _swiglu_block_m(M)
            grid = (N, triton.cdiv(M, BLOCK_M))
            _softcapped_swiglu_fwd_kernel[grid](
                g2, u2, y,
                g2.stride(0), u2.stride(0), y.stride(0),
                M,
                1.0 / cg, cg, 1.0 / cu, cu,
                BLOCK_M=BLOCK_M,
                num_warps=4,
            )
        ctx.save_for_backward(gu2)
        ctx.orig_shape = orig_shape
        ctx.cg = cg
        ctx.cu = cu
        return y.view(*orig_shape[:-1], M)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (gu2,) = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        M2 = orig_shape[-1]
        M = M2 // 2
        N = gu2.shape[0]
        dy2 = grad_output.reshape(-1, M)
        if dy2.stride(-1) != 1:
            dy2 = dy2.contiguous()
        dgu = torch.empty((N, M2), device=gu2.device, dtype=gu2.dtype)
        if N > 0 and M > 0:
            BLOCK_M = _swiglu_block_m(M)
            grid = (N, triton.cdiv(M, BLOCK_M))
            g2 = gu2[:, :M]
            u2 = gu2[:, M:]
            dg = dgu[:, :M]
            du = dgu[:, M:]
            _softcapped_swiglu_bwd_kernel[grid](
                g2, u2, dy2, dg, du,
                g2.stride(0), u2.stride(0), dy2.stride(0), dg.stride(0), du.stride(0),
                M,
                1.0 / ctx.cg, ctx.cg, 1.0 / ctx.cu, ctx.cu,
                BLOCK_M=BLOCK_M,
                num_warps=4,
            )
        return dgu.view(orig_shape), None, None


def fused_softcapped_swiglu(gate: torch.Tensor, up: torch.Tensor, cg: float, cu: float) -> torch.Tensor:
    if not gate.is_cuda or _libdevice is None:
        dt = gate.dtype
        gf, uf = gate.float(), up.float()
        return (torch.tanh(gf / cg) * cg * torch.sigmoid(gf) * torch.tanh(uf / cu) * cu).to(dt)
    return _FusedSoftcappedSwiGLU.apply(gate, up, float(cg), float(cu))


def fused_softcapped_swiglu_packed(gate_up: torch.Tensor, cg: float, cu: float) -> torch.Tensor:
    if not gate_up.is_cuda or _libdevice is None:
        g, u = gate_up.chunk(2, dim=-1)
        return fused_softcapped_swiglu(g, u, cg, cu)
    return _FusedSoftcappedSwiGLUPacked.apply(gate_up, float(cg), float(cu))


# ---------------------------------------------------------------------------
# 2. Fused Block/Message Attention Residual (100% register-safe, zero W-read hazard):
#    Given block_states [N, K, H], partial [N, H], queries [Q, H], eps:
#      S_m = RMSNorm(block_m) for m = 0..K-1, S_K = RMSNorm(partial)   (M = K + 1)
#      w[q, m] = softmax_m( (S_m . query[q]) * H^{-0.5} )
#      out[n, q, :] = sum_m w[q, m] * S_m[n, :]   (in fp32, matching upstream)
# ---------------------------------------------------------------------------

@triton.jit
def _attn_res_fwd_kernel(
    B_ptr,       # [N, K, H]
    P_ptr,       # [N, H]
    Q_ptr,       # [Q, H] fp32
    O_ptr,       # [N, Q, H] fp32
    W_ptr,       # [N, Q, M] fp32 (output-only saved softmax weights!)
    R_ptr,       # [N, M] fp32 (output-only saved inv_rms!)
    stride_bn,
    stride_bk,
    stride_pn,
    stride_qq,
    stride_on,
    stride_oq,
    stride_wn,
    stride_wq,
    stride_rn,
    N,
    K: tl.constexpr,
    Q: tl.constexpr,
    H: tl.constexpr,
    eps: tl.constexpr,
    inv_sqrt_h: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    M: tl.constexpr = K + 1
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    offs_m = tl.arange(0, 16)
    mask_m = offs_m < M

    # Keep inv_rms in a [16] register vector (NO global store-then-load aliasing!)
    inv_rms_vec = tl.zeros([16], dtype=tl.float32)
    for m in tl.static_range(0, M):
        if m < K:
            x = tl.load(B_ptr + n * stride_bn + m * stride_bk + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        else:
            x = tl.load(P_ptr + n * stride_pn + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        inv_r = tl.rsqrt(tl.sum(x * x, axis=0) / H + eps)
        inv_rms_vec = tl.where(offs_m == m, inv_r, inv_rms_vec)
    tl.store(R_ptr + n * stride_rn + offs_m, inv_rms_vec, mask=mask_m)

    # For each query q in 0..Q-1: compute logits in [16] register vector -> softmax -> weighted sum!
    for q in tl.static_range(0, Q):
        qv = tl.load(Q_ptr + q * stride_qq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        logits_vec = tl.full([16], -float("inf"), dtype=tl.float32)
        for m in tl.static_range(0, M):
            if m < K:
                x = tl.load(B_ptr + n * stride_bn + m * stride_bk + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(P_ptr + n * stride_pn + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            inv_r = tl.sum(tl.where(offs_m == m, inv_rms_vec, 0.0), axis=0)
            dot = tl.sum((x * inv_r) * qv, axis=0) * inv_sqrt_h
            logits_vec = tl.where(offs_m == m, dot, logits_vec)

        max_l = tl.max(logits_vec, axis=0)
        ex = tl.where(mask_m, tl.exp(logits_vec - max_l), 0.0)
        w_vec = ex / tl.sum(ex, axis=0)
        tl.store(W_ptr + n * stride_wn + q * stride_wq + offs_m, w_vec, mask=mask_m)

        # Weighted sum using register w_vec * inv_rms_vec (0 reads from W_ptr / R_ptr!)
        scale_vec = w_vec * inv_rms_vec
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for m in tl.static_range(0, M):
            sc = tl.sum(tl.where(offs_m == m, scale_vec, 0.0), axis=0)
            if m < K:
                x = tl.load(B_ptr + n * stride_bn + m * stride_bk + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            else:
                x = tl.load(P_ptr + n * stride_pn + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            acc += sc * x
        tl.store(O_ptr + n * stride_on + q * stride_oq + offs_h, acc, mask=mask_h)


@triton.jit
def _attn_res_bwd_kernel(
    B_ptr,       # [N, K, H]
    P_ptr,       # [N, H]
    Q_ptr,       # [Q, H] fp32
    O_ptr,       # [N, Q, H] fp32
    DO_ptr,      # [N, Q, H] fp32
    W_ptr,       # [N, Q, M] fp32
    R_ptr,       # [N, M] fp32
    DB_ptr,      # [N, K, H]
    DP_ptr,      # [N, H]
    DQ_ptr,      # [Q, H] fp32
    stride_bn,
    stride_bk,
    stride_pn,
    stride_qq,
    stride_on,
    stride_oq,
    stride_don,
    stride_doq,
    stride_wn,
    stride_wq,
    stride_rn,
    stride_dbn,
    stride_dbk,
    stride_dpn,
    stride_dqq,
    N,
    K: tl.constexpr,
    Q: tl.constexpr,
    H: tl.constexpr,
    inv_sqrt_h: tl.constexpr,
    NEEDS_DQ: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    M: tl.constexpr = K + 1
    offs_h = tl.arange(0, BLOCK_H)
    mask_h = offs_h < H

    for m in tl.static_range(0, M):
        if m < K:
            x = tl.load(B_ptr + n * stride_bn + m * stride_bk + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        else:
            x = tl.load(P_ptr + n * stride_pn + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        inv_rms = tl.load(R_ptr + n * stride_rn + m)
        s_m = x * inv_rms
        ds_m = tl.zeros([BLOCK_H], dtype=tl.float32)

        for q in tl.static_range(0, Q):
            do_q = tl.load(DO_ptr + n * stride_don + q * stride_doq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            o_q = tl.load(O_ptr + n * stride_on + q * stride_oq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            qv = tl.load(Q_ptr + q * stride_qq + offs_h, mask=mask_h, other=0.0).to(tl.float32)
            w_qm = tl.load(W_ptr + n * stride_wn + q * stride_wq + m)

            dot_o_do = tl.sum(o_q * do_q, axis=0)
            dw_qm = tl.sum(s_m * do_q, axis=0)
            dlogit_qm = w_qm * (dw_qm - dot_o_do) * inv_sqrt_h

            ds_m += w_qm * do_q + dlogit_qm * qv
            if NEEDS_DQ:
                tl.atomic_add(DQ_ptr + q * stride_dqq + offs_h, dlogit_qm * s_m, mask=mask_h)

        proj = tl.sum(ds_m * s_m, axis=0) / H
        dx = inv_rms * (ds_m - s_m * proj)

        if m < K:
            tl.store(DB_ptr + n * stride_dbn + m * stride_dbk + offs_h, dx.to(DB_ptr.dtype.element_ty), mask=mask_h)
        else:
            tl.store(DP_ptr + n * stride_dpn + offs_h, dx.to(DP_ptr.dtype.element_ty), mask=mask_h)


class _FusedAttnRes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float) -> torch.Tensor:
        lead_shape = partial.shape[:-1]
        H = partial.shape[-1]
        K = block_states.shape[-2]
        M = K + 1
        Q = query.shape[0]
        N = partial.numel() // H

        b_flat = block_states.reshape(N, K, H).contiguous()
        p_flat = partial.reshape(N, H).contiguous()
        q_fp32 = query.float().contiguous()

        out = torch.empty((N, Q, H), device=partial.device, dtype=torch.float32)
        weights = torch.empty((N, Q, M), device=partial.device, dtype=torch.float32)
        inv_rms = torch.empty((N, M), device=partial.device, dtype=torch.float32)

        BLOCK_H = triton.next_power_of_2(H)
        if N > 0:
            _attn_res_fwd_kernel[(N,)](
                b_flat, p_flat, q_fp32, out, weights, inv_rms,
                b_flat.stride(0), b_flat.stride(1),
                p_flat.stride(0),
                q_fp32.stride(0),
                out.stride(0), out.stride(1),
                weights.stride(0), weights.stride(1),
                inv_rms.stride(0),
                N, K=K, Q=Q, H=H, eps=eps, inv_sqrt_h=H ** -0.5, BLOCK_H=BLOCK_H,
            )

        ctx.save_for_backward(b_flat, p_flat, q_fp32, out, weights, inv_rms)
        ctx.lead_shape = lead_shape
        ctx.q_dtype = query.dtype
        return out.view(*lead_shape, Q, H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        b_flat, p_flat, q_fp32, out, weights, inv_rms = ctx.saved_tensors
        N, K, H = b_flat.shape
        Q = q_fp32.shape[0]
        do_flat = grad_out.reshape(N, Q, H).float().contiguous()

        db = torch.empty_like(b_flat)
        dp = torch.empty_like(p_flat)
        needs_dq = ctx.needs_input_grad[2]
        dq = torch.zeros((Q, H), device=b_flat.device, dtype=torch.float32) if needs_dq else q_fp32

        BLOCK_H = triton.next_power_of_2(H)
        if N > 0:
            _attn_res_bwd_kernel[(N,)](
                b_flat, p_flat, q_fp32, out, do_flat, weights, inv_rms,
                db, dp, dq,
                b_flat.stride(0), b_flat.stride(1),
                p_flat.stride(0),
                q_fp32.stride(0),
                out.stride(0), out.stride(1),
                do_flat.stride(0), do_flat.stride(1),
                weights.stride(0), weights.stride(1),
                inv_rms.stride(0),
                db.stride(0), db.stride(1),
                dp.stride(0),
                dq.stride(0),
                N, K=K, Q=Q, H=H, inv_sqrt_h=H ** -0.5, NEEDS_DQ=needs_dq, BLOCK_H=BLOCK_H,
            )

        lead = ctx.lead_shape
        return (
            db.view(*lead, K, H),
            dp.view(*lead, H),
            dq.to(ctx.q_dtype) if needs_dq else None,
            None,
        )


def can_use_fused_attn_res(block_states: torch.Tensor, query: torch.Tensor) -> bool:
    if not block_states.is_cuda:
        return False
    K = block_states.shape[-2]
    H = block_states.shape[-1]
    Q = query.shape[0]
    return 0 <= K <= 15 and 1 <= Q <= 4 and H <= 8192


def fused_attn_res(block_states: torch.Tensor, partial: torch.Tensor, query: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Returns [..., Q, H] fp32 matching Inkling2 Block/Message Attention Residual."""
    return _FusedAttnRes.apply(block_states, partial, query, float(eps))


# ---------------------------------------------------------------------------
# 3. Fused MessageGate ops:
#    (a) dual_rmsnorm_cat(h, m, eps, out_dtype): writes [..., 2H] in out_dtype directly
#        from bf16/fp32 inputs without allocating intermediate fp32 [..., H] tensors.
#    (b) message_gate_mix(h, m, f_raw, m_raw): computes
#        (1 - tanh(f_raw)) * float(h) + tanh(m_raw) * float(m) in 1 Triton fwd/bwd pass.
# ---------------------------------------------------------------------------

@triton.jit
def _dual_rmsnorm_cat_fwd_kernel(
    H_ptr,
    M_ptr,
    OUT_ptr,
    RH_ptr,
    RM_ptr,
    stride_hn,
    stride_mn,
    stride_on,
    H: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    h = tl.load(H_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)

    rh = tl.rsqrt(tl.sum(h * h, axis=0) / H + eps)
    rm = tl.rsqrt(tl.sum(m * m, axis=0) / H + eps)
    tl.store(RH_ptr + n, rh)
    tl.store(RM_ptr + n, rm)

    hn = (h * rh).to(OUT_ptr.dtype.element_ty)
    mn = (m * rm).to(OUT_ptr.dtype.element_ty)
    tl.store(OUT_ptr + n * stride_on + offs, hn, mask=mask)
    tl.store(OUT_ptr + n * stride_on + H + offs, mn, mask=mask)


@triton.jit
def _dual_rmsnorm_cat_bwd_kernel(
    H_ptr,
    M_ptr,
    DOUT_ptr,
    RH_ptr,
    RM_ptr,
    DH_ptr,
    DM_ptr,
    stride_hn,
    stride_mn,
    stride_don,
    stride_dhn,
    stride_dmn,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    n = tl.program_id(0)
    offs = tl.arange(0, BLOCK_H)
    mask = offs < H

    h = tl.load(H_ptr + n * stride_hn + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + n * stride_mn + offs, mask=mask, other=0.0).to(tl.float32)
    doh = tl.load(DOUT_ptr + n * stride_don + offs, mask=mask, other=0.0).to(tl.float32)
    dom = tl.load(DOUT_ptr + n * stride_don + H + offs, mask=mask, other=0.0).to(tl.float32)

    rh = tl.load(RH_ptr + n)
    rm = tl.load(RM_ptr + n)
    sh = h * rh
    sm = m * rm

    dh = rh * (doh - sh * (tl.sum(doh * sh, axis=0) / H))
    dm = rm * (dom - sm * (tl.sum(dom * sm, axis=0) / H))
    tl.store(DH_ptr + n * stride_dhn + offs, dh.to(DH_ptr.dtype.element_ty), mask=mask)
    tl.store(DM_ptr + n * stride_dmn + offs, dm.to(DM_ptr.dtype.element_ty), mask=mask)


class _FusedDualRMSNormCat(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
        orig_shape = h.shape
        H = orig_shape[-1]
        h2 = h.reshape(-1, H).contiguous()
        m2 = m.reshape(-1, H).contiguous()
        N = h2.shape[0]
        out = torch.empty((N, 2 * H), device=h2.device, dtype=out_dtype)
        rh = torch.empty((N,), device=h2.device, dtype=torch.float32)
        rm = torch.empty((N,), device=h2.device, dtype=torch.float32)
        BLOCK_H = triton.next_power_of_2(H)
        if N > 0:
            _dual_rmsnorm_cat_fwd_kernel[(N,)](
                h2, m2, out, rh, rm,
                h2.stride(0), m2.stride(0), out.stride(0),
                H=H, eps=eps, BLOCK_H=BLOCK_H,
            )
        ctx.save_for_backward(h2, m2, rh, rm)
        ctx.orig_shape = orig_shape
        return out.view(*orig_shape[:-1], 2 * H)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        h2, m2, rh, rm = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        H = orig_shape[-1]
        N = h2.shape[0]
        do2 = grad_out.reshape(N, 2 * H).contiguous()
        dh = torch.empty_like(h2)
        dm = torch.empty_like(m2)
        BLOCK_H = triton.next_power_of_2(H)
        if N > 0:
            _dual_rmsnorm_cat_bwd_kernel[(N,)](
                h2, m2, do2, rh, rm, dh, dm,
                h2.stride(0), m2.stride(0), do2.stride(0), dh.stride(0), dm.stride(0),
                H=H, BLOCK_H=BLOCK_H,
            )
        return dh.view(orig_shape), dm.view(orig_shape), None, None


@triton.jit
def _message_mix_fwd_kernel(
    H_ptr,
    M_ptr,
    F_ptr,
    G_ptr,
    Y_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tl.load(F_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    tf = tl.extra.cuda.libdevice.tanh(f)
    tg = tl.extra.cuda.libdevice.tanh(g)
    y = (1.0 - tf) * h + tg * m
    tl.store(Y_ptr + offs, y, mask=mask)


@triton.jit
def _message_mix_bwd_kernel(
    H_ptr,
    M_ptr,
    F_ptr,
    G_ptr,
    DY_ptr,
    DH_ptr,
    DM_ptr,
    DF_ptr,
    DG_ptr,
    numel,
    BLOCK: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel

    h = tl.load(H_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(M_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    f = tl.load(F_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(G_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(DY_ptr + offs, mask=mask, other=0.0).to(tl.float32)

    tf = tl.extra.cuda.libdevice.tanh(f)
    tg = tl.extra.cuda.libdevice.tanh(g)

    dh = dy * (1.0 - tf)
    dm = dy * tg
    df = -dy * h * (1.0 - tf * tf)
    dg = dy * m * (1.0 - tg * tg)

    tl.store(DH_ptr + offs, dh.to(DH_ptr.dtype.element_ty), mask=mask)
    tl.store(DM_ptr + offs, dm.to(DM_ptr.dtype.element_ty), mask=mask)
    tl.store(DF_ptr + offs, df.to(DF_ptr.dtype.element_ty), mask=mask)
    tl.store(DG_ptr + offs, dg.to(DG_ptr.dtype.element_ty), mask=mask)


class _FusedMessageMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, h: torch.Tensor, m: torch.Tensor, f_raw: torch.Tensor, m_raw: torch.Tensor) -> torch.Tensor:
        orig_shape = h.shape
        hc = h.contiguous()
        mc = m.contiguous()
        fc = f_raw.contiguous()
        gc = m_raw.contiguous()
        y = torch.empty(orig_shape, device=hc.device, dtype=torch.float32)
        numel = hc.numel()
        if numel > 0:
            BLOCK = 1024
            _message_mix_fwd_kernel[(triton.cdiv(numel, BLOCK),)](hc, mc, fc, gc, y, numel, BLOCK=BLOCK)
        ctx.save_for_backward(hc, mc, fc, gc)
        return y

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        hc, mc, fc, gc = ctx.saved_tensors
        dy = grad_out.float().contiguous()
        dh = torch.empty_like(hc)
        dm = torch.empty_like(mc)
        df = torch.empty_like(fc)
        dg = torch.empty_like(gc)
        numel = hc.numel()
        if numel > 0:
            BLOCK = 1024
            _message_mix_bwd_kernel[(triton.cdiv(numel, BLOCK),)](
                hc, mc, fc, gc, dy, dh, dm, df, dg, numel, BLOCK=BLOCK
            )
        return dh, dm, df, dg


def fused_dual_rmsnorm_cat(h: torch.Tensor, m: torch.Tensor, eps: float, out_dtype: torch.dtype) -> torch.Tensor:
    return _FusedDualRMSNormCat.apply(h, m, float(eps), out_dtype)


def fused_message_mix(h: torch.Tensor, m: torch.Tensor, f_raw: torch.Tensor, m_raw: torch.Tensor) -> torch.Tensor:
    return _FusedMessageMix.apply(h, m, f_raw, m_raw)


def inkling2_fused_enabled() -> bool:
    from halo.env import env_flag
    return env_flag("HALO_INKLING2_FUSED", True) and _libdevice is not None


class Inkling2SoftcappedSwiGLUCombine:
    """Drop-in fused GLU combine for Inkling2SoftcappedSwiGLU supporting both (gate, up) and packed [gate|up]."""

    def __init__(self, cg: float, cu: float, eager_fn):
        self.cg = float(cg)
        self.cu = float(cu)
        self._eager_fn = eager_fn
        self.name = "inkling2_softcapped_swiglu"

    def __call__(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
        if gate.is_cuda and inkling2_fused_enabled():
            return fused_softcapped_swiglu(gate, up, self.cg, self.cu)
        return self._eager_fn(gate, up)

    def packed(self, gate_up: torch.Tensor) -> torch.Tensor:
        if gate_up.is_cuda and inkling2_fused_enabled():
            return fused_softcapped_swiglu_packed(gate_up, self.cg, self.cu)
        gate, up = gate_up.chunk(2, dim=-1)
        return self._eager_fn(gate, up)
