"""Unit & checkpoint-resume parity tests for LoopNull-RL (CPU, fast)."""
from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.checkpoint.parallel.adapters import gather_adapter_state, restore_adapters
from halo.models.loopnull import (
    LOOPNULL_RESUME_SIDECAR,
    LoopNullConfig,
    SubspaceLoraA,
    apply_loopnull_to_peft_model,
    has_loopnull_subspace,
    materialize_loopnull_peft_state,
    save_loopnull_resume_sidecar,
)


class _WrappedLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class _DummyAttn(nn.Module):
    def __init__(self, d: int = 32, q_out: int = 48):
        super().__init__()
        self.q_proj = _WrappedLinear(d, q_out)
        self.k_proj = _WrappedLinear(d, d // 2)
        self.v_proj = _WrappedLinear(d, d // 2)
        self.relative_position_bias = _WrappedLinear(d, 8)
        self.o_proj = _WrappedLinear(q_out, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        r = self.relative_position_bias(x)
        o = self.o_proj(q)
        return o + k.sum(dim=-1, keepdim=True) + v.sum(dim=-1, keepdim=True) + r.sum(dim=-1, keepdim=True)


class _DummyLayer(nn.Module):
    def __init__(self, d: int = 32, q_out: int = 48):
        super().__init__()
        self.self_attn = _DummyAttn(d, q_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.self_attn(x)


class _DummyInkling(nn.Module):
    """Minimal Inkling2Loop-shaped module with Prelude L0-5, Looped Core L6-7, Coda L18."""

    def __init__(self, d: int = 32, q_out: int = 48):
        super().__init__()
        layers = nn.ModuleList([_DummyLayer(d, q_out) for _ in range(20)])
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.layers = layers
        self.config = type("Cfg", (), {"model_type": "inkling2_loop"})()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for idx in (6, 7, 18):
            x = self.model.language_model.layers[idx](x)
        return x


def _make_bases(tmp_path: Path, d: int = 32, q_out: int = 48, k: int = 12, seed: int = 7) -> Path:
    g = torch.Generator().manual_seed(seed)
    bases = {}
    for l in (6, 7):
        for fam, dim in (("q_rel", d), ("k", d), ("v", d), ("o", q_out)):
            Q, _ = torch.linalg.qr(torch.randn((dim, k), generator=g, dtype=torch.float64))
            bases[f"L{l:02d}.{fam}"] = Q.to(torch.bfloat16).contiguous()
    p = tmp_path / "bases.pt"
    torch.save({"bases": bases, "metadata": {"method": "unit", "k": k}}, p)
    return p


def _build_peft(seed: int = 123) -> PeftModel:
    torch.manual_seed(seed)
    base = _DummyInkling().to(torch.bfloat16)
    cfg = LoraConfig(
        r=4,
        lora_alpha=8,
        lora_dropout=0.0,
        target_modules=r".*language_model\.layers\.(?:6|7|18)\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear",
        bias="none",
    )
    return get_peft_model(base, cfg)


def test_subspace_forward_materialization_and_delta_parity(tmp_path: Path):
    basis_path = _make_bases(tmp_path)
    peft_ln = _build_peft(seed=123)
    peft_ref = _build_peft(seed=123)
    summary = apply_loopnull_to_peft_model(
        peft_ln, LoopNullConfig(loopnull_enabled=True, loopnull_basis_path=str(basis_path), loopnull_scale=1.0)
    )
    # 2 looped layers (6, 7) x 5 projections = 10 wrapped; 1 coda layer (18) x 5 = 5 ordinary
    assert summary["wrapped"] == 10
    assert summary["ordinary_lora"] == 5
    assert has_loopnull_subspace(peft_ln)

    # Set NONZERO U and B weights so forward delta is genuinely active!
    g = torch.Generator().manual_seed(999)
    with torch.no_grad():
        for name, mod in peft_ln.named_modules():
            if hasattr(mod, "lora_B") and "default" in mod.lora_B:
                mod.lora_B["default"].weight.copy_(torch.randn(mod.lora_B["default"].weight.shape, generator=g, dtype=torch.bfloat16) * 0.1)
            if isinstance(mod, SubspaceLoraA):
                mod.weight.copy_(torch.randn(mod.weight.shape, generator=g, dtype=torch.bfloat16) * 0.1)

    # Materialize standard PEFT state and copy into peft_ref (plain nn.Linear LoRA!)
    mat_state, raw_u = gather_adapter_state(peft_ln, retain=True, return_loopnull_raw=True)
    assert len(mat_state) == 30  # 15 modules x (lora_A, lora_B)
    assert len(raw_u) == 10
    for k_name, tensor in mat_state.items():
        if "o_proj" in k_name and "lora_A" in k_name:
            assert tuple(tensor.shape) == (4, 48)
        elif "lora_A" in k_name:
            assert tuple(tensor.shape) == (4, 32)

    # Copy materialized weights into ordinary peft_ref and compare forward outputs!
    ref_sd = peft_ref.state_dict()
    for k_name, tensor in mat_state.items():
        # peft_ref state_dict has '.default.weight'
        live_key = k_name.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight")
        ref_sd[live_key].copy_(tensor)

    x = torch.randn((2, 5, 32), dtype=torch.bfloat16)
    y_ln = peft_ln(x)
    y_ref = peft_ref(x)
    max_diff = float((y_ln - y_ref).abs().max().item())
    assert max_diff < 5e-3, f"Materialized PEFT forward mismatch: {max_diff}"

    # Verify disable_adapter() matches frozen base exactly!
    with peft_ln.disable_adapter():
        y_ln_off = peft_ln(x)
    with peft_ref.disable_adapter():
        y_ref_off = peft_ref(x)
    assert torch.equal(y_ln_off, y_ref_off)

    # Verify get_delta_weight matches materialized B @ A * scaling!
    l6q = peft_ln.base_model.model.model.language_model.layers[6].self_attn.q_proj.linear
    l6q_ref = peft_ref.base_model.model.model.language_model.layers[6].self_attn.q_proj.linear
    assert float((l6q.get_delta_weight("default") - l6q_ref.get_delta_weight("default")).abs().max().item()) < 5e-3


def test_exact_next_step_optimizer_resume_parity(tmp_path: Path):
    basis_path = _make_bases(tmp_path)
    cfg = LoopNullConfig(loopnull_enabled=True, loopnull_basis_path=str(basis_path), loopnull_scale=1.0)

    def make_model_and_opt():
        m = _build_peft(seed=42)
        apply_loopnull_to_peft_model(m, cfg)
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)
        return m, opt

    m_unint, opt_unint = make_model_and_opt()
    x1 = torch.randn((2, 4, 32), dtype=torch.bfloat16)
    x2 = torch.randn((2, 4, 32), dtype=torch.bfloat16)

    # Step 1
    opt_unint.zero_grad()
    m_unint(x1).float().pow(2).mean().backward()
    opt_unint.step()

    # Save checkpoint at Step 1 (materialized adapter_model.safetensors + loopnull_resume_state.pt + optimizer.pt)
    ckpt_dir = tmp_path / "checkpoint-1"
    ckpt_dir.mkdir()
    mat_state, raw_u = gather_adapter_state(m_unint, retain=True, return_loopnull_raw=True)
    from halo.checkpoint.adapters import write_adapter_file
    m_unint.peft_config["default"].save_pretrained(str(ckpt_dir))
    write_adapter_file(mat_state, str(ckpt_dir))
    save_loopnull_resume_sidecar(m_unint, str(ckpt_dir), raw_u)
    torch.save(opt_unint.state_dict(), ckpt_dir / "optimizer.pt")

    # Step 2 (uninterrupted)
    opt_unint.zero_grad()
    m_unint(x2).float().pow(2).mean().backward()
    opt_unint.step()

    # Rebuild fresh model & optimizer from scratch, resume from Step 1, run Step 2!
    m_res, opt_res = make_model_and_opt()
    restore_adapters(str(ckpt_dir), m_res, is_cp_mode=False)
    opt_res.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", weights_only=False))
    opt_res.zero_grad()
    m_res(x2).float().pow(2).mean().backward()
    opt_res.step()

    # Assert BIT-EXACT parity on EVERY trainable parameter after Step 2!
    for (n1, p1), (n2, p2) in zip(m_unint.named_parameters(), m_res.named_parameters()):
        assert n1 == n2
        if p1.requires_grad:
            assert torch.equal(p1.data, p2.data), f"Resume mismatch on {n1}: max_diff={(p1-p2).abs().max().item()}"

    # Assert basis SHA-256 mismatch is REFUSED loudly on resume!
    other_basis = _make_bases(tmp_path / "other", seed=999) if (tmp_path / "other").mkdir() or True else None
    m_bad = _build_peft(seed=42)
    apply_loopnull_to_peft_model(
        m_bad, LoopNullConfig(loopnull_enabled=True, loopnull_basis_path=str(other_basis), loopnull_scale=1.0)
    )
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        restore_adapters(str(ckpt_dir), m_bad, is_cp_mode=False)
