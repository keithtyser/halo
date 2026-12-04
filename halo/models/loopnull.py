"""LoopNull-RL: Pass-Subspace Projected LoRA for Tied-Weight Looped Transformers.

Constrains each tied looped-core attention LoRA input factor A to a frozen orthonormal
subspace Q_ell in R^{d_in x k} (calibrated from Pass-1 vs Pass-3 activation moments):

    Delta W_ell = (alpha / r) * s * B_ell @ (U_ell @ Q_ell^T)

Trainable parameters are U_ell in R^{r x k} and B_ell in R^{d_out x r}, initialized from
the exact same sampled dense A_0 as unconstrained LoRA (U_0 = A_0 @ Q_ell, B_0 = 0).
Before vLLM adapter sync and PEFT checkpoint export, A_ell = s * (U_ell @ Q_ell^T) is
materialized to standard [r, d_in] LoRA tensors with zero architecture or serving changes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import PeftModel
from peft.tuners.lora.layer import Linear as PeftLoraLinear

import math
from halo.config_validation import ValidatedConfig
from halo.models.introspection.unwrapping import find_peft_model, plain_adapter_key

logger = logging.getLogger(__name__)

LOOPNULL_RESUME_SIDECAR = "loopnull_resume_state.pt"

_LAYER_PROJ_RE = re.compile(
    r"(?:^|\.)layers\.(\d+)\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear$"
)

_PROJ_TO_FAMILY = {
    "q_proj": "q_rel",
    "relative_position_bias": "q_rel",
    "k_proj": "k",
    "v_proj": "v",
    "o_proj": "o",
}


@dataclass
class LoopNullConfig(ValidatedConfig):
    """Knobs controlling LoopNull-RL / Random-Subspace projection on tied looped-core LoRA layers."""

    loopnull_enabled: bool = field(
        default=False,
        metadata={"help": "Enable orthonormal subspace reparameterization A = s * (U @ Q^T) on tied looped-core LoRA layers."},
    )
    loopnull_basis_path: str | None = field(
        default=None,
        metadata={"help": "Path to .pt file containing 48 orthonormal BF16/FP32 bases keyed by 'L{layer:02d}.{q_rel,k,v,o}'."},
    )
    loopnull_scale: float = field(
        default=1.0,
        metadata={"help": "Scalar multiplier s applied to U @ Q^T (default 1.0 per Audit #9)."},
    )
    loopnull_expected_sha256: str | None = field(
        default=None,
        metadata={"help": "Optional SHA-256 hex digest (or prefix) to verify the loaded basis artifact."},
    )

    def validate(self) -> None:
        if not isinstance(self.loopnull_enabled, bool):
            raise TypeError(f"loopnull_enabled must be bool, got {type(self.loopnull_enabled).__name__}")
        if not isinstance(self.loopnull_scale, (int, float)) or not math.isfinite(float(self.loopnull_scale)):
            raise ValueError(f"loopnull_scale must be finite float, got {self.loopnull_scale!r}")
        if self.loopnull_scale <= 0.0:
            raise ValueError(f"loopnull_scale must be > 0, got {self.loopnull_scale}")
        if self.loopnull_enabled:
            if not self.loopnull_basis_path:
                raise ValueError("loopnull_enabled=True requires loopnull_basis_path.")
            if not os.path.isfile(self.loopnull_basis_path):
                raise FileNotFoundError(f"loopnull_basis_path does not exist: {self.loopnull_basis_path}")


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class SubspaceLoraA(nn.Module):
    """Subspace-constrained LoRA A factor: y = s * ((x @ Q) @ U^T) = x @ (s * U @ Q^T)^T.

    Exposes `.weight` (Parameter [r, k]) so PEFT/FSDP/AdamW treat it identically to
    `nn.Linear.weight`, while storing the frozen orthonormal basis `Q` ([d_in, k]) in a
    non-persistent buffer.
    """

    def __init__(
        self,
        init_dense_weight: torch.Tensor,
        basis_q: torch.Tensor,
        *,
        scale: float = 1.0,
        basis_key: str = "",
        basis_sha256: str = "",
        basis_path: str = "",
    ) -> None:
        super().__init__()
        if init_dense_weight.ndim != 2:
            raise ValueError(f"Expected 2D init_dense_weight [r, d_in], got {tuple(init_dense_weight.shape)}")
        if basis_q.ndim != 2:
            raise ValueError(f"Expected 2D basis_q [d_in, k], got {tuple(basis_q.shape)}")
        r, d_in = init_dense_weight.shape
        q_d, k = basis_q.shape
        if q_d != d_in:
            raise ValueError(f"Basis dim mismatch for {basis_key}: weight d_in={d_in} vs basis d={q_d}")

        self.in_features = int(d_in)
        self.out_features = int(r)
        self.subspace_rank = int(k)
        self.scale = float(scale)
        self.basis_key = str(basis_key)
        self.basis_sha256 = str(basis_sha256)
        self.basis_path = str(basis_path)

        dev = init_dense_weight.device
        dt = init_dense_weight.dtype
        q_buf = basis_q.to(device=dev, dtype=dt).contiguous()
        # Shared dense initialization projection U_0 = A_0 @ Q / s (exact in fp32, cast to adapter dtype)
        u0 = ((init_dense_weight.detach().float() @ q_buf.float()) / self.scale).to(dtype=dt).contiguous()
        self.weight = nn.Parameter(u0)
        self.register_buffer("basis", q_buf, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        basis = self.basis
        if basis.device != x.device or basis.dtype != x.dtype:
            basis = basis.to(device=x.device, dtype=x.dtype)
        weight = self.weight
        if weight.dtype != x.dtype:
            weight = weight.to(dtype=x.dtype)
        z = F.linear(x, basis.transpose(0, 1))
        out = F.linear(z, weight)
        return out * self.scale if self.scale != 1.0 else out

    def materialized_weight(self, weight: torch.Tensor | None = None) -> torch.Tensor:
        """Materialize full standard LoRA A tensor s * (U @ Q^T) with shape [r, d_in]."""
        w = self.weight if weight is None else weight
        q = self.basis.to(device=w.device, dtype=torch.float32)
        mat = (w.detach().float() @ q.transpose(0, 1)) * self.scale
        return mat.to(dtype=w.dtype).contiguous()

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"subspace_rank={self.subspace_rank}, scale={self.scale}, basis_key={self.basis_key!r}"
        )


def _subspace_get_delta_weight(self: PeftLoraLinear, adapter: str) -> torch.Tensor:
    """Exact PEFT get_delta_weight override supporting SubspaceLoraA for fold/merge parity."""
    lora_a = self.lora_A[adapter]
    lora_b = self.lora_B[adapter]
    weight_b = lora_b.weight
    weight_a = lora_a.materialized_weight() if isinstance(lora_a, SubspaceLoraA) else lora_a.weight
    output_tensor = (weight_b.float() @ weight_a.float()).to(dtype=weight_b.dtype) * self.scaling[adapter]
    return output_tensor


def iter_subspace_lora_a(model: nn.Module) -> list[tuple[str, SubspaceLoraA]]:
    """All (module_path, SubspaceLoraA) pairs under model."""
    return [(name, mod) for name, mod in model.named_modules() if isinstance(mod, SubspaceLoraA)]


def has_loopnull_subspace(model: nn.Module | None) -> bool:
    if model is None:
        return False
    return any(isinstance(mod, SubspaceLoraA) for mod in model.modules())


def load_loopnull_bases(basis_path: str, expected_sha256: str | None = None) -> tuple[dict[str, torch.Tensor], dict[str, Any], str]:
    sha = file_sha256(basis_path)
    if expected_sha256 and not sha.startswith(expected_sha256.lower()):
        raise ValueError(
            f"LoopNull basis SHA-256 mismatch for {basis_path}: expected prefix {expected_sha256!r}, got {sha!r}"
        )
    payload = torch.load(basis_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "bases" not in payload:
        raise ValueError(f"Invalid LoopNull basis artifact at {basis_path}: expected dict with 'bases' key.")
    bases: dict[str, torch.Tensor] = payload["bases"]
    metadata: dict[str, Any] = dict(payload.get("metadata", {}))
    # Verify orthonormality Q^T Q ≈ I_k on every loaded basis
    max_ortho_err = 0.0
    for key, q in bases.items():
        if q.ndim != 2 or q.shape[0] < q.shape[1]:
            raise ValueError(f"Invalid basis shape for {key}: {tuple(q.shape)}")
        qf = q.float()
        gram = qf.transpose(0, 1) @ qf
        eye = torch.eye(qf.shape[1], dtype=torch.float32)
        err = float((gram - eye).abs().max().item())
        max_ortho_err = max(max_ortho_err, err)
        if err > 2e-2:
            raise ValueError(f"Basis {key} is not orthonormal (max |Q^T Q - I| = {err:.4f} > 0.02).")
    metadata["max_ortho_err"] = max_ortho_err
    return bases, metadata, sha


def apply_loopnull_to_peft_model(
    model: nn.Module,
    config: LoopNullConfig,
    *,
    adapter_name: str = "default",
) -> dict[str, Any]:
    """Wrap matched tied looped-core PEFT LoRA A modules with SubspaceLoraA.

    Leaves Coda (and any non-basis layers) as ordinary nn.Linear LoRA modules.
    """
    config.validate()
    if not config.loopnull_enabled:
        return {"enabled": False, "wrapped": 0}

    peft_model = find_peft_model(model)
    if peft_model is None:
        raise ValueError("apply_loopnull_to_peft_model requires a PeftModel (use_peft=True).")

    bases, metadata, sha = load_loopnull_bases(config.loopnull_basis_path, config.loopnull_expected_sha256)

    wrapped_keys: list[str] = []
    unwrapped_lora: list[str] = []
    for name, mod in peft_model.named_modules():
        if not isinstance(mod, PeftLoraLinear) or adapter_name not in mod.lora_A:
            continue
        m = _LAYER_PROJ_RE.search(name)
        if m is None:
            unwrapped_lora.append(name)
            continue
        layer_idx = int(m.group(1))
        proj_name = m.group(2)
        fam = _PROJ_TO_FAMILY[proj_name]
        bkey = f"L{layer_idx:02d}.{fam}"
        if bkey not in bases:
            unwrapped_lora.append(name)
            continue

        orig_a = mod.lora_A[adapter_name]
        if isinstance(orig_a, SubspaceLoraA):
            raise RuntimeError(f"Module {name} already wrapped with SubspaceLoraA.")
        if not isinstance(orig_a, nn.Linear) or orig_a.bias is not None:
            raise ValueError(f"Expected bias-free nn.Linear lora_A at {name}, got {type(orig_a).__name__}")

        sub_a = SubspaceLoraA(
            orig_a.weight,
            bases[bkey],
            scale=config.loopnull_scale,
            basis_key=bkey,
            basis_sha256=sha,
            basis_path=str(config.loopnull_basis_path),
        )
        mod.lora_A[adapter_name] = sub_a
        mod.get_delta_weight = types.MethodType(_subspace_get_delta_weight, mod)
        wrapped_keys.append(bkey)

    if not wrapped_keys:
        raise ValueError(
            f"LoopNull matched 0 LoRA modules using basis keys {sorted(bases)[:5]}... "
            f"Check lora_target_modules and layer indices."
        )

    summary = {
        "enabled": True,
        "wrapped": len(wrapped_keys),
        "ordinary_lora": len(unwrapped_lora),
        "basis_path": str(config.loopnull_basis_path),
        "basis_sha256": sha,
        "scale": float(config.loopnull_scale),
        "max_ortho_err": metadata.get("max_ortho_err"),
        "method": metadata.get("method"),
        "k": metadata.get("k"),
    }
    logger.info(
        f"LoopNull initialized ({metadata.get('method', 'custom')}, k={metadata.get('k')}, s={config.loopnull_scale}): "
        f"wrapped {len(wrapped_keys)} looped-core LoRA modules, kept {len(unwrapped_lora)} ordinary LoRA modules "
        f"(sha256={sha[:16]}..., max_ortho_err={metadata.get('max_ortho_err', 0.0):.2e})"
    )
    return summary


def _subspace_module_map_by_peft_key(peft_model: PeftModel, adapter_name: str = "default") -> dict[str, SubspaceLoraA]:
    """Map normalized PEFT adapter key ('...lora_A.weight') -> live SubspaceLoraA module."""
    mapping: dict[str, SubspaceLoraA] = {}
    for mod_name, mod in peft_model.named_modules():
        if isinstance(mod, SubspaceLoraA):
            # mod_name looks like 'base_model.model....lora_A.default'
            raw_param_key = f"{mod_name}.weight"
            peft_key = plain_adapter_key(raw_param_key)
            # Strip '.<adapter_name>.' to match get_peft_model_state_dict output
            peft_key = peft_key.replace(f".lora_A.{adapter_name}.weight", ".lora_A.weight")
            mapping[peft_key] = mod
    return mapping


def materialize_loopnull_peft_state(
    peft_model: PeftModel,
    state: dict[str, torch.Tensor],
    *,
    adapter_name: str = "default",
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Convert raw gathered PEFT state (containing [r, k] U weights for SubspaceLoraA) into:
      1. materialized_state: standard deployable PEFT state with [r, d_in] A = s * (U @ Q^T)
      2. raw_u_state: exact unrounded [r, k] U weights keyed identically, for bit-exact checkpoint resume.
    """
    sub_map = _subspace_module_map_by_peft_key(peft_model, adapter_name=adapter_name)
    if not sub_map:
        return state, {}

    materialized: dict[str, torch.Tensor] = {}
    raw_u: dict[str, torch.Tensor] = {}
    matched = 0
    for key, tensor in state.items():
        norm_key = plain_adapter_key(key)
        sub_mod = sub_map.get(norm_key)
        if sub_mod is not None:
            raw_u[norm_key] = tensor.detach().cpu().clone()
            materialized[key] = sub_mod.materialized_weight(tensor).cpu()
            matched += 1
        else:
            materialized[key] = tensor
    if matched != len(sub_map):
        missing = sorted(set(sub_map) - set(raw_u))
        raise RuntimeError(
            f"LoopNull materialization matched {matched}/{len(sub_map)} SubspaceLoraA modules; "
            f"missing keys: {missing[:5]}"
        )
    return materialized, raw_u


def save_loopnull_resume_sidecar(
    peft_model: PeftModel,
    output_dir: str,
    raw_u_state: dict[str, torch.Tensor],
) -> str | None:
    """Save exact unrounded U weights and basis provenance beside adapter_model.safetensors."""
    if not raw_u_state:
        return None
    subs = iter_subspace_lora_a(peft_model)
    if not subs:
        return None
    first = subs[0][1]
    sidecar = {
        "raw_u_state": raw_u_state,
        "basis_path": first.basis_path,
        "basis_sha256": first.basis_sha256,
        "scale": first.scale,
        "subspace_rank": first.subspace_rank,
        "num_modules": len(raw_u_state),
    }
    path = os.path.join(output_dir, LOOPNULL_RESUME_SIDECAR)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    torch.save(sidecar, tmp_path)
    os.replace(tmp_path, path)
    return path


def remap_loopnull_restore_state(
    peft_model: PeftModel,
    attn_state: dict[str, torch.Tensor],
    checkpoint_dir: str,
    *,
    adapter_name: str = "default",
) -> dict[str, torch.Tensor]:
    """On resume of a LoopNull run, swap materialized [r, d_in] lora_A weights with exact saved [r, k] U weights."""
    sub_map = _subspace_module_map_by_peft_key(peft_model, adapter_name=adapter_name)
    if not sub_map:
        return attn_state

    sidecar_path = os.path.join(checkpoint_dir, LOOPNULL_RESUME_SIDECAR)
    if not os.path.isfile(sidecar_path):
        raise FileNotFoundError(
            f"LoopNull checkpoint resume requires {sidecar_path} to restore exact subspace weights U "
            f"without BF16 projection loss."
        )
    sidecar = torch.load(sidecar_path, map_location="cpu", weights_only=False)
    first = next(iter(sub_map.values()))
    saved_sha = sidecar.get("basis_sha256", "")
    saved_scale = float(sidecar.get("scale", -1.0))
    saved_k = int(sidecar.get("subspace_rank", -1))
    if saved_sha != first.basis_sha256:
        raise ValueError(
            f"LoopNull resume basis SHA-256 mismatch: checkpoint={saved_sha!r} vs live={first.basis_sha256!r}"
        )
    if abs(saved_scale - first.scale) > 1e-9 or saved_k != first.subspace_rank:
        raise ValueError(
            f"LoopNull resume hyperparam mismatch: checkpoint(k={saved_k}, s={saved_scale}) "
            f"vs live(k={first.subspace_rank}, s={first.scale})"
        )

    raw_u: dict[str, torch.Tensor] = sidecar["raw_u_state"]
    remapped = dict(attn_state)
    restored = 0
    for key in list(remapped.keys()):
        norm_key = plain_adapter_key(key)
        if norm_key in sub_map:
            if norm_key not in raw_u:
                raise KeyError(f"LoopNull resume sidecar {sidecar_path} is missing key {norm_key!r}")
            remapped[key] = raw_u[norm_key]
            restored += 1
    if restored != len(sub_map):
        raise RuntimeError(
            f"LoopNull resume restored {restored}/{len(sub_map)} SubspaceLoraA tensors from {sidecar_path}"
        )
    return remapped
