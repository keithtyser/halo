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
import json
import logging
import os
import re
import types
from collections.abc import Iterator
from contextlib import contextmanager
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel
from peft.tuners.lora.layer import Linear as PeftLoraLinear
from peft.tuners.tuners_utils import BaseTunerLayer
from peft.utils import get_peft_model_state_dict
from safetensors.torch import load_file as safetensors_load_file

import math
from halo.config_validation import ValidatedConfig
from halo.models.introspection.unwrapping import base_transformers_model, find_peft_model, plain_adapter_key

logger = logging.getLogger(__name__)

LOOPNULL_RESUME_SIDECAR = "loopnull_resume_state.pt"
LOOPNULL_SFT_REF_ADAPTER = "sft_ref"
LOOPNULL_SFT_AUDIT_FILE = "sft_loopnull_audit.json"
LOOPNULL_SFT_REF_MANIFEST = "loopnull_sft_ref_manifest.json"
LOOPNULL_WARMSTART_MAX_CAST_ABS_ERR = 0.02
LOOPNULL_WARMSTART_MAX_CAST_REL_ERR = 0.01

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
    loopnull_sft_init_path: str | None = field(
        default=None,
        metadata={
            "help": (
                "Optional path to a verified LoopNull-SFT checkpoint directory (PASS=True sft_loopnull_audit.json). "
                "Attaches frozen 'sft_ref' KL anchor and warm-starts 'default' weights-only with exact unrounded U."
            )
        },
    )
    loopnull_merged_base_ref: bool = field(
        default=False,
        metadata={
            "help": (
                "Explicit Stage-2 merged-base KL reference mode (mutually exclusive with loopnull_sft_init_path). "
                "Binds the frozen merged SFT backbone weights/buffers/config and basis digest into the checkpoint "
                "manifest and enforces strict policy, manifest, and prefetch-sidecar checks on cold resume."
            )
        },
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
        if self.loopnull_merged_base_ref:
            if not self.loopnull_enabled:
                raise ValueError("loopnull_merged_base_ref requires loopnull_enabled=True.")
            if self.loopnull_sft_init_path is not None:
                raise ValueError("loopnull_merged_base_ref and loopnull_sft_init_path are mutually exclusive.")
        if self.loopnull_sft_init_path is not None:
            if not self.loopnull_enabled:
                raise ValueError("loopnull_sft_init_path requires loopnull_enabled=True.")
            if not os.path.isdir(self.loopnull_sft_init_path):
                raise FileNotFoundError(f"loopnull_sft_init_path does not exist: {self.loopnull_sft_init_path}")
            for req_name in (
                "adapter_model.safetensors",
                "adapter_config.json",
                LOOPNULL_RESUME_SIDECAR,
                LOOPNULL_SFT_AUDIT_FILE,
            ):
                req_p = os.path.join(self.loopnull_sft_init_path, req_name)
                if not os.path.isfile(req_p):
                    raise FileNotFoundError(f"loopnull_sft_init_path missing required artifact: {req_p}")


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


def _normalize_target_modules(tm: Any) -> str | tuple[str, ...]:
    if isinstance(tm, str):
        return tm
    if isinstance(tm, (list, tuple, set)):
        return tuple(sorted(str(x) for x in tm))
    return str(tm)


def _plain_lora_rejection_reasons(sft_cfg: dict[str, Any]) -> list[str]:
    """Enforce ordinary plain-LoRA semantics (rejecting activated LoRA, DoRA, LoftQ, Corda, bias, patterns, etc.)."""
    reasons: list[str] = []
    if str(sft_cfg.get("peft_type", "")).upper() != "LORA":
        reasons.append(f"peft_type={sft_cfg.get('peft_type')!r} != 'LORA'")
    task_type = sft_cfg.get("task_type")
    if task_type not in (None, "CAUSAL_LM"):
        reasons.append(f"task_type={task_type!r} not in (None, 'CAUSAL_LM')")
    bias = sft_cfg.get("bias", "none")
    if bias != "none":
        reasons.append(f"bias={bias!r} != 'none'")
    if bool(sft_cfg.get("fan_in_fan_out", False)):
        reasons.append("fan_in_fan_out=True is unsupported")
    if sft_cfg.get("init_lora_weights") is not True:
        reasons.append(f"init_lora_weights={sft_cfg.get('init_lora_weights')!r} != True (ordinary LoRA required)")
    if sft_cfg.get("alora_invocation_tokens") is not None:
        reasons.append(f"alora_invocation_tokens={sft_cfg.get('alora_invocation_tokens')!r} activates aLoRA")

    for fld in dataclasses.fields(LoraConfig):
        if fld.metadata.get("is_lora_variant"):
            val = sft_cfg.get(fld.name)
            if fld.name == "loftq_config":
                if bool(val):
                    reasons.append(f"LoRA variant field {fld.name}={val!r} is disallowed")
            elif isinstance(val, dict) or bool(val):
                reasons.append(f"LoRA variant field {fld.name}={val!r} is disallowed")

    for forbidden in (
        "modules_to_save",
        "lora_bias",
        "rank_pattern",
        "alpha_pattern",
        "target_parameters",
        "trainable_token_indices",
        "exclude_modules",
        "layers_to_transform",
        "layers_pattern",
        "use_dora",
        "use_qalora",
        "megatron_config",
        "loftq_config",
        "eva_config",
        "corda_config",
        "arrow_config",
    ):
        val = sft_cfg.get(forbidden)
        if bool(val):
            reasons.append(f"unsupported field {forbidden}={val!r}")
    return reasons


def verify_sft_checkpoint_for_loopnull_rl(
    sft_dir: str,
    config: LoopNullConfig,
    peft_model: PeftModel,
    *,
    adapter_name: str = "default",
) -> dict[str, Any]:
    """Fail-closed cryptographic & plain-LoRA schema verification of a LoopNull-SFT checkpoint before Stage-2 RL handoff."""
    if not os.path.isdir(sft_dir):
        raise FileNotFoundError(f"loopnull_sft_init_path directory does not exist: {sft_dir}")

    st_path = os.path.join(sft_dir, "adapter_model.safetensors")
    cfg_path = os.path.join(sft_dir, "adapter_config.json")
    sc_path = os.path.join(sft_dir, LOOPNULL_RESUME_SIDECAR)
    aud_path = os.path.join(sft_dir, LOOPNULL_SFT_AUDIT_FILE)
    for req_p in (st_path, cfg_path, sc_path, aud_path):
        if not os.path.isfile(req_p):
            raise FileNotFoundError(f"LoopNull-SFT handoff requires {req_p}")

    with open(aud_path, "r", encoding="utf-8") as fh:
        audit = json.load(fh)
    if not isinstance(audit, dict):
        raise ValueError(f"Invalid {aud_path}: expected JSON object")
    if audit.get("PASS") is not True:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: audit PASS={audit.get('PASS')!r} != True")
    if audit.get("reload_parity_verified") is not True:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: reload_parity_verified != True")
    if audit.get("schema_and_subspace_pass") is not True:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: schema_and_subspace_pass != True")
    if audit.get("loopnull_enabled") is not True or audit.get("sidecar_saved") is not True:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: checkpoint is not a LoopNull-SFT artifact")
    if audit.get("all_tensors_finite") is not True:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: all_tensors_finite != True")
    if int(audit.get("prelude_adapter_keys", -1)) != 0:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: prelude_adapter_keys={audit.get('prelude_adapter_keys')!r}")
    if int(audit.get("nonzero_lora_B_tensors", 0)) <= 0:
        raise ValueError(f"Refusing SFT handoff from {sft_dir}: nonzero_lora_B_tensors <= 0")

    actual_st_sha = file_sha256(st_path)
    if actual_st_sha != audit.get("adapter_safetensors_sha256"):
        raise ValueError(
            f"SFT adapter_model.safetensors SHA-256 mismatch: disk={actual_st_sha!r} != audit={audit.get('adapter_safetensors_sha256')!r}"
        )
    actual_cfg_sha = file_sha256(cfg_path)
    if not isinstance(audit.get("adapter_config_sha256"), str) or actual_cfg_sha != audit.get("adapter_config_sha256"):
        raise ValueError(
            f"SFT adapter_config.json SHA-256 mismatch or unpinned: disk={actual_cfg_sha!r} != audit={audit.get('adapter_config_sha256')!r}"
        )
    actual_sc_sha = file_sha256(sc_path)
    if actual_sc_sha != audit.get("sidecar_sha256"):
        raise ValueError(
            f"SFT sidecar SHA-256 mismatch: disk={actual_sc_sha!r} != audit={audit.get('sidecar_sha256')!r}"
        )
    assert config.loopnull_basis_path is not None
    live_basis_sha = file_sha256(config.loopnull_basis_path)
    if live_basis_sha != audit.get("basis_sha256"):
        raise ValueError(
            f"SFT basis SHA-256 mismatch: live={live_basis_sha!r} != sft_audit={audit.get('basis_sha256')!r}"
        )
    if config.loopnull_expected_sha256 and not live_basis_sha.startswith(config.loopnull_expected_sha256.lower()):
        raise ValueError(
            f"Basis SHA-256 {live_basis_sha!r} does not match expected prefix {config.loopnull_expected_sha256!r}"
        )

    with open(cfg_path, "r", encoding="utf-8") as fh:
        sft_cfg = json.load(fh)
    if not isinstance(sft_cfg, dict):
        raise ValueError(f"Invalid {cfg_path}: expected JSON object")
    plain_reasons = _plain_lora_rejection_reasons(sft_cfg)
    if plain_reasons:
        raise ValueError("SFT adapter_config.json failed ordinary-LoRA check: " + "; ".join(plain_reasons))

    live_cfg = peft_model.peft_config[adapter_name]
    if int(sft_cfg.get("r", -1)) != int(live_cfg.r):
        raise ValueError(f"SFT LoRA rank mismatch: sft={sft_cfg.get('r')} vs live={live_cfg.r}")
    if float(sft_cfg.get("lora_alpha", -1)) != float(live_cfg.lora_alpha):
        raise ValueError(f"SFT lora_alpha mismatch: sft={sft_cfg.get('lora_alpha')} vs live={live_cfg.lora_alpha}")
    if bool(sft_cfg.get("use_rslora", False)) != bool(getattr(live_cfg, "use_rslora", False)):
        raise ValueError("SFT use_rslora mismatch with live LoRA config")
    if float(sft_cfg.get("lora_dropout", 0.0)) != 0.0:
        raise ValueError(f"SFT reference adapter requires lora_dropout == 0.0 for deterministic KL; got {sft_cfg.get('lora_dropout')}")
    if _normalize_target_modules(sft_cfg.get("target_modules")) != _normalize_target_modules(live_cfg.target_modules):
        raise ValueError(
            f"SFT target_modules mismatch: sft={sft_cfg.get('target_modules')!r} vs live={live_cfg.target_modules!r}"
        )

    sidecar = torch.load(sc_path, map_location="cpu", weights_only=False)
    if sidecar.get("basis_sha256") != live_basis_sha:
        raise ValueError("SFT sidecar basis_sha256 mismatch")
    if abs(float(sidecar.get("scale", -1.0)) - float(config.loopnull_scale)) > 1e-9:
        raise ValueError(f"SFT sidecar scale mismatch: {sidecar.get('scale')} vs {config.loopnull_scale}")
    raw_u = sidecar.get("raw_u_state") or {}
    if not raw_u or len(raw_u) != int(sidecar.get("num_modules", -1)):
        raise ValueError(f"Invalid SFT sidecar raw_u_state count: {len(raw_u)} vs {sidecar.get('num_modules')}")
    for uk, ut in raw_u.items():
        if not torch.isfinite(ut).all():
            raise ValueError(f"Non-finite tensor in SFT sidecar raw_u_state: {uk}")

    # Audit #34 Item 2: Verify frozen base model snapshot (all weights, persistent buffers incl. router biases,
    # and on-disk config/index/weight shards) AT FIRST RL INITIALIZATION against SFT audit binding!
    live_base = _base_model_identity(peft_model)
    base_mismatches: list[str] = []
    for req_bkey in (
        "base_model_name_or_path",
        "base_model_type",
        "base_model_class",
        "base_weights_sha256",
        "base_weights_tensor_count",
        "base_buffers_sha256",
        "base_buffers_count",
    ):
        sft_val = audit.get(req_bkey)
        live_val = live_base.get(req_bkey)
        if not isinstance(sft_val, str) or not sft_val or sft_val != live_val:
            base_mismatches.append(f"{req_bkey}: sft_audit={sft_val!r} != live={live_val!r}")
    for opt_bkey in ("base_config_sha256", "base_index_sha256", "base_shards_sha256"):
        sft_val = audit.get(opt_bkey, "")
        live_val = live_base.get(opt_bkey, "")
        if sft_val != live_val:
            base_mismatches.append(f"{opt_bkey}: sft_audit={sft_val!r} != live={live_val!r}")
    if live_base.get("base_model_name_or_path") and os.path.isdir(live_base["base_model_name_or_path"]):
        if not live_base.get("base_config_sha256") or not live_base.get("base_shards_sha256"):
            base_mismatches.append(
                f"on-disk base snapshot at {live_base['base_model_name_or_path']!r} missing required config/shard digest"
            )
    if base_mismatches:
        raise ValueError(
            f"Refusing Stage-2 SFT warm-start from {sft_dir}: frozen base model snapshot mismatch ("
            + "; ".join(base_mismatches)
            + ")"
        )

    verified = dict(audit)
    verified["_verified_digests"] = {
        "adapter_safetensors_sha256": actual_st_sha,
        "adapter_config_sha256": actual_cfg_sha,
        "sidecar_sha256": actual_sc_sha,
        "basis_sha256": live_basis_sha,
    }
    verified["_verified_base_identity"] = live_base
    return verified


def has_sft_reference_adapter(peft_model: PeftModel | None) -> bool:
    return peft_model is not None and LOOPNULL_SFT_REF_ADAPTER in getattr(peft_model, "peft_config", {})


def has_merged_base_reference(peft_model: PeftModel | None) -> bool:
    if peft_model is None:
        return False
    manifest = getattr(peft_model, "_loopnull_sft_ref_manifest", None)
    return isinstance(manifest, dict) and manifest.get("mode") == "merged_base_ref"


def has_strict_stage2_reference(peft_model: PeftModel | None) -> bool:
    return has_sft_reference_adapter(peft_model) or has_merged_base_reference(peft_model)


def _tensor_bytes_sha256(t: torch.Tensor) -> str:
    arr = t.detach().cpu().contiguous()
    return hashlib.sha256(arr.view(torch.uint8).numpy().tobytes()).hexdigest()


def _is_peft_adapter_param_name(name: str) -> bool:
    return any(
        tok in name
        for tok in (".lora_A.", ".lora_B.", ".lora_embedding_A.", ".lora_embedding_B.", ".lora_magnitude_vector.")
    )


def _base_weights_digest(peft_model: PeftModel) -> dict[str, str]:
    """Compute a deterministic cryptographic digest covering:
      1. EVERY frozen non-adapter base parameter (Prelude, Core, Coda, norms, routers, experts, embeddings, lm_head),
      2. EVERY persistent forward buffer (including Inkling-2-Mini's 24 MoE `e_score_correction_bias` buffers!),
      3. On-disk snapshot files (`config.json`, `model.safetensors.index.json`, and ALL referenced weight shards)."""
    from concurrent.futures import ThreadPoolExecutor

    base_mod = base_transformers_model(peft_model)
    param_items: list[tuple[str, torch.Tensor]] = []
    for name, param in base_mod.named_parameters():
        if _is_peft_adapter_param_name(name):
            continue
        param_items.append((name, param))
    param_items.sort(key=lambda kv: kv[0])
    if not param_items:
        raise RuntimeError("Could not locate any frozen base weights to fingerprint for Stage-2 manifest.")

    buf_items: list[tuple[str, torch.Tensor]] = []
    for mod_prefix, mod in base_mod.named_modules():
        non_persist = getattr(mod, "_non_persistent_buffers_set", ())
        for bname, buf in mod.named_buffers(recurse=False):
            if buf is None or bname in non_persist:
                continue
            full_name = f"{mod_prefix}.{bname}" if mod_prefix else bname
            if _is_peft_adapter_param_name(full_name) or full_name.endswith(".basis"):
                continue
            buf_items.append((full_name, buf))
    buf_items.sort(key=lambda kv: kv[0])

    def _hash_cpu_tensor(item: tuple[str, torch.Tensor]) -> tuple[str, str, str, str]:
        name, t_cpu = item
        t_sha = hashlib.sha256(t_cpu.view(torch.uint8).numpy().tobytes()).hexdigest()
        return (name, str(tuple(t_cpu.shape)), str(t_cpu.dtype), t_sha)

    def _gather_and_hash_ordered(items_in: list[tuple[str, torch.Tensor]], ex: ThreadPoolExecutor) -> list[tuple[str, str, str, str]]:
        # Audit #35 Item 1: ALWAYS run DTensor.full_tensor() SERIALLY on the main thread in identical sorted
        # name order across all ranks so distributed all_gather collectives never race across worker threads;
        # only pure local CPU SHA-256 hashing is parallelized in bounded batches.
        out: list[tuple[str, str, str, str]] = []
        batch_sz = 16
        for start in range(0, len(items_in), batch_sz):
            cpu_batch: list[tuple[str, torch.Tensor]] = []
            for name, t in items_in[start : start + batch_sz]:
                t_local = t.full_tensor() if hasattr(t, "full_tensor") else t
                cpu_batch.append((name, t_local.detach().cpu().contiguous()))
            out.extend(ex.map(_hash_cpu_tensor, cpu_batch))
        return out

    max_workers = min(16, max(1, os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        per_param = _gather_and_hash_ordered(param_items, ex)
        per_buf = _gather_and_hash_ordered(buf_items, ex) if buf_items else []

    h = hashlib.sha256()
    for name, shape_s, dtype_s, t_sha in per_param:
        h.update(f"param:{name}|{shape_s}|{dtype_s}|{t_sha}\n".encode("utf-8"))

    hb = hashlib.sha256()
    for name, shape_s, dtype_s, t_sha in per_buf:
        line = f"buffer:{name}|{shape_s}|{dtype_s}|{t_sha}\n".encode("utf-8")
        hb.update(line)
        h.update(line)
    buf_sha = hb.hexdigest()

    base_cfg = getattr(base_mod, "config", None)
    model_path = str(getattr(base_cfg, "_name_or_path", "") or "")
    cfg_sha = ""
    idx_sha = ""
    shards_sha = ""
    if model_path and os.path.isdir(model_path):
        cfg_p = os.path.join(model_path, "config.json")
        if os.path.isfile(cfg_p):
            cfg_sha = file_sha256(cfg_p)
            h.update(f"file:config.json|{cfg_sha}\n".encode("utf-8"))
        idx_p = os.path.join(model_path, "model.safetensors.index.json")
        shard_rel_paths: list[str] = []
        if os.path.isfile(idx_p):
            idx_sha = file_sha256(idx_p)
            h.update(f"file:model.safetensors.index.json|{idx_sha}\n".encode("utf-8"))
            with open(idx_p, "r", encoding="utf-8") as fh:
                idx_obj = json.load(fh)
            wmap = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
            if isinstance(wmap, dict) and wmap:
                shard_rel_paths = sorted({str(v) for v in wmap.values()})
        elif os.path.isfile(os.path.join(model_path, "model.safetensors")):
            shard_rel_paths = ["model.safetensors"]

        if shard_rel_paths:
            def _hash_shard(rel_name: str) -> tuple[str, str]:
                full_p = os.path.join(model_path, rel_name)
                if not os.path.isfile(full_p):
                    raise FileNotFoundError(f"Referenced base weight shard missing: {full_p}")
                return rel_name, file_sha256(full_p)

            with ThreadPoolExecutor(max_workers=min(8, len(shard_rel_paths))) as ex:
                shard_digests = list(ex.map(_hash_shard, shard_rel_paths))
            hs = hashlib.sha256()
            for rel_name, s_sha in shard_digests:
                sline = f"shard:{rel_name}|{s_sha}\n".encode("utf-8")
                hs.update(sline)
                h.update(sline)
            shards_sha = hs.hexdigest()

    return {
        "base_weights_sha256": h.hexdigest(),
        "base_weights_tensor_count": str(len(per_param)),
        "base_buffers_sha256": buf_sha,
        "base_buffers_count": str(len(per_buf)),
        "base_config_sha256": cfg_sha,
        "base_index_sha256": idx_sha,
        "base_shards_sha256": shards_sha,
    }


def _base_model_identity(peft_model: PeftModel) -> dict[str, str]:
    base_mod = base_transformers_model(peft_model)
    base_cfg = getattr(base_mod, "config", None)
    digest_info = _base_weights_digest(peft_model)
    return {
        "base_model_name_or_path": str(getattr(base_cfg, "_name_or_path", "") or ""),
        "base_model_type": str(getattr(base_cfg, "model_type", "") or ""),
        "base_model_class": type(base_mod).__name__,
        **digest_info,
    }


def save_loopnull_sft_ref_manifest(peft_model: PeftModel, output_dir: str) -> str | None:
    """Persist cryptographic provenance of the frozen Stage-2 KL anchor (`sft_ref` or merged-base) beside each checkpoint."""
    if not has_strict_stage2_reference(peft_model):
        return None
    manifest = getattr(peft_model, "_loopnull_sft_ref_manifest", None)
    if not isinstance(manifest, dict):
        raise RuntimeError(
            "Stage-2 LoopNull PeftModel is active without a verified _loopnull_sft_ref_manifest."
        )
    out_path = os.path.join(output_dir, LOOPNULL_SFT_REF_MANIFEST)
    tmp_path = f"{out_path}.tmp.{os.getpid()}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp_path, out_path)
    return out_path


def _collective_abort_if_any_rank_failed(local_exc: BaseException | None, context: str) -> None:
    """When torch.distributed is active, agree across all ranks BEFORE entering collective tensor gathers so a
    single-rank preflight error (e.g. corrupt manifest JSON on one rank) never leaves peers hung in all_gather."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        if local_exc is not None:
            raise local_exc
        return
    local_msg = f"{type(local_exc).__name__}: {local_exc}" if local_exc is not None else None
    gathered: list[str | None] = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, local_msg)
    if local_exc is not None:
        raise local_exc
    peer_errs = [f"rank {r}: {m}" for r, m in enumerate(gathered) if m is not None]
    if peer_errs:
        raise RuntimeError(f"Aborted {context} due to peer rank failure ({'; '.join(peer_errs)})")


def verify_loopnull_sft_ref_manifest(
    peft_model: PeftModel | None,
    checkpoint_dir: str,
    *,
    policy_payload_present: bool = True,
) -> None:
    """Fail-closed check before restoring RL checkpoint adapters: guarantees `sft_ref` KL anchor identity,
    frozen base-weight digest, and RL policy payload presence cannot drift or silently degrade on resume."""
    manifest_path = os.path.join(checkpoint_dir, LOOPNULL_SFT_REF_MANIFEST)
    has_ref = has_strict_stage2_reference(peft_model)
    exists = os.path.isfile(manifest_path)

    # Audit #35 Item 1 & Audit #57: Complete all local preflight checks & JSON parsing, then agree collectively across
    # all ranks BEFORE either returning early or entering _base_model_identity() FSDP2 all_gather collectives!
    local_exc: BaseException | None = None
    needs_verify = False
    live: dict[str, Any] | None = None
    saved: dict[str, Any] | None = None
    try:
        if (has_ref or exists) and not policy_payload_present:
            raise FileNotFoundError(
                f"Refusing Stage-2 RL resume from {checkpoint_dir}: missing required RL policy adapter payload "
                f"(adapter_model.safetensors) while Stage-2 reference state is active (live_has_ref={has_ref}, ckpt_has_manifest={exists})."
            )
        if not has_ref and not exists:
            needs_verify = False
        elif has_ref and not exists:
            raise FileNotFoundError(
                f"Refusing Stage-2 RL resume from {checkpoint_dir}: live model has strict Stage-2 KL reference "
                f"but checkpoint is missing {LOOPNULL_SFT_REF_MANIFEST}."
            )
        elif exists and not has_ref:
            raise ValueError(
                f"Refusing resume from Stage-2 RL checkpoint {checkpoint_dir}: checkpoint carries {LOOPNULL_SFT_REF_MANIFEST} "
                f"but live model has neither loopnull_sft_init_path nor loopnull_merged_base_ref enabled."
            )
        else:
            assert peft_model is not None
            live_raw = getattr(peft_model, "_loopnull_sft_ref_manifest", None)
            if not isinstance(live_raw, dict):
                raise RuntimeError("Live Stage-2 PeftModel is missing _loopnull_sft_ref_manifest.")
            with open(manifest_path, "r", encoding="utf-8") as fh:
                saved_raw = json.load(fh)
            if not isinstance(saved_raw, dict):
                raise ValueError(f"Invalid {manifest_path}: expected JSON object.")
            live_mode = live_raw.get("mode", "sft_ref_adapter")
            saved_mode = saved_raw.get("mode", "sft_ref_adapter")
            if live_mode != saved_mode:
                raise ValueError(
                    f"Refusing Stage-2 RL resume from {checkpoint_dir}: KL reference mode mismatch "
                    f"(checkpoint={saved_mode!r} != live={live_mode!r})."
                )
            live = live_raw
            saved = saved_raw
            needs_verify = True
    except BaseException as exc:
        local_exc = exc

    _collective_abort_if_any_rank_failed(local_exc, f"Stage-2 manifest preflight for {checkpoint_dir}")
    if not needs_verify:
        return
    assert peft_model is not None and live is not None and saved is not None

    live_now_base = _base_model_identity(peft_model)
    mismatches: list[str] = []
    ref_mode = live.get("mode", "sft_ref_adapter")
    req_keys = (
        ("basis_sha256",)
        if ref_mode == "merged_base_ref"
        else ("adapter_safetensors_sha256", "adapter_config_sha256", "sidecar_sha256", "basis_sha256")
    )
    for key in req_keys:
        if not saved.get(key) or saved.get(key) != live.get(key):
            mismatches.append(f"{key}: checkpoint={saved.get(key)!r} != live={live.get(key)!r}")
    for bkey in (
        "base_model_name_or_path",
        "base_model_type",
        "base_model_class",
        "base_weights_sha256",
        "base_weights_tensor_count",
        "base_buffers_sha256",
        "base_buffers_count",
    ):
        if not saved.get(bkey) or saved.get(bkey) != live.get(bkey) or saved.get(bkey) != live_now_base.get(bkey):
            mismatches.append(
                f"{bkey}: checkpoint={saved.get(bkey)!r} vs init_live={live.get(bkey)!r} vs current_live={live_now_base.get(bkey)!r}"
            )
    for opt_key in ("base_config_sha256", "base_index_sha256", "base_shards_sha256"):
        if saved.get(opt_key, "") != live.get(opt_key, "") or saved.get(opt_key, "") != live_now_base.get(opt_key, ""):
            mismatches.append(
                f"{opt_key}: checkpoint={saved.get(opt_key)!r} vs init_live={live.get(opt_key)!r} vs current_live={live_now_base.get(opt_key)!r}"
            )
    if abs(float(saved.get("scale", -1.0)) - float(live.get("scale", -2.0))) > 1e-9:
        mismatches.append(f"scale: checkpoint={saved.get('scale')!r} != live={live.get('scale')!r}")
    if mismatches:
        raise ValueError(
            f"Refusing Stage-2 RL resume from {checkpoint_dir}: KL reference anchor mismatch ("
            + "; ".join(mismatches)
            + ")"
        )


def verify_loopnull_post_setup(
    model: nn.Module,
    init_summary: dict[str, Any] | None = None,
    *,
    expected_count: int | None = None,
) -> dict[str, Any]:
    """Verify AFTER distributed mode setup & FSDP2 wrapping that every Core SubspaceLoraA.weight (U)
    retains its exact deliberate dtype and byte-for-byte values with zero silent rounding."""
    peft_model = find_peft_model(model)
    if peft_model is None:
        raise RuntimeError("verify_loopnull_post_setup requires a PeftModel.")
    expected: dict[str, tuple[str, str]] = getattr(peft_model, "_loopnull_post_setup_expected_u", {})
    if not expected:
        raise RuntimeError(
            "verify_loopnull_post_setup failed: missing or empty _loopnull_post_setup_expected_u hash snapshot on PeftModel."
        )

    checked = 0
    for sub_name, sub_mod in iter_subspace_lora_a(peft_model):
        if sub_name not in expected:
            raise RuntimeError(f"Unexpected SubspaceLoraA after distributed setup: {sub_name}")
        exp_dtype, exp_sha = expected[sub_name]
        u = sub_mod.weight
        if not u.requires_grad:
            raise RuntimeError(f"SubspaceLoraA.weight (U) lost requires_grad after distributed setup: {sub_name}")
        if str(u.dtype) != exp_dtype:
            raise RuntimeError(
                f"SubspaceLoraA.weight (U) dtype drifted during distributed setup on {sub_name}: "
                f"got {u.dtype}, expected {exp_dtype}"
            )
        u_local = u.full_tensor() if hasattr(u, "full_tensor") else u
        if not torch.isfinite(u_local).all():
            raise RuntimeError(f"Non-finite SubspaceLoraA.weight (U) after distributed setup: {sub_name}")
        cur_sha = _tensor_bytes_sha256(u_local)
        if cur_sha != exp_sha:
            raise RuntimeError(
                f"SubspaceLoraA.weight (U) mutated/rounded during distributed setup on {sub_name}: "
                f"sha {cur_sha[:12]} != expected {exp_sha[:12]}"
            )
        checked += 1

    if checked != len(expected):
        raise RuntimeError(f"Post-setup Core U count mismatch: checked {checked} != expected {len(expected)}")
    cert_count = expected_count
    if cert_count is None and init_summary is not None and "warmstart_core_u_count" in init_summary:
        cert_count = int(init_summary["warmstart_core_u_count"])
    if cert_count is not None and checked != cert_count:
        raise RuntimeError(f"Post-setup Core U certified count mismatch: checked {checked} != certified {cert_count}")
    if init_summary is not None:
        init_summary["post_setup_verified_u_tensors"] = checked
    return {"verified_u_tensors": checked}


@contextmanager
def sft_reference_adapter_context(peft_model: PeftModel) -> Iterator[None]:
    """FSDP2-safe forward-only switch to frozen `sft_ref` adapter WITHOUT mutating any `requires_grad`!"""
    if not has_sft_reference_adapter(peft_model):
        raise RuntimeError(f"Expected frozen reference adapter {LOOPNULL_SFT_REF_ADAPTER!r} on PeftModel.")
    saved: list[tuple[BaseTunerLayer, Any, bool]] = []
    for mod in peft_model.modules():
        if isinstance(mod, BaseTunerLayer):
            if LOOPNULL_SFT_REF_ADAPTER not in getattr(mod, "lora_A", {}) or LOOPNULL_SFT_REF_ADAPTER not in getattr(mod, "lora_B", {}):
                raise RuntimeError(f"BaseTunerLayer {type(mod).__name__} is missing reference adapter {LOOPNULL_SFT_REF_ADAPTER!r}.")
            saved.append((mod, mod._active_adapter, bool(getattr(mod, "_disable_adapters", False))))
    if not saved:
        raise RuntimeError("No BaseTunerLayer modules found on PeftModel for SFT reference context.")
    try:
        for mod, _, _ in saved:
            mod._active_adapter = [LOOPNULL_SFT_REF_ADAPTER]
            mod._disable_adapters = False
        yield
    finally:
        for mod, prev_active, prev_disabled in saved:
            mod._active_adapter = prev_active
            mod._disable_adapters = prev_disabled
        # Under FSDP2 ZeRO-2 (reshard_after_forward=False), a no_grad reference pass leaves
        # unsharded detached params resident; reshard cleanly so the next forward/backward reads fresh shards!
        from halo.distributed.fsdp import reshard_fsdp2_modules

        reshard_fsdp2_modules(peft_model)


def _live_single_adapter_tensors(peft_model: PeftModel, adapter_name: str = "default") -> dict[str, torch.Tensor]:
    live = dict(peft_model.named_parameters(remove_duplicate=False))
    stand_ins = {name: torch.empty(tensor.shape, dtype=tensor.dtype, device="meta") for name, tensor in live.items()}
    live_by_id = {id(stand_ins[name]): tensor for name, tensor in live.items()}
    selected = get_peft_model_state_dict(
        peft_model, state_dict=stand_ins, adapter_name=adapter_name, save_embedding_layers=False
    )
    mapped = {key: live_by_id.get(id(tensor), tensor) for key, tensor in selected.items()}
    if any(t.is_meta for t in mapped.values()):
        raise RuntimeError("PEFT adapter selection returned unbacked meta tensors during Stage-2 SFT warm-start.")
    return mapped


def initialize_loopnull_on_peft_model(
    model: nn.Module,
    config: LoopNullConfig,
    *,
    adapter_name: str = "default",
) -> dict[str, Any]:
    """Initialize LoopNull on a PeftModel; when `config.loopnull_sft_init_path` is set, attach a frozen
    `sft_ref` KL anchor adapter and warm-start `adapter_name` weights-only from the SFT checkpoint + raw U
    sidecar, deliberately aligning trainable weights to surrounding base storage dtype (BF16 under bf16: true,
    FP32 under fp32_non_ep_params: true) with explicit verified conversion bounds."""
    config.validate()
    if not config.loopnull_enabled:
        return {"enabled": False, "wrapped": 0}
    if not config.loopnull_sft_init_path:
        summary = apply_loopnull_to_peft_model(model, config, adapter_name=adapter_name)
        if config.loopnull_merged_base_ref:
            peft_model = find_peft_model(model)
            if peft_model is None:
                raise ValueError("loopnull_merged_base_ref requires a PeftModel (use_peft=True).")
            base_ident = _base_model_identity(peft_model)
            expected_u: dict[str, tuple[str, str]] = {}
            for sub_name, sub_mod in iter_subspace_lora_a(peft_model):
                expected_u[sub_name] = (str(sub_mod.weight.dtype), _tensor_bytes_sha256(sub_mod.weight))
            peft_model._loopnull_post_setup_expected_u = expected_u
            manifest = {
                "version": 1,
                "mode": "merged_base_ref",
                "sft_ref_adapter": None,
                "basis_sha256": summary["basis_sha256"],
                "scale": float(config.loopnull_scale),
                "warmstart_core_u_count": len(expected_u),
                **base_ident,
            }
            peft_model._loopnull_sft_ref_manifest = manifest
            summary.update({"mode": "merged_base_ref", "warmstart_core_u_count": len(expected_u), **base_ident})
        return summary

    peft_model = find_peft_model(model)
    if peft_model is None:
        raise ValueError("initialize_loopnull_on_peft_model requires a PeftModel (use_peft=True).")
    if adapter_name not in peft_model.peft_config:
        raise KeyError(f"Expected trainable adapter {adapter_name!r} on PeftModel.")
    if LOOPNULL_SFT_REF_ADAPTER in peft_model.peft_config:
        raise RuntimeError(f"Reference adapter {LOOPNULL_SFT_REF_ADAPTER!r} is already loaded on PeftModel.")

    sft_dir = config.loopnull_sft_init_path
    audit = verify_sft_checkpoint_for_loopnull_rl(sft_dir, config, peft_model, adapter_name=adapter_name)
    digests = audit["_verified_digests"]
    was_training = peft_model.training

    # 1. Attach frozen `sft_ref` on stock PeftModel BEFORE wrapping `default` in SubspaceLoraA.
    load_res = peft_model.load_adapter(
        sft_dir,
        adapter_name=LOOPNULL_SFT_REF_ADAPTER,
        is_trainable=False,
        autocast_adapter_dtype=False,
    )
    if load_res is None:
        raise RuntimeError("PEFT load_adapter returned None instead of IncompatibleKeys receipt.")
    missing = list(getattr(load_res, "missing_keys", []) or [])
    unexpected = list(getattr(load_res, "unexpected_keys", []) or [])
    if missing or unexpected:
        raise RuntimeError(
            f"SFT reference load_adapter key discrepancies rejected: "
            f"missing={len(missing)} ({missing[:5]}), unexpected={len(unexpected)} ({unexpected[:5]})"
        )

    # Align frozen `sft_ref` dtype to surrounding base layer storage dtype (FSDP2 uniform-dtype & wire-dtype invariant).
    ref_layers = 0
    base_dtypes: set[torch.dtype] = set()
    for mod in peft_model.modules():
        if isinstance(mod, PeftLoraLinear):
            if LOOPNULL_SFT_REF_ADAPTER not in mod.lora_A or LOOPNULL_SFT_REF_ADAPTER not in mod.lora_B:
                raise RuntimeError("PeftLoraLinear missing loaded sft_ref adapter.")
            base_w = mod.get_base_layer().weight
            base_dtypes.add(base_w.dtype)
            ref_a = mod.lora_A[LOOPNULL_SFT_REF_ADAPTER].weight
            ref_b = mod.lora_B[LOOPNULL_SFT_REF_ADAPTER].weight
            if not (torch.isfinite(ref_a).all() and torch.isfinite(ref_b).all()):
                raise RuntimeError("Non-finite weights in loaded sft_ref adapter.")
            with torch.no_grad():
                if ref_a.dtype != base_w.dtype or ref_a.device != base_w.device:
                    ref_a.data = ref_a.data.to(device=base_w.device, dtype=base_w.dtype)
                if ref_b.dtype != base_w.dtype or ref_b.device != base_w.device:
                    ref_b.data = ref_b.data.to(device=base_w.device, dtype=base_w.dtype)
            ref_a.requires_grad_(False)
            ref_b.requires_grad_(False)
            mod.lora_A[adapter_name].weight.requires_grad_(True)
            mod.lora_B[adapter_name].weight.requires_grad_(True)
            mod._active_adapter = [adapter_name]
            mod._disable_adapters = False
            ref_layers += 1
    if ref_layers == 0:
        raise RuntimeError("Loaded sft_ref matched 0 PeftLoraLinear layers.")
    if len(base_dtypes) != 1:
        raise RuntimeError(f"Non-uniform base layer dtypes across adapted PeftLoraLinear layers: {sorted(str(d) for d in base_dtypes)}")
    target_dtype = next(iter(base_dtypes))

    peft_model.train(was_training)
    if peft_model.active_adapter != adapter_name:
        peft_model.base_model.active_adapter = adapter_name

    # 2. Wrap ONLY trainable `adapter_name` (`default`) with SubspaceLoraA; `sft_ref` stays stock nn.Linear.
    summary = apply_loopnull_to_peft_model(model, config, adapter_name=adapter_name)
    for sub_name, _ in iter_subspace_lora_a(peft_model):
        if f".lora_A.{adapter_name}" not in sub_name:
            raise RuntimeError(f"Unexpected SubspaceLoraA outside {adapter_name!r}: {sub_name}")

    # 3. Warm-start `adapter_name` weights-only from verified SFT checkpoint + raw U sidecar,
    # deliberately aligning to `target_dtype` (matching FSDP2 uniform-dtype & vLLM wire dtype) with explicit bounds.
    sft_state = safetensors_load_file(os.path.join(sft_dir, "adapter_model.safetensors"), device="cpu")
    remapped = remap_loopnull_restore_state(peft_model, dict(sft_state), sft_dir, adapter_name=adapter_name)
    live_tensors = _live_single_adapter_tensors(peft_model, adapter_name=adapter_name)
    if set(remapped.keys()) != set(live_tensors.keys()):
        miss = sorted(set(live_tensors) - set(remapped))
        extra = sorted(set(remapped) - set(live_tensors))
        raise RuntimeError(
            f"Stage-2 SFT warm-start key mismatch: missing={len(miss)} ({miss[:5]}), extra={len(extra)} ({extra[:5]})"
        )

    nonzero_b = 0
    max_cast_abs_err = 0.0
    max_cast_rel_err = 0.0
    with torch.no_grad():
        for key in sorted(remapped.keys()):
            val = remapped[key]
            target = live_tensors[key]
            if tuple(val.shape) != tuple(target.shape):
                raise RuntimeError(
                    f"Stage-2 SFT warm-start shape mismatch on {key}: saved={tuple(val.shape)} vs live={tuple(target.shape)}"
                )
            if not torch.isfinite(val).all():
                raise RuntimeError(f"Non-finite Stage-2 SFT warm-start tensor: {key}")
            cast_val = val.to(device=target.device, dtype=target_dtype)
            if not torch.isfinite(cast_val).all():
                raise RuntimeError(f"Non-finite Stage-2 SFT warm-start tensor after cast to {target_dtype}: {key}")
            diff_f = cast_val.float() - val.to(device=target.device, dtype=torch.float32)
            abs_err = float(diff_f.abs().max().item())
            val_norm = float(torch.linalg.norm(val.float()).item())
            rel_err = float(torch.linalg.norm(diff_f).item()) / max(val_norm, 1e-8) if val_norm > 0.0 else abs_err
            if val.dtype == target_dtype and abs_err > 0.0:
                raise RuntimeError(f"Same-dtype warm-start copy was not bit-exact on {key}: abs_err={abs_err}")
            if abs_err > LOOPNULL_WARMSTART_MAX_CAST_ABS_ERR or rel_err > LOOPNULL_WARMSTART_MAX_CAST_REL_ERR:
                raise RuntimeError(
                    f"Stage-2 SFT warm-start cast to {target_dtype} exceeded error bounds on {key}: "
                    f"abs_err={abs_err:.6f} (max {LOOPNULL_WARMSTART_MAX_CAST_ABS_ERR}), "
                    f"rel_err={rel_err:.6f} (max {LOOPNULL_WARMSTART_MAX_CAST_REL_ERR})"
                )
            max_cast_abs_err = max(max_cast_abs_err, abs_err)
            max_cast_rel_err = max(max_cast_rel_err, rel_err)
            was_req_grad = bool(target.requires_grad)
            target.data = cast_val.clone()
            target.requires_grad_(was_req_grad)
            if "lora_B" in key and float(target.detach().float().abs().max().item()) > 0.0:
                nonzero_b += 1
    if nonzero_b == 0:
        raise RuntimeError("Stage-2 SFT warm-start produced zero non-zero lora_B tensors!")

    # Snapshot expected post-distributed-setup Core U dtypes & raw byte hashes (for verify_loopnull_post_setup).
    expected_u: dict[str, tuple[str, str]] = {}
    for sub_name, sub_mod in iter_subspace_lora_a(peft_model):
        expected_u[sub_name] = (str(sub_mod.weight.dtype), _tensor_bytes_sha256(sub_mod.weight))
    peft_model._loopnull_post_setup_expected_u = expected_u

    base_ident = audit["_verified_base_identity"]
    manifest = {
        "version": 1,
        "sft_init_path": os.path.abspath(sft_dir),
        "sft_ref_adapter": LOOPNULL_SFT_REF_ADAPTER,
        "adapter_safetensors_sha256": digests["adapter_safetensors_sha256"],
        "adapter_config_sha256": digests["adapter_config_sha256"],
        "sidecar_sha256": digests["sidecar_sha256"],
        "basis_sha256": digests["basis_sha256"],
        "scale": float(config.loopnull_scale),
        "warmstart_dtype": str(target_dtype),
        "warmstart_max_cast_abs_err": float(max_cast_abs_err),
        "warmstart_max_cast_rel_err": float(max_cast_rel_err),
        "warmstart_core_u_count": len(expected_u),
        **base_ident,
    }
    peft_model._loopnull_sft_ref_manifest = manifest

    summary.update(
        {
            "sft_init_path": sft_dir,
            "sft_ref_adapter": LOOPNULL_SFT_REF_ADAPTER,
            "sft_ref_layers": ref_layers,
            "restored_tensors": len(remapped),
            "nonzero_b_tensors": nonzero_b,
            "adapter_safetensors_sha256": digests["adapter_safetensors_sha256"],
            "adapter_config_sha256": digests["adapter_config_sha256"],
            "sidecar_sha256": digests["sidecar_sha256"],
            "basis_sha256": digests["basis_sha256"],
            "warmstart_dtype": str(target_dtype),
            "warmstart_max_cast_abs_err": float(max_cast_abs_err),
            "warmstart_max_cast_rel_err": float(max_cast_rel_err),
            "warmstart_core_u_count": len(expected_u),
            **base_ident,
        }
    )
    logger.info(
        "LoopNull Stage-2 SFT handoff complete: attached frozen %r (%d layers) and warm-started %r "
        "(%d tensors, %d core U in %s, max_cast_abs=%.6f, max_cast_rel=%.6f, %d nonzero B) from %s",
        LOOPNULL_SFT_REF_ADAPTER,
        ref_layers,
        adapter_name,
        len(remapped),
        len(expected_u),
        target_dtype,
        max_cast_abs_err,
        max_cast_rel_err,
        nonzero_b,
        sft_dir,
    )
    return summary
