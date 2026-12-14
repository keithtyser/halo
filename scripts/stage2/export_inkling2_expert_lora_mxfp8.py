#!/usr/bin/env python3
"""Astra Audit #56-hardened Inkling-2-Mini Mixed Attention + Native MoE Expert LoRA -> All-MXFP8 Exporter.

Fixes EVERY Audit #56 P0/P1/P2 finding:
  1. Reads Halo's exact mixed-adapter schema (`peft_type == "LORA_WITH_EP_EXPERT_LORA"`, expert config
     under `ep_expert_lora`, independent attention and expert scaling), rejects duplicate normalized
     keys, NaN/Inf tensors, wrong shapes/expert counts, and enforces exact 120 attention pairs +
     48 expert pairs = 336 tensors = 404,078,592 elements (explicit ValueError, zero assertions).
  2. Streams directly from the actual training release (`/home/keith/halo-scratch/models/Inkling-2-Mini`):
       - Preserves ALL ~1,000+ non-adapted non-expert tensors byte-for-byte with original dtypes
         (eliminates the 360 FP32 conversion drifts in Inkling-2-Mini-bf16).
       - Dequantizes Layers 0-19 (NVFP4) and Layers 20-23 (MXFP8) directly from the release's exact
         packed weights in bounded 16-expert chunks (low host RSS), folds fp32 deltas, and quantizes
         directly from fp32 using Halo's bit-identical `quantize_mxfp8(..., axis=-1)`.
       - Supports `--zero-delta` to produce the exact zero-adapter all-MXFP8 control checkpoint.
  3. Safe atomic publication: refuses any existing destination, writes to a fresh disjoint sibling
     temp directory, validates index/shards/quant config, records full SHA-256 provenance and per-bank
     EP-half delta-retention + saturation diagnostics, then atomically renames into place.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from halo.checkpoint.adapters import (
    EXPERT_LORA_CONFIG_KEY,
    MIXED_EXPERT_LORA_PEFT_TYPE,
)
from halo.checkpoint.format import DEFAULT_MAX_SHARD_SIZE
from halo.checkpoint.writing import StreamingShardWriter
from halo.kernels.lowp.quantization import quantize_mxfp8
from halo.models.moe.expert_layout import interleave_gate_up, split_interleaved_gate_up
from halo.models.moe.expert_lora_spec import expert_lora_delta

ATTN_PROJ_TO_HUB = {
    "q_proj": "wq_du",
    "k_proj": "wk_dv",
    "v_proj": "wv_dv",
    "o_proj": "wo_ud",
    "relative_position_bias": "wr_du",
}

EXPECTED_ATTN_SHAPES = {
    "wq_du": (3072, 2304),
    "wk_dv": (1024, 2304),
    "wv_dv": (1024, 2304),
    "wo_ud": (2304, 3072),
    "wr_du": (384, 2304),
}

EXPECTED_EXPERT_SHAPES = {
    "gate_up_proj": (128, 2304, 2304),  # [E, K, N]
    "down_proj": (128, 1152, 2304),     # [E, K, N]
}

_ATTN_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?"
    r"layers\.(?P<layer>\d+)\.self_attn\."
    r"(?P<proj>q_proj|k_proj|v_proj|o_proj|relative_position_bias)\.linear\."
    r"lora_(?P<half>[AB])(?:\.default)?\.weight$"
)

_EXPERT_RE = re.compile(
    r"^(?:base_model\.model\.)?(?:model\.)?(?:language_model\.)?"
    r"layers\.(?P<layer>\d+)\.mlp\.experts\."
    r"(?P<attr>gate_up_proj|down_proj)\.lora_(?P<half>[AB])$"
)

_EXPERT_HUB_RE = re.compile(
    r"^model\.llm\.layers\.(?P<layer>\d+)\.mlp\.experts\.(?P<w>w13_weight|w2_weight)"
    r"(?P<suffix>|_scale|_amax|_outer_scale_denominator)$"
)

_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
_BYTE_TO_E2M1_CACHE: torch.Tensor | None = None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _byte_to_e2m1() -> torch.Tensor:
    global _BYTE_TO_E2M1_CACHE
    if _BYTE_TO_E2M1_CACHE is None:
        vals = torch.tensor(_E2M1_VALUES, dtype=torch.float32)
        b = torch.arange(256, dtype=torch.long)
        _BYTE_TO_E2M1_CACHE = torch.stack((vals[b & 0xF], vals[b >> 4]), dim=-1)
    return _BYTE_TO_E2M1_CACHE


def dequantize_release_expert_chunk(
    weight_chunk: torch.Tensor,
    scale_chunk: torch.Tensor,
    amax_chunk: torch.Tensor | None,
    denom: torch.Tensor | None,
) -> torch.Tensor:
    """Exact Inkling2LoopDequantizeExperts decode to FP32 for a chunk of experts [c, N, K]."""
    block_scale = scale_chunk.float()
    if amax_chunk is None:
        vals = weight_chunk.float().view(*block_scale.shape, 32)
        vals = vals * torch.exp2(block_scale - 127.0)[..., None]
        return vals.reshape(weight_chunk.shape[0], weight_chunk.shape[1], weight_chunk.shape[2])
    if denom is None:
        raise ValueError("NVFP4 bank has amax without outer_scale_denominator")
    lut = _byte_to_e2m1()
    codes = weight_chunk.to(torch.uint8).long()
    vals = lut[codes].view(*block_scale.shape, 16) * block_scale[..., None]
    factor = (amax_chunk.float() / denom.float())[:, None, None, None]
    return (vals * factor).reshape(weight_chunk.shape[0], weight_chunk.shape[1], weight_chunk.shape[2] * 2)


def _scaling(r: int, alpha: float, use_rslora: bool) -> float:
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank r={r}")
    return float(alpha) / math.sqrt(float(r)) if use_rslora else float(alpha) / float(r)


def parse_mixed_adapter(
    adapter_dir: Path,
    *,
    expected_num_layers: int = 24,
    expected_num_experts: int = 128,
) -> dict[str, Any]:
    """Strictly parse and validate a Halo LORA_WITH_EP_EXPERT_LORA adapter checkpoint."""
    cfg_path = adapter_dir / "adapter_config.json"
    weights_path = adapter_dir / "adapter_model.safetensors"
    if not cfg_path.is_file() or not weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json or adapter_model.safetensors in {adapter_dir}")

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    peft_type = cfg.get("peft_type")
    if peft_type != MIXED_EXPERT_LORA_PEFT_TYPE:
        raise ValueError(
            f"Expected peft_type={MIXED_EXPERT_LORA_PEFT_TYPE!r} in {cfg_path}, got {peft_type!r}"
        )
    if EXPERT_LORA_CONFIG_KEY not in cfg or not isinstance(cfg[EXPERT_LORA_CONFIG_KEY], dict):
        raise ValueError(f"Missing required {EXPERT_LORA_CONFIG_KEY!r} dict in {cfg_path}")

    attn_r = int(cfg["r"])
    attn_alpha = float(cfg["lora_alpha"])
    attn_rslora = bool(cfg.get("use_rslora", False))
    if bool(cfg.get("use_dora", False)):
        raise ValueError("DoRA is not supported by this exporter")
    if cfg.get("alpha_pattern"):
        raise ValueError("Non-empty alpha_pattern is not supported by this exporter")
    attn_scaling = _scaling(attn_r, attn_alpha, attn_rslora)

    exp_cfg = cfg[EXPERT_LORA_CONFIG_KEY]
    exp_r = int(exp_cfg["r"])
    if "lora_alpha" not in exp_cfg:
        raise ValueError(f"Missing 'lora_alpha' in {EXPERT_LORA_CONFIG_KEY} of {cfg_path}")
    exp_alpha = float(exp_cfg["lora_alpha"])
    exp_rslora = bool(exp_cfg.get("use_rslora", False))
    exp_scaling = _scaling(exp_r, exp_alpha, exp_rslora)

    tensors = load_file(str(weights_path), device="cpu")
    attn_pairs: dict[str, dict[str, torch.Tensor]] = {}
    expert_pairs: dict[str, dict[str, Any]] = {}
    unmatched: list[str] = []
    total_elements = 0

    for k, v in tensors.items():
        if not torch.isfinite(v).all():
            raise ValueError(f"Non-finite values in adapter tensor {k}")
        total_elements += int(v.numel())

        m_a = _ATTN_RE.match(k)
        if m_a:
            layer = int(m_a.group("layer"))
            if not (0 <= layer < expected_num_layers):
                raise ValueError(f"Out-of-range layer index {layer} in {k}")
            hub_proj = ATTN_PROJ_TO_HUB[m_a.group("proj")]
            half = m_a.group("half")
            hub_key = f"model.llm.layers.{layer}.attn.{hub_proj}.weight"
            slot = attn_pairs.setdefault(hub_key, {})
            if half in slot:
                raise ValueError(f"Duplicate normalized attention adapter key for {hub_key} ({half}): {k}")
            out_f, in_f = EXPECTED_ATTN_SHAPES[hub_proj]
            exp_shape = (attn_r, in_f) if half == "A" else (out_f, attn_r)
            if tuple(v.shape) != exp_shape:
                raise ValueError(f"Attention tensor {k} shape {tuple(v.shape)} != expected {exp_shape}")
            slot[half] = v
            continue

        m_e = _EXPERT_RE.match(k)
        if m_e:
            layer = int(m_e.group("layer"))
            if not (0 <= layer < expected_num_layers):
                raise ValueError(f"Out-of-range layer index {layer} in {k}")
            attr = m_e.group("attr")
            half = m_e.group("half")
            hub_proj = "w13_weight" if attr == "gate_up_proj" else "w2_weight"
            hub_key = f"model.llm.layers.{layer}.mlp.experts.{hub_proj}"
            slot = expert_pairs.setdefault(hub_key, {"attr": attr})
            if half in slot:
                raise ValueError(f"Duplicate normalized expert adapter key for {hub_key} ({half}): {k}")
            e_cnt, k_dim, n_dim = EXPECTED_EXPERT_SHAPES[attr]
            if e_cnt != expected_num_experts:
                raise ValueError(f"Unexpected expert count {e_cnt}")
            exp_shape = (expected_num_experts, k_dim, exp_r) if half == "A" else (expected_num_experts, exp_r, n_dim)
            if tuple(v.shape) != exp_shape:
                raise ValueError(f"Expert tensor {k} shape {tuple(v.shape)} != expected {exp_shape}")
            slot[half] = v
            continue

        unmatched.append(k)

    if unmatched:
        raise ValueError(f"Refusing to drop {len(unmatched)} unrecognized adapter tensor(s): {unmatched[:6]}")

    expected_attn_keys = {
        f"model.llm.layers.{layer}.attn.{hub_proj}.weight"
        for layer in range(expected_num_layers)
        for hub_proj in EXPECTED_ATTN_SHAPES
    }
    expected_expert_keys = {
        f"model.llm.layers.{layer}.mlp.experts.{hub_proj}"
        for layer in range(expected_num_layers)
        for hub_proj in ("w13_weight", "w2_weight")
    }

    missing_attn = sorted(expected_attn_keys - set(attn_pairs))
    missing_exp = sorted(expected_expert_keys - set(expert_pairs))
    if missing_attn or missing_exp:
        raise ValueError(
            f"Incomplete mixed adapter: missing {len(missing_attn)} attention pairs (e.g. {missing_attn[:3]}), "
            f"missing {len(missing_exp)} expert pairs (e.g. {missing_exp[:3]})"
        )
    for hk, pair in attn_pairs.items():
        if set(pair.keys()) != {"A", "B"}:
            raise ValueError(f"Incomplete attention pair for {hk}: {sorted(pair.keys())}")
    for hk, pair in expert_pairs.items():
        if not {"A", "B"}.issubset(pair.keys()):
            raise ValueError(f"Incomplete expert pair for {hk}: {sorted(pair.keys())}")

    expected_attn_elems = sum(
        attn_r * (in_f + out_f) for _ in range(expected_num_layers) for out_f, in_f in EXPECTED_ATTN_SHAPES.values()
    )
    expected_exp_elems = sum(
        expected_num_experts * exp_r * (k_dim + n_dim)
        for _ in range(expected_num_layers)
        for _, k_dim, n_dim in EXPECTED_EXPERT_SHAPES.values()
    )
    expected_total_elems = expected_attn_elems + expected_exp_elems
    if len(tensors) != 2 * (len(expected_attn_keys) + len(expected_expert_keys)):
        raise ValueError(
            f"Expected {2 * (len(expected_attn_keys) + len(expected_expert_keys))} tensors, got {len(tensors)}"
        )
    if total_elements != expected_total_elems:
        raise ValueError(f"Total adapter elements {total_elements} != expected {expected_total_elems}")

    return {
        "attn_pairs": attn_pairs,
        "expert_pairs": expert_pairs,
        "attn_r": attn_r,
        "attn_alpha": attn_alpha,
        "attn_rslora": attn_rslora,
        "attn_scaling": attn_scaling,
        "exp_r": exp_r,
        "exp_alpha": exp_alpha,
        "exp_rslora": exp_rslora,
        "exp_scaling": exp_scaling,
        "total_tensors": len(tensors),
        "total_elements": total_elements,
        "adapter_config_sha256": _sha256_file(cfg_path),
        "adapter_weights_sha256": _sha256_file(weights_path),
    }


def compute_expert_hub_delta_chunk(
    attr: str, lora_a_chunk: torch.Tensor, lora_b_chunk: torch.Tensor, scaling: float
) -> torch.Tensor:
    """Compute exact fp32 delta in Inkling-2 Hub [chunk_E, N, K] interleaved layout."""
    delta_kn = expert_lora_delta(lora_a_chunk, lora_b_chunk, scaling)
    if attr == "gate_up_proj":
        gate, up = delta_kn.chunk(2, dim=-1)
        delta_kn = interleave_gate_up(gate, up)
    elif attr != "down_proj":
        raise ValueError(f"Unsupported expert attr: {attr}")
    return delta_kn.transpose(1, 2).contiguous()


def build_all_mxfp8_quant_config(release_quant_cfg: dict, num_layers: int = 24) -> dict:
    """Move all layers 0..num_layers-1 w13_weight & w2_weight into compute_dtype='mxfp8'."""
    cfg = json.loads(json.dumps(release_quant_cfg))
    all_expert_keys = sorted(
        f"model.llm.layers.{i}.mlp.experts.{w}"
        for i in range(num_layers)
        for w in ("w13_weight", "w2_weight")
    )
    new_groups = []
    mxfp8_found = False
    for g in cfg["model"]["parameter_groups"]:
        if g["compute_dtype"] == "nvfp4":
            continue
        if g["compute_dtype"] == "mxfp8":
            g = dict(g)
            g["tensors"] = all_expert_keys
            mxfp8_found = True
        new_groups.append(g)
    if not mxfp8_found:
        raise ValueError("No mxfp8 parameter group found in release hf_quant_config.json")
    cfg["model"]["parameter_groups"] = new_groups
    return cfg


def _is_ancestor_or_same(a: Path, b: Path) -> bool:
    ar, br = a.resolve(), b.resolve()
    return ar == br or ar in br.parents or br in ar.parents


def export_mxfp8_checkpoint(
    *,
    adapter_dir: Path | None,
    release_base: Path,
    output_dir: Path,
    zero_delta: bool = False,
    expert_chunk_size: int = 16,
    max_shard_size: str = DEFAULT_MAX_SHARD_SIZE,
) -> dict[str, Any]:
    if zero_delta and adapter_dir is not None:
        raise ValueError("Pass either --adapter-dir or --zero-delta, not both.")
    if not zero_delta and adapter_dir is None:
        raise ValueError("--adapter-dir is required unless --zero-delta is set.")

    for src in [release_base] + ([adapter_dir] if adapter_dir is not None else []):
        if _is_ancestor_or_same(output_dir, src):
            raise ValueError(f"Refusing overlapping output_dir={output_dir} with source={src}")
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing output_dir={output_dir}. Choose a fresh path.")

    parsed: dict[str, Any] | None = None
    attn_pairs: dict[str, dict[str, torch.Tensor]] = {}
    expert_pairs: dict[str, dict[str, Any]] = {}
    attn_scaling = 0.0
    exp_scaling = 0.0
    if not zero_delta:
        if adapter_dir is None:
            raise ValueError("adapter_dir is required")
        parsed = parse_mixed_adapter(adapter_dir)
        attn_pairs = parsed["attn_pairs"]
        expert_pairs = parsed["expert_pairs"]
        attn_scaling = parsed["attn_scaling"]
        exp_scaling = parsed["exp_scaling"]
        print(
            f"Validated Halo mixed adapter {adapter_dir}: "
            f"{len(attn_pairs)} attn pairs (r={parsed['attn_r']}, s={attn_scaling:.4f}), "
            f"{len(expert_pairs)} expert pairs (r={parsed['exp_r']}, s={exp_scaling:.4f}), "
            f"total_elements={parsed['total_elements']:,d}"
        )
    else:
        print(f"Running --zero-delta all-MXFP8 control export from {release_base}")

    rel_idx_path = release_base / "model.safetensors.index.json"
    rel_idx = json.loads(rel_idx_path.read_text(encoding="utf-8"))
    weight_map: dict[str, str] = rel_idx["weight_map"]

    expert_banks: dict[str, dict[str, str]] = {}
    other_keys_by_shard: dict[str, list[str]] = {}
    for k, shard in weight_map.items():
        m = _EXPERT_HUB_RE.match(k)
        if m:
            base_k = f"model.llm.layers.{m.group('layer')}.mlp.experts.{m.group('w')}"
            suf = m.group("suffix") or "weight"
            expert_banks.setdefault(base_k, {})[suf] = shard
        else:
            other_keys_by_shard.setdefault(shard, []).append(k)

    if len(expert_banks) != 48:
        raise ValueError(f"Expected 48 expert banks in release {release_base}, found {len(expert_banks)}")

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp.", dir=str(output_dir.parent)))
    bank_diagnostics: dict[str, dict[str, Any]] = {}
    stats: dict[str, Any] = {
        "zero_delta": zero_delta,
        "attn_folded": 0,
        "expert_folded": 0,
        "expert_quantized_mxfp8": 0,
        "passthrough_tensors": 0,
        "max_attn_delta_abs": 0.0,
        "max_expert_delta_abs": 0.0,
        "min_delta_retention_ratio": None,
        "max_mxfp8_saturation_frac": 0.0,
    }

    try:
        with StreamingShardWriter(str(tmp_dir), max_shard_size, enabled=True) as writer:
            for shard_name in sorted(other_keys_by_shard):
                with safe_open(str(release_base / shard_name), framework="pt", device="cpu") as sf:
                    for key in sorted(other_keys_by_shard[shard_name]):
                        tensor = sf.get_tensor(key)
                        if key in attn_pairs:
                            pair = attn_pairs[key]
                            delta = attn_scaling * (pair["B"].float() @ pair["A"].float())
                            if tuple(delta.shape) != tuple(tensor.shape):
                                raise ValueError(f"Shape mismatch on {key}: {tensor.shape} vs {delta.shape}")
                            merged = (tensor.float() + delta).to(tensor.dtype)
                            if not torch.isfinite(merged).all():
                                raise ValueError(f"Non-finite values after folding {key}")
                            stats["attn_folded"] += 1
                            stats["max_attn_delta_abs"] = max(
                                stats["max_attn_delta_abs"], float(delta.abs().max().item())
                            )
                            writer.add(key, merged)
                        else:
                            stats["passthrough_tensors"] += 1
                            writer.add(key, tensor)

            open_handles: dict[str, Any] = {}
            try:
                def _get_sf(shard_name: str):
                    if shard_name not in open_handles:
                        open_handles[shard_name] = safe_open(
                            str(release_base / shard_name), framework="pt", device="cpu"
                        )
                    return open_handles[shard_name]

                for bank_key in sorted(expert_banks):
                    parts = expert_banks[bank_key]
                    if "weight" not in parts or "_scale" not in parts:
                        raise ValueError(f"Incomplete release bank {bank_key}: {sorted(parts)}")
                    w_slice = _get_sf(parts["weight"]).get_slice(bank_key)
                    s_slice = _get_sf(parts["_scale"]).get_slice(f"{bank_key}_scale")
                    is_nvfp4 = "_amax" in parts
                    amax_full = _get_sf(parts["_amax"]).get_tensor(f"{bank_key}_amax") if is_nvfp4 else None
                    denom = (
                        _get_sf(parts["_outer_scale_denominator"]).get_tensor(f"{bank_key}_outer_scale_denominator")
                        if is_nvfp4
                        else None
                    )
                    num_e, n_rows, k_stored = w_slice.get_shape()
                    k_full = k_stored * 2 if is_nvfp4 else k_stored
                    if num_e != 128:
                        raise ValueError(f"Expected 128 experts in {bank_key}, got {num_e}")

                    out_data = torch.empty((num_e, n_rows, k_full), dtype=torch.float8_e4m3fn)
                    out_scales = torch.empty((num_e, n_rows, k_full // 32), dtype=torch.uint8)

                    ep0_d_norm_sq = 0.0
                    ep1_d_norm_sq = 0.0
                    ep0_q_d_norm_sq = 0.0
                    ep1_q_d_norm_sq = 0.0
                    q_err_sq_sum = 0.0
                    base_sq_sum = 0.0
                    sat_count = 0
                    total_vals = num_e * n_rows * k_full
                    bank_max_delta = 0.0
                    orig_mxfp8_exact = True

                    for start in range(0, num_e, expert_chunk_size):
                        end = min(num_e, start + expert_chunk_size)
                        w_c = w_slice[start:end]
                        s_c = s_slice[start:end]
                        a_c = amax_full[start:end] if amax_full is not None else None
                        base_fp32 = dequantize_release_expert_chunk(w_c, s_c, a_c, denom)
                        base_sq_sum += float((base_fp32 * base_fp32).sum().item())

                        if bank_key in expert_pairs:
                            pair = expert_pairs[bank_key]
                            delta_c = compute_expert_hub_delta_chunk(
                                pair["attr"], pair["A"][start:end], pair["B"][start:end], exp_scaling
                            )
                            if tuple(delta_c.shape) != tuple(base_fp32.shape):
                                raise ValueError(
                                    f"Expert shape mismatch on {bank_key}: {base_fp32.shape} vs {delta_c.shape}"
                                )
                            merged_fp32 = base_fp32 + delta_c
                            bank_max_delta = max(bank_max_delta, float(delta_c.abs().max().item()))
                        else:
                            delta_c = None
                            merged_fp32 = base_fp32

                        if not torch.isfinite(merged_fp32).all():
                            raise ValueError(f"Non-finite values in expert bank {bank_key}[{start}:{end}]")

                        q = quantize_mxfp8(merged_fp32, axis=-1)
                        if zero_delta and not is_nvfp4:
                            if not (torch.equal(q.data, w_c) and torch.equal(q.scales, s_c)):
                                orig_mxfp8_exact = False

                        out_data[start:end] = q.data
                        out_scales[start:end] = q.scales
                        sat_count += int((q.data.float().abs() >= 448.0).sum().item())

                        dq_c = (
                            q.data.float().view(*q.scales.shape, 32)
                            * torch.exp2(q.scales.float() - 127.0)[..., None]
                        ).reshape_as(merged_fp32)
                        q_err_sq_sum += float(((dq_c - merged_fp32) ** 2).sum().item())

                        if delta_c is not None:
                            q_delta = dq_c - base_fp32
                            for local_idx in range(end - start):
                                global_e = start + local_idx
                                dn = float((delta_c[local_idx] ** 2).sum().item())
                                qdn = float((q_delta[local_idx] ** 2).sum().item())
                                if global_e < 64:
                                    ep0_d_norm_sq += dn
                                    ep0_q_d_norm_sq += qdn
                                else:
                                    ep1_d_norm_sq += dn
                                    ep1_q_d_norm_sq += qdn

                    if zero_delta and not is_nvfp4 and not orig_mxfp8_exact:
                        raise ValueError(f"Zero-delta bit-exact MXFP8 invariant violated on {bank_key}!")

                    if bank_key in expert_pairs:
                        stats["expert_folded"] += 1
                        stats["max_expert_delta_abs"] = max(stats["max_expert_delta_abs"], bank_max_delta)
                    stats["expert_quantized_mxfp8"] += 1
                    sat_frac = sat_count / float(total_vals)
                    stats["max_mxfp8_saturation_frac"] = max(stats["max_mxfp8_saturation_frac"], sat_frac)

                    d_norm = math.sqrt(ep0_d_norm_sq + ep1_d_norm_sq)
                    qd_norm = math.sqrt(ep0_q_d_norm_sq + ep1_q_d_norm_sq)
                    retention = (qd_norm / d_norm) if d_norm > 0 else None
                    if retention is not None:
                        cur_min = stats["min_delta_retention_ratio"]
                        stats["min_delta_retention_ratio"] = retention if cur_min is None else min(cur_min, retention)

                    bank_diagnostics[bank_key] = {
                        "source_format": "nvfp4" if is_nvfp4 else "mxfp8",
                        "rel_quant_l2": math.sqrt(q_err_sq_sum / max(base_sq_sum, 1e-12)),
                        "saturation_frac": sat_frac,
                        "ep0_delta_l2": math.sqrt(ep0_d_norm_sq),
                        "ep1_delta_l2": math.sqrt(ep1_d_norm_sq),
                        "delta_retention_ratio": retention,
                        "max_delta_abs": bank_max_delta,
                    }

                    writer.add(bank_key, out_data)
                    writer.add(f"{bank_key}_scale", out_scales)
            finally:
                for h in open_handles.values():
                    h.__exit__(None, None, None)

            writer.close_as_hf_checkpoint()

        if not zero_delta:
            if stats["attn_folded"] != 120 or stats["expert_folded"] != 48:
                raise ValueError(
                    f"Expected 120 attn + 48 expert folded, got {stats['attn_folded']} + {stats['expert_folded']}"
                )
        if stats["expert_quantized_mxfp8"] != 48:
            raise ValueError(f"Expected 48 MXFP8 banks, got {stats['expert_quantized_mxfp8']}")

        for item in release_base.iterdir():
            if item.name.endswith(".safetensors") or item.name in {
                "model.safetensors.index.json",
                "hf_quant_config.json",
            }:
                continue
            dst = tmp_dir / item.name
            if item.is_file():
                shutil.copy2(item, dst)
            elif item.is_dir() and not item.name.startswith("."):
                shutil.copytree(item, dst)

        rel_qcfg = json.loads((release_base / "hf_quant_config.json").read_text(encoding="utf-8"))
        new_qcfg = build_all_mxfp8_quant_config(rel_qcfg, num_layers=24)
        (tmp_dir / "hf_quant_config.json").write_text(json.dumps(new_qcfg, indent=2) + "\n", encoding="utf-8")

        out_idx = json.loads((tmp_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
        out_wmap: dict[str, str] = out_idx["weight_map"]
        stale_fp4 = [k for k in out_wmap if k.endswith(("_amax", "_outer_scale_denominator"))]
        if stale_fp4:
            raise ValueError(f"Stale NVFP4 tensors leaked into all-MXFP8 output: {stale_fp4[:4]}")
        out_shards = sorted(set(out_wmap.values()))
        out_shard_hashes = {s: _sha256_file(tmp_dir / s) for s in out_shards}

        if adapter_dir is not None:
            shutil.copy2(adapter_dir / "adapter_config.json", tmp_dir / "original_adapter_config.json")

        prov = {
            "exporter_script": str(Path(__file__).resolve()),
            "exporter_script_sha256": _sha256_file(Path(__file__).resolve()),
            "release_base": str(release_base.resolve()),
            "release_index_sha256": _sha256_file(rel_idx_path),
            "release_hf_quant_config_sha256": _sha256_file(release_base / "hf_quant_config.json"),
            "output_hf_quant_config_sha256": _sha256_file(tmp_dir / "hf_quant_config.json"),
            "output_index_sha256": _sha256_file(tmp_dir / "model.safetensors.index.json"),
            "output_shard_sha256": out_shard_hashes,
            "speculation_disabled_mtp_omitted": True,
            "adapter_dir": str(adapter_dir.resolve()) if adapter_dir else None,
            "adapter_metadata": {
                k: v for k, v in (parsed or {}).items() if k not in ("attn_pairs", "expert_pairs")
            },
            "stats": stats,
            "bank_diagnostics": bank_diagnostics,
        }
        (tmp_dir / "export_mxfp8_provenance.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")

        # Ensure world-readable permissions across container/host UIDs before atomic publish
        os.chmod(tmp_dir, 0o755)
        for root_d, dirs, files in os.walk(tmp_dir):
            os.chmod(root_d, 0o755)
            for fn in files:
                os.chmod(os.path.join(root_d, fn), 0o644)

        os.rename(tmp_dir, output_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    print(f"SUCCESS atomically published all-MXFP8 Inkling-2-Mini checkpoint to {output_dir}")
    print(json.dumps(stats, indent=2))
    return prov


def run_self_test(release_base: Path) -> None:
    """Adversarial CPU self-test covering every Audit #56 invariant."""
    torch.manual_seed(1234)
    E, H, M, r = 4, 2304, 1152, 16
    scaling = 2.0

    # 1. FP32-input production parity for gate_up_proj -> w13_weight + MXFP8
    w13_hub = torch.randn(E, 2 * M, H, dtype=torch.bfloat16) * 0.02
    g_base, u_base = split_interleaved_gate_up(w13_hub.transpose(1, 2))
    w_runtime = torch.cat([g_base, u_base], dim=-1)
    lora_a = torch.randn(E, H, r, dtype=torch.bfloat16) * 0.01
    lora_b = torch.randn(E, r, 2 * M, dtype=torch.bfloat16) * 0.01
    x = torch.randn(E, 7, H, dtype=torch.float32)

    y_live = torch.bmm(x, w_runtime.float()) + scaling * torch.bmm(torch.bmm(x, lora_a.float()), lora_b.float())
    delta_hub = compute_expert_hub_delta_chunk("gate_up_proj", lora_a, lora_b, scaling)
    w13_merged = w13_hub.float() + delta_hub
    g_m, u_m = split_interleaved_gate_up(w13_merged.transpose(1, 2))
    fp32_diff = (y_live - torch.bmm(x, torch.cat([g_m, u_m], dim=-1))).abs().max().item()
    if fp32_diff >= 1e-4:
        raise RuntimeError(f"w13 fp32 parity failed: {fp32_diff}")
    q = quantize_mxfp8(w13_merged, axis=-1)
    dq = (q.data.float().view(*q.scales.shape, 32) * torch.exp2(q.scales.float() - 127.0)[..., None]).reshape_as(
        w13_merged
    )
    g_q, u_q = split_interleaved_gate_up(dq.transpose(1, 2))
    mxfp8_rel = (y_live - torch.bmm(x, torch.cat([g_q, u_q], dim=-1))).norm().item() / (y_live.norm().item() + 1e-12)
    if mxfp8_rel >= 0.03:
        raise RuntimeError(f"w13 MXFP8 relative error too high: {mxfp8_rel}")
    print(f"[PASS 1/5] gate_up_proj -> w13_weight (fp32->MXFP8): fp32_max={fp32_diff:.2e}, mxfp8_rel_L2={mxfp8_rel:.5f}")

    # 2. down_proj -> w2_weight parity
    w2_hub = torch.randn(E, H, M, dtype=torch.bfloat16) * 0.02
    a2 = torch.randn(E, M, r, dtype=torch.bfloat16) * 0.01
    b2 = torch.randn(E, r, H, dtype=torch.bfloat16) * 0.01
    h = torch.randn(E, 7, M, dtype=torch.float32)
    y2_live = torch.bmm(h, w2_hub.transpose(1, 2).float()) + scaling * torch.bmm(torch.bmm(h, a2.float()), b2.float())
    w2_merged = w2_hub.float() + compute_expert_hub_delta_chunk("down_proj", a2, b2, scaling)
    fp32_diff2 = (y2_live - torch.bmm(h, w2_merged.transpose(1, 2))).abs().max().item()
    if fp32_diff2 >= 1e-4:
        raise RuntimeError(f"w2 fp32 parity failed: {fp32_diff2}")
    print(f"[PASS 2/5] down_proj -> w2_weight: fp32_max={fp32_diff2:.2e}")

    # 3. Verify ALL 8 original MXFP8 banks (Layers 20-23, w13 & w2) across BOTH EP halves [0..3] & [64..67]
    rel_idx = json.loads((release_base / "model.safetensors.index.json").read_text())["weight_map"]
    for layer in range(20, 24):
        for wname in ("w13_weight", "w2_weight"):
            k = f"model.llm.layers.{layer}.mlp.experts.{wname}"
            ks = f"{k}_scale"
            with safe_open(str(release_base / rel_idx[k]), framework="pt") as sf:
                ws = sf.get_slice(k)
                ss = sf.get_slice(ks) if rel_idx[ks] == rel_idx[k] else None
                for sl in (slice(0, 4), slice(64, 68)):
                    wc = ws[sl]
                    if ss is not None:
                        sc = ss[sl]
                    else:
                        with safe_open(str(release_base / rel_idx[ks]), framework="pt") as sf2:
                            sc = sf2.get_slice(ks)[sl]
                    dq_fp32 = dequantize_release_expert_chunk(wc, sc, None, None)
                    qr = quantize_mxfp8(dq_fp32, axis=-1)
                    if not (torch.equal(qr.data, wc) and torch.equal(qr.scales, sc)):
                        raise RuntimeError(f"MXFP8 bit-exact failed on {k}[{sl}]")
    print("[PASS 3/5] All 8 released MXFP8 banks (L20-23 w13/w2, both EP halves) bit-exact == 1.000000")

    # 4. Adversarial parser fixtures
    from safetensors.torch import save_file
    with tempfile.TemporaryDirectory() as td:
        p = Path(td)
        (p / "adapter_config.json").write_text(json.dumps({
            "peft_type": MIXED_EXPERT_LORA_PEFT_TYPE,
            "r": 16, "lora_alpha": 32, "use_rslora": False,
            EXPERT_LORA_CONFIG_KEY: {"r": 16, "lora_alpha": 16, "use_rslora": False},
        }))
        save_file({
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight": torch.zeros(16, 2304),
            "base_model.model.model.language_model.layers.0.self_attn.q_proj.linear.lora_B.weight": torch.zeros(3072, 16),
        }, str(p / "adapter_model.safetensors"))
        try:
            parse_mixed_adapter(p)
            raise RuntimeError("Incomplete adapter should have failed!")
        except ValueError as e:
            if "Incomplete mixed adapter" not in str(e):
                raise

        (p / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32}))
        try:
            parse_mixed_adapter(p)
            raise RuntimeError("Wrong peft_type should have failed!")
        except ValueError as e:
            if MIXED_EXPERT_LORA_PEFT_TYPE not in str(e):
                raise

        (p / "adapter_config.json").write_text(json.dumps({
            "peft_type": MIXED_EXPERT_LORA_PEFT_TYPE,
            "r": 16, "lora_alpha": 32, "use_rslora": False,
            EXPERT_LORA_CONFIG_KEY: {"r": 16, "lora_alpha": 16, "use_rslora": False},
        }))
        full_l0 = {}
        for proj, hub_proj in ATTN_PROJ_TO_HUB.items():
            out_f, in_f = EXPECTED_ATTN_SHAPES[hub_proj]
            full_l0[f"base_model.model.model.language_model.layers.0.self_attn.{proj}.linear.lora_A.weight"] = torch.zeros(16, in_f)
            full_l0[f"base_model.model.model.language_model.layers.0.self_attn.{proj}.linear.lora_B.weight"] = torch.zeros(out_f, 16)
        for attr, (ec, kd, nd) in EXPECTED_EXPERT_SHAPES.items():
            full_l0[f"model.language_model.layers.0.mlp.experts.{attr}.lora_A"] = torch.zeros(ec, kd, 16)
            full_l0[f"model.language_model.layers.0.mlp.experts.{attr}.lora_B"] = torch.zeros(ec, 16, nd)
        save_file(full_l0, str(p / "adapter_model.safetensors"))
        res = parse_mixed_adapter(p, expected_num_layers=1)
        if abs(res["attn_scaling"] - 2.0) > 1e-9 or abs(res["exp_scaling"] - 1.0) > 1e-9:
            raise RuntimeError(f"Independent scaling failed: attn={res['attn_scaling']}, exp={res['exp_scaling']}")

        dup = dict(full_l0)
        dup["model.language_model.layers.0.self_attn.q_proj.linear.lora_A.weight"] = torch.zeros(16, 2304)
        save_file(dup, str(p / "adapter_model.safetensors"))
        try:
            parse_mixed_adapter(p, expected_num_layers=1)
            raise RuntimeError("Duplicate key should have failed!")
        except ValueError as e:
            if "Duplicate normalized" not in str(e):
                raise
    print("[PASS 4/5] Adversarial parser checks (incomplete, wrong peft_type, independent ep_expert_lora scale 2.0 vs 1.0, duplicate keys)")

    # 5. hf_quant_config all-24-layer MXFP8 check
    rel_qcfg = json.loads((release_base / "hf_quant_config.json").read_text(encoding="utf-8"))
    new_qcfg = build_all_mxfp8_quant_config(rel_qcfg, num_layers=24)
    mxfp8_set = set()
    for g in new_qcfg["model"]["parameter_groups"]:
        if g["compute_dtype"] == "nvfp4":
            raise RuntimeError("NVFP4 group still present")
        if g["compute_dtype"] == "mxfp8":
            mxfp8_set.update(g["tensors"])
    if len(mxfp8_set) != 48:
        raise RuntimeError(f"Expected 48 MXFP8 tensors, got {len(mxfp8_set)}")
    print("[PASS 5/5] hf_quant_config all-24-layer MXFP8 validated (48/48 expert tensors, 0 nvfp4)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--release-base", type=Path, default=Path("/home/keith/halo-scratch/models/Inkling-2-Mini"))
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--zero-delta", action="store_true")
    ap.add_argument("--expert-chunk-size", type=int, default=16)
    ap.add_argument("--max-shard-size", default=DEFAULT_MAX_SHARD_SIZE)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test(args.release_base)
        return
    if args.output_dir is None:
        ap.error("--output-dir is required unless --self-test is set")
    export_mxfp8_checkpoint(
        adapter_dir=args.adapter_dir,
        release_base=args.release_base,
        output_dir=args.output_dir,
        zero_delta=args.zero_delta,
        expert_chunk_size=args.expert_chunk_size,
        max_shard_size=args.max_shard_size,
    )


if __name__ == "__main__":
    main()
