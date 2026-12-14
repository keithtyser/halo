#!/usr/bin/env python3
"""Astra Audit #14-hardened Stage-2 LoopNull-SFT Trainer for Inkling-2-Mini (26.4B MoE, 3.4B active).

Fixes EVERY Audit #14 P0/P1 finding:
  1. Canonical Halo loader: calls `load_distributed_model(..., attn_implementation=None)` so Halo
     resolves NVFP4 dequantization, `EPInkling2LoopMoELayer`, `inkling2_relative_flex`, and fused MoE
     settings identically to Arm 1.
  2. True DDP gradient synchronization: wraps the ENTIRE loss-producing module (`LoopNullSFTWrapper`)
     inside `DDP(...)` and invokes `ddp_model(input_ids, attention_mask, labels)` on EVERY microbatch,
     enclosing BOTH forward and backward in `ddp_model.no_sync()` until the final accumulation microbatch,
     with exact `world_size / global_shifted_assistant_tokens` scaling.
  3. Constant O(chunk_size * V) backward logit memory: wraps each 512-token `lm_head + logit_softcap + CE`
     chunk in `torch.utils.checkpoint.checkpoint(..., use_reentrant=False)` so vocabulary-sized logit
     activations are NEVER retained across chunks.
  4. Zero-trust verified gold input gate: requires `gold_export_manifest.json` from
     `collect_synthetic_gold_distillable.py`, verifies `gold_jsonl_sha256`, per-row `row_sha256`,
     `manifest_binding_sha256`, `tokenizer_template_sha256`, deduplicated fingerprints, and positive
     training step count on every rank.
  5. Complete 180-tensor + 60-raw-U + NaN-safe + fresh-reload export audit with atomic directory publish.
  6. Astra Audit #14 first-candidate defaults: r=16, alpha=32, dropout=0.0, lr=1e-4, epochs=2,
     frozen Prelude L0-5, Stiefel LoopNull Core L6-17 (k=512, s=1.0), unconstrained Coda L18-23.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as torch_checkpoint

REPO_ROOT = Path("/workspace")
if REPO_ROOT.is_dir() and str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
elif Path("/home/keith/halo-private").is_dir() and "/home/keith/halo-private" not in sys.path:
    sys.path.insert(0, "/home/keith/halo-private")

DEFAULT_MODEL_PATH = "/home/keith/halo-scratch/models/Inkling-2-Mini"
DEFAULT_LORA_TARGET_REGEX = (
    r".*language_model\.layers\.(?:[6-9]|1[0-9]|2[0-3])\.self_attn\."
    r"(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"
)
DEFAULT_LOOPNULL_BASIS = "/home/keith/halo-scratch/loopnull/loopnull_stiefel_rich_s3_k512_v2.pt"
DEFAULT_LOOPNULL_SHA256 = "594278fd7338ab24391ff8c189ea832c386159964983f316230b3d9b22df9839"
IGNORE_INDEX = -100


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return _sha256_bytes(text.encode("utf-8"))


def tokenizer_template_sha256(model_dir: Path) -> str:
    parts: list[str] = []
    for name in ("chat_template.jinja", "tokenizer_config.json", "tokenizer.json"):
        p = model_dir / name
        if p.is_file():
            parts.append(f"{name}:{_sha256_bytes(p.read_bytes())}")
    if not parts:
        raise FileNotFoundError(f"Pinned tokenizer files missing in {model_dir}")
    return _sha256_text("|".join(parts))


@dataclass
class TokenizedSFTExample:
    seed: int
    tier: int
    task_id: str
    teacher_model: str
    data_fingerprint_sha256: str
    input_ids: list[int]
    labels: list[int]
    n_total_tokens: int
    n_assistant_tokens: int
    n_masked_error_turns: int = 0
    n_masked_error_tokens: int = 0


def _assistant_turn_caused_tool_error(messages: list[dict[str, Any]], asst_msg_idx: int) -> bool:
    """Return True iff any immediate tool response to assistant turn `asst_msg_idx` failed execution.

    Audit #45 + Audit #58 masking rule:
      1. Honor typed tool outcomes (`tool_error`, `exit_code`) first when supplied by the producer:
         - `tool_error is True` ALWAYS masks (including native Autofit trial failures where `python train.py`
           exits `0` while logging `status='error'` / `status='failed'` in `experiments.jsonl`).
         - Non-zero `exit_code` ALWAYS masks.
         - Typed `exit_code == 0` (without `tool_error=True`) or `tool_error is False` leaves the turn unmasked.
      2. For historical untyped tool messages from Halo `ml_scientist/env.py`, match the leading executor
         status header (`Error:` — emitted for every non-zero exit code, native signal such as SIGSEGV /
         SIGKILL / SIGABRT, timeout, or tool argument error — and `Submission error:`), avoiding false
         positives on `exit_code == 0` scripts that caught and printed tracebacks.
    """
    for j in range(asst_msg_idx + 1, len(messages)):
        m = messages[j]
        if not isinstance(m, dict) or m.get("role") != "tool":
            break
        has_tool_err = type(m.get("tool_error")) is bool
        has_exit = type(m.get("exit_code")) is int
        if has_tool_err and m["tool_error"] is True:
            return True
        if has_exit:
            if int(m["exit_code"]) != 0:
                return True
            continue
        if has_tool_err:
            continue
        txt = str(m.get("content") or "")
        first_line = next((ln.strip() for ln in txt.splitlines() if ln.strip()), "")
        if first_line.startswith("Error:") or first_line.startswith("Submission error:"):
            return True
    return False


def _contiguous_one_runs(masks: list[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    i = 0
    n = len(masks)
    while i < n:
        if masks[i] == 1:
            j = i
            while j < n and masks[j] == 1:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def tokenize_and_verify_gold_row(
    tokenizer: Any,
    row: dict[str, Any],
    *,
    expected_manifest_binding: str,
    max_seq_len: int,
    min_assistant_tokens: int = 32,
    mask_error_assistant_turns: bool = False,
) -> tuple[TokenizedSFTExample | None, str | None]:
    """Strictly verify exported gold row hash/provenance and render assistant-only labels."""
    if row.get("schema_version") != "halo_distillable_gold_sft_v2":
        return None, f"invalid_schema_version:{row.get('schema_version')}"
    if row.get("manifest_binding_sha256") != expected_manifest_binding:
        return None, "manifest_binding_mismatch"
    claimed_row_sha = row.get("row_sha256")
    computed_row_sha = _sha256_text(
        json.dumps({k: v for k, v in row.items() if k != "row_sha256"}, sort_keys=True, separators=(",", ":"))
    )
    if not claimed_row_sha or claimed_row_sha != computed_row_sha:
        return None, "row_sha256_mismatch"

    prov = row.get("provenance") or {}
    if prov.get("enforce_distillable_text") is not True:
        return None, "missing_enforce_distillable_text"
    turns = prov.get("turns")
    if not isinstance(turns, list) or not turns:
        return None, "missing_turn_receipts"
    for tr in turns:
        if not tr.get("request_id") or not tr.get("provider"):
            return None, "incomplete_turn_receipt"

    messages = row.get("messages")
    tools = row.get("tools")
    if not isinstance(messages, list) or not messages or not isinstance(tools, list) or not tools:
        return None, "empty_messages_or_tools"

    rendered = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        return_assistant_tokens_mask=True,
        return_dict=True,
    )
    input_ids = [int(x) for x in rendered["input_ids"]]
    masks = [int(x) for x in rendered["assistant_masks"]]
    if len(input_ids) != len(masks):
        return None, f"length_mismatch:{len(input_ids)}!={len(masks)}"
    if len(input_ids) > max_seq_len:
        return None, f"exceeds_max_seq_len:{len(input_ids)}>{max_seq_len}"

    labels = [tid if m == 1 else IGNORE_INDEX for tid, m in zip(input_ids, masks)]
    masked_err_turns = 0
    masked_err_tokens = 0
    if mask_error_assistant_turns:
        asst_indices = [idx for idx, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"]
        runs = _contiguous_one_runs(masks)
        if len(runs) != len(asst_indices):
            return None, f"assistant_mask_run_alignment_mismatch:{len(runs)}!={len(asst_indices)}"
        for asst_idx, (s_pos, e_pos) in zip(asst_indices, runs):
            if _assistant_turn_caused_tool_error(messages, asst_idx):
                masked_err_turns += 1
                for pos in range(s_pos, e_pos):
                    if labels[pos] != IGNORE_INDEX:
                        labels[pos] = IGNORE_INDEX
                        masked_err_tokens += 1
    n_asst = sum(1 for y in labels[1:] if y != IGNORE_INDEX)
    n_non_asst = sum(1 for y in labels if y == IGNORE_INDEX)
    if n_asst < min_assistant_tokens:
        return None, f"too_few_assistant_targets:{n_asst}"
    if n_non_asst == 0:
        return None, "zero_masked_prompt_tokens"

    return (
        TokenizedSFTExample(
            seed=int(row["seed"]),
            tier=int(row["tier"]),
            task_id=str(row["task_id"]),
            teacher_model=str(row["teacher_model"]),
            data_fingerprint_sha256=str(row["data_fingerprint_sha256"]),
            input_ids=input_ids,
            labels=labels,
            n_total_tokens=len(input_ids),
            n_assistant_tokens=n_asst,
            n_masked_error_turns=masked_err_turns,
            n_masked_error_tokens=masked_err_tokens,
        ),
        None,
    )


def load_verified_gold_dataset(
    export_manifest_path: Path,
    tokenizer: Any,
    *,
    expected_tokenizer_sha256: str | None,
    max_seq_len: int,
    val_fraction: float,
    seed: int,
    world_size: int = 1,
    min_assistant_tokens: int = 32,
    mask_error_assistant_turns: bool = False,
    mask_error_val_turns: bool = False,
) -> tuple[list[TokenizedSFTExample], list[TokenizedSFTExample], dict[str, Any]]:
    """Load ONLY a verified `gold_export_manifest.json` + matching `gold_sft_verified.jsonl` (never raw attempts!)."""
    if not export_manifest_path.is_file():
        raise FileNotFoundError(f"Verified gold export manifest missing: {export_manifest_path}")
    eman = json.loads(export_manifest_path.read_text(encoding="utf-8"))
    if eman.get("schema_version") != "halo_gold_export_manifest_v2":
        raise RuntimeError(f"Unsupported export manifest schema: {eman.get('schema_version')!r}")

    if expected_tokenizer_sha256 is not None and eman.get("tokenizer_template_sha256") != expected_tokenizer_sha256:
        raise RuntimeError(
            f"Tokenizer/template SHA-256 mismatch: export={eman.get('tokenizer_template_sha256')} "
            f"vs live={expected_tokenizer_sha256}"
        )

    gold_jsonl = export_manifest_path.parent / str(eman["gold_jsonl_file"])
    if not gold_jsonl.is_file():
        raise FileNotFoundError(f"Gold JSONL named by manifest not found: {gold_jsonl}")
    actual_sha = _sha256_bytes(gold_jsonl.read_bytes())
    if actual_sha != eman.get("gold_jsonl_sha256"):
        raise RuntimeError(f"Gold JSONL SHA-256 mismatch: actual={actual_sha} != manifest={eman.get('gold_jsonl_sha256')}")

    admitted_hashes: dict[str, str] = dict(eman.get("admitted_row_hashes") or {})
    binding_sha = str(eman["manifest_binding_sha256"])

    examples: list[TokenizedSFTExample] = []
    seen_seeds: set[int] = set()
    seen_fps: set[str] = set()
    seen_task_ids: set[str] = set()
    rejected: dict[str, int] = {}

    rows_by_seed: dict[int, dict[str, Any]] = {}
    for ln in gold_jsonl.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        row = json.loads(ln)
        s_key = str(row.get("seed"))
        if admitted_hashes.get(s_key) != row.get("row_sha256"):
            raise RuntimeError(f"Row {s_key} hash not in export manifest admitted_row_hashes")
        # Always tokenize unmasked first so split membership and held-out validation target sets remain 100%
        # identical between masked and unmasked ablations (Audit #44 scientific comparison requirement)!
        ex, err = tokenize_and_verify_gold_row(
            tokenizer,
            row,
            expected_manifest_binding=binding_sha,
            max_seq_len=max_seq_len,
            min_assistant_tokens=min_assistant_tokens,
            mask_error_assistant_turns=False,
        )
        if err is not None or ex is None:
            key = str(err).split(":")[0]
            rejected[key] = rejected.get(key, 0) + 1
            continue
        if ex.seed in seen_seeds or ex.data_fingerprint_sha256 in seen_fps or ex.task_id in seen_task_ids:
            rejected["duplicate_seed_or_fingerprint"] = rejected.get("duplicate_seed_or_fingerprint", 0) + 1
            continue
        seen_seeds.add(ex.seed)
        seen_fps.add(ex.data_fingerprint_sha256)
        seen_task_ids.add(ex.task_id)
        rows_by_seed[ex.seed] = row
        examples.append(ex)

    if len(examples) != len(admitted_hashes):
        raise RuntimeError(
            f"Verified row count ({len(examples)}) != export manifest admitted count ({len(admitted_hashes)}); rejected={rejected}"
        )

    # Deterministic split by realized task_id (already unique) stratified by (teacher_model, tier) cell
    rng = random.Random(seed)
    by_cell: dict[str, list[TokenizedSFTExample]] = {}
    for ex in examples:
        by_cell.setdefault(f"{ex.teacher_model}|tier{ex.tier}", []).append(ex)

    train_ex: list[TokenizedSFTExample] = []
    val_ex: list[TokenizedSFTExample] = []
    for cell in sorted(by_cell.keys()):
        bucket = list(by_cell[cell])
        bucket.sort(key=lambda x: x.task_id)
        rng.shuffle(bucket)
        if val_fraction > 0.0 and len(bucket) >= 2:
            n_v = max(1, int(round(len(bucket) * val_fraction)))
            if n_v >= len(bucket):
                n_v = 1
            val_ex.extend(bucket[:n_v])
            train_ex.extend(bucket[n_v:])
        else:
            train_ex.extend(bucket)

    # Apply error-turn masking ONLY to train_ex by default (keeping val_ex on an identical common target set!)
    if mask_error_assistant_turns:
        masked_train: list[TokenizedSFTExample] = []
        for ex in train_ex:
            mex, merr = tokenize_and_verify_gold_row(
                tokenizer,
                rows_by_seed[ex.seed],
                expected_manifest_binding=binding_sha,
                max_seq_len=max_seq_len,
                min_assistant_tokens=min_assistant_tokens,
                mask_error_assistant_turns=True,
            )
            if merr is not None or mex is None:
                raise RuntimeError(f"Error-turn masking failed on train seed={ex.seed}: {merr}")
            masked_train.append(mex)
        train_ex = masked_train
        if mask_error_val_turns:
            masked_val: list[TokenizedSFTExample] = []
            for ex in val_ex:
                mex, merr = tokenize_and_verify_gold_row(
                    tokenizer,
                    rows_by_seed[ex.seed],
                    expected_manifest_binding=binding_sha,
                    max_seq_len=max_seq_len,
                    min_assistant_tokens=min_assistant_tokens,
                    mask_error_assistant_turns=True,
                )
                if merr is not None or mex is None:
                    raise RuntimeError(f"Error-turn masking failed on val seed={ex.seed}: {merr}")
                masked_val.append(mex)
            val_ex = masked_val

    if len(train_ex) < world_size:
        raise RuntimeError(
            f"REFUSED: train_rows={len(train_ex)} < world_size={world_size} would produce zero optimizer steps!"
        )
    train_asst_toks = sum(e.n_assistant_tokens for e in train_ex)
    val_asst_toks = sum(e.n_assistant_tokens for e in val_ex)
    if train_asst_toks <= 0:
        raise RuntimeError("REFUSED: train_assistant_tokens == 0; verified gold dataset has zero supervised train tokens!")
    if val_fraction > 0.0 and (len(val_ex) == 0 or val_asst_toks <= 0):
        raise RuntimeError(
            f"REFUSED: held-out validation split has zero supervised assistant tokens "
            f"(val_rows={len(val_ex)}, val_assistant_tokens={val_asst_toks})!"
        )

    def _cell_hist(items: list[TokenizedSFTExample]) -> dict[str, int]:
        h: dict[str, int] = {}
        for x in items:
            k = f"{x.teacher_model}|tier{x.tier}"
            h[k] = h.get(k, 0) + 1
        return dict(sorted(h.items()))

    stats = {
        "export_manifest": str(export_manifest_path),
        "gold_jsonl_sha256": actual_sha,
        "manifest_binding_sha256": binding_sha,
        "valid_rows": len(examples),
        "train_rows": len(train_ex),
        "val_rows": len(val_ex),
        "train_cells": _cell_hist(train_ex),
        "val_cells": _cell_hist(val_ex),
        "train_total_tokens": sum(e.n_total_tokens for e in train_ex),
        "train_assistant_tokens": sum(e.n_assistant_tokens for e in train_ex),
        "val_assistant_tokens": sum(e.n_assistant_tokens for e in val_ex),
        "mask_error_assistant_turns": bool(mask_error_assistant_turns),
        "train_masked_error_turns": sum(e.n_masked_error_turns for e in train_ex),
        "train_masked_error_tokens": sum(e.n_masked_error_tokens for e in train_ex),
        "val_masked_error_turns": sum(e.n_masked_error_turns for e in val_ex),
        "max_seq_tokens_seen": max(e.n_total_tokens for e in examples),
    }
    return train_ex, val_ex, stats


def _unwrap_peft_to_causal_lm(peft_or_lm: nn.Module) -> nn.Module:
    if hasattr(peft_or_lm, "base_model") and hasattr(peft_or_lm.base_model, "model"):
        return peft_or_lm.base_model.model
    return peft_or_lm


class LoopNullSFTWrapper(nn.Module):
    """Wraps PeftModel + checkpointed chunked assistant CE inside ONE nn.Module so DDP syncs EVERY gradient!"""

    def __init__(self, peft_model: nn.Module, *, chunk_size: int = 512) -> None:
        super().__init__()
        self.peft_model = peft_model
        self.chunk_size = int(chunk_size)

    def _chunk_ce(self, h_chunk: torch.Tensor, y_chunk: torch.Tensor) -> torch.Tensor:
        lm = _unwrap_peft_to_causal_lm(self.peft_model)
        logits_c = lm.lm_head(h_chunk).float()
        softcap = getattr(lm, "logit_softcap", None)
        if softcap is not None:
            logits_c = softcap(logits_c)
        return F.cross_entropy(logits_c, y_chunk, reduction="sum")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact shifted CE over active assistant tokens with constant O(chunk_size * V) backward memory."""
        lm = _unwrap_peft_to_causal_lm(self.peft_model)
        outputs = lm.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state[:, :-1, :]  # [B, T-1, H]
        shift_labels = labels[:, 1:]  # [B, T-1]

        flat_hidden = hidden.reshape(-1, hidden.size(-1))
        flat_labels = shift_labels.reshape(-1)
        active_mask = flat_labels != IGNORE_INDEX
        n_active = int(active_mask.sum().item())

        if n_active == 0:
            # Touch hidden with 0.0 so DDP sees all parameters participate cleanly even on an all-masked row!
            zero_loss = (flat_hidden.sum() * 0.0).float()
            return (
                zero_loss,
                zero_loss.new_zeros((), dtype=torch.long),
                zero_loss.new_zeros((), dtype=torch.long),
            )

        active_hidden = flat_hidden[active_mask]
        active_labels = flat_labels[active_mask]

        loss_sum = active_hidden.new_zeros((), dtype=torch.float32)
        n_correct = 0
        for start in range(0, n_active, self.chunk_size):
            h_c = active_hidden[start : start + self.chunk_size]
            y_c = active_labels[start : start + self.chunk_size]
            if torch.is_grad_enabled() and h_c.requires_grad:
                # Recompute lm_head + logit_softcap + CE during backward -> constant O(chunk_size * V) memory!
                c_loss = torch_checkpoint(self._chunk_ce, h_c, y_c, use_reentrant=False)
            else:
                c_loss = self._chunk_ce(h_c, y_c)
            loss_sum = loss_sum + c_loss
            with torch.no_grad():
                logits_eval = lm.lm_head(h_c).float()
                softcap = getattr(lm, "logit_softcap", None)
                if softcap is not None:
                    logits_eval = softcap(logits_eval)
                n_correct += int((logits_eval.argmax(dim=-1) == y_c).sum().item())

        return (
            loss_sum,
            torch.tensor(n_active, dtype=torch.long, device=input_ids.device),
            torch.tensor(n_correct, dtype=torch.long, device=input_ids.device),
        )


DEFAULT_INKLING2_PEFT_PREFIX = "base_model.model.model.language_model."


def expected_inkling2_lora_shapes(
    lora_r: int,
    *,
    key_prefix: str = DEFAULT_INKLING2_PEFT_PREFIX,
    hidden_size: int = 2304,
    num_heads: int = 24,
    num_kv_heads: int = 8,
    head_dim: int = 128,
    d_rel: int = 16,
) -> dict[str, tuple[int, int]]:
    """Derive EXACT full PEFT safetensors key names and 2D (out, in) shapes for all 180 Inkling-2-Mini LoRA tensors."""
    q_out = num_heads * head_dim      # 3072
    kv_out = num_kv_heads * head_dim  # 1024
    rel_out = num_heads * d_rel       # 384
    proj_dims = {
        "q_proj": (hidden_size, q_out),
        "k_proj": (hidden_size, kv_out),
        "v_proj": (hidden_size, kv_out),
        "relative_position_bias": (hidden_size, rel_out),
        "o_proj": (q_out, hidden_size),
    }
    shapes: dict[str, tuple[int, int]] = {}
    for layer_idx in range(6, 24):
        for proj, (d_in, d_out) in proj_dims.items():
            full_stem = f"{key_prefix}layers.{layer_idx}.self_attn.{proj}.linear"
            shapes[f"{full_stem}.lora_A.weight"] = (lora_r, d_in)
            shapes[f"{full_stem}.lora_B.weight"] = (d_out, lora_r)
    return shapes


def expected_inkling2_live_trainable_names(
    *,
    adapter_name: str = "default",
    wrapper_prefix: str = "peft_model.",
    key_prefix: str = DEFAULT_INKLING2_PEFT_PREFIX,
) -> set[str]:
    """Derive the EXACT 180 live trainable parameter names on `LoopNullSFTWrapper(peft_model)` for Inkling-2-Mini."""
    names: set[str] = set()
    for k in expected_inkling2_lora_shapes(1, key_prefix=key_prefix):
        if k.endswith(".lora_A.weight"):
            live_k = k[: -len(".lora_A.weight")] + f".lora_A.{adapter_name}.weight"
        elif k.endswith(".lora_B.weight"):
            live_k = k[: -len(".lora_B.weight")] + f".lora_B.{adapter_name}.weight"
        else:
            raise AssertionError(f"Unexpected LoRA key in expected_inkling2_lora_shapes: {k}")
        names.add(f"{wrapper_prefix}{live_k}")
    return names


def verify_expected_trainable_parameters(
    wrapper: nn.Module,
    *,
    expected_trainable_names: set[str] | None = None,
    require_fp32_replicated: bool = True,
) -> list[str]:
    """Verify trainable parameters are strictly replicated FP32 non-DTensors and match `expected_trainable_names`."""
    actual_names: set[str] = set()
    for pname, p in wrapper.named_parameters():
        if not p.requires_grad:
            continue
        actual_names.add(pname)
        if require_fp32_replicated:
            if hasattr(p, "to_local"):
                raise RuntimeError(f"REFUSED: trainable parameter unexpectedly became DTensor under FSDP2: {pname}")
            if p.dtype != torch.float32:
                raise RuntimeError(f"REFUSED: trainable parameter {pname} is {p.dtype}, expected replicated float32")
    if expected_trainable_names is not None and actual_names != expected_trainable_names:
        missing = sorted(expected_trainable_names - actual_names)
        extra = sorted(actual_names - expected_trainable_names)
        raise RuntimeError(
            f"REFUSED: live trainable parameter set mismatch: actual={len(actual_names)} vs "
            f"expected={len(expected_trainable_names)} (missing={missing[:5]}, extra={extra[:5]})"
        )
    return sorted(actual_names)


def shard_frozen_moe_layers_fsdp2(
    wrapper: nn.Module,
    *,
    world_size: int,
    reshard_after_forward: bool = True,
    expected_sharded_modules: int | None = None,
    expected_trainable_names: set[str] | None = None,
) -> dict[str, Any]:
    """Shard frozen MoE `mlp` blocks across DP ranks via FSDP2 (`fully_shard`) while leaving all
    trainable FP32 LoopNull LoRA parameters unsharded for exact FP32 AdamW + DDP sync.

    Sets `wrapper._ddp_params_and_buffers_to_ignore` for every parameter and buffer owned by the
    sharded `mlp` blocks so `DDP(wrapper)` never inspects DTensor parameters.
    """
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return {"enabled": False, "sharded_modules": 0, "sharded_params": 0, "ignored_ddp_entries": 0}

    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import fully_shard

    mesh_dev = "cuda" if (torch.cuda.is_available() and dist.get_backend() == "nccl") else "cpu"
    dp_mesh = init_device_mesh(mesh_dev, (world_size,))

    sharded_modules = 0
    sharded_module_names: list[str] = []
    sharded_param_count = 0
    sharded_local_bytes = 0
    ddp_ignore: set[str] = set(getattr(wrapper, "_ddp_params_and_buffers_to_ignore", []) or [])
    decoder_layer_mlp_re = re.compile(r"(?:^|\.)layers\.\d+\.mlp$")
    non_decoder_segments = (".visual.", ".vision_tower.", ".vision_model.", ".mtp.")

    for mod_name, mod in wrapper.named_modules():
        if decoder_layer_mlp_re.search(mod_name) is None:
            continue
        padded_name = f".{mod_name}."
        if any(seg in padded_name for seg in non_decoder_segments):
            continue
        params = list(mod.parameters())
        if not params:
            continue
        # Only shard strictly frozen decoder-layer MLP/MoE blocks (never touch vision/MTP or trainable LoRA modules).
        if any(p.requires_grad for p in params):
            continue

        # Keep any minority-dtype param (e.g. fp32 router gate alongside bf16 experts) out of the uniform shard group.
        dtype_bytes: dict[torch.dtype, int] = {}
        for p in params:
            dtype_bytes[p.dtype] = dtype_bytes.get(p.dtype, 0) + p.numel() * p.element_size()
        majority_dtype = max(dtype_bytes.items(), key=lambda kv: kv[1])[0]
        ignored_non_majority = {p for p in params if p.dtype != majority_dtype}

        fully_shard(
            mod,
            mesh=dp_mesh,
            reshard_after_forward=reshard_after_forward,
            ignored_params=ignored_non_majority or None,
        )
        sharded_modules += 1
        sharded_module_names.append(mod_name)
        for p_rel, p in mod.named_parameters():
            full_name = f"{mod_name}.{p_rel}" if mod_name else p_rel
            ddp_ignore.add(full_name)
            if p not in ignored_non_majority:
                sharded_param_count += p.numel()
                loc = p.to_local() if hasattr(p, "to_local") else p
                sharded_local_bytes += loc.numel() * loc.element_size()
        for b_rel, _b in mod.named_buffers():
            full_name = f"{mod_name}.{b_rel}" if mod_name else b_rel
            ddp_ignore.add(full_name)

    if sharded_modules == 0:
        raise RuntimeError(
            "REFUSED: --fsdp2-shard-frozen-moe was enabled with world_size > 1, "
            "but 0 frozen `.mlp` modules were found to shard!"
        )
    if expected_sharded_modules is not None and expected_sharded_modules > 0 and sharded_modules != expected_sharded_modules:
        raise RuntimeError(
            f"REFUSED: --fsdp2-shard-frozen-moe sharded {sharded_modules} `.mlp` blocks, "
            f"expected exactly {expected_sharded_modules}!"
        )
    # Audit #41/#42 hardware guard: confirm every trainable parameter stayed replicated non-DTensor FP32
    # AND matches the exact expected trainable parameter name set (all 180 Inkling-2-Mini LoRA tensors)!
    verified_trainable = verify_expected_trainable_parameters(
        wrapper,
        expected_trainable_names=expected_trainable_names,
        require_fp32_replicated=True,
    )

    ddp_ignore_list = sorted(ddp_ignore)
    wrapper._ddp_params_and_buffers_to_ignore = ddp_ignore_list
    return {
        "enabled": True,
        "sharded_modules": sharded_modules,
        "sharded_module_names": sorted(sharded_module_names),
        "sharded_params": sharded_param_count,
        "sharded_local_gb": round(sharded_local_bytes / (1024**3), 3),
        "reshard_after_forward": bool(reshard_after_forward),
        "ignored_ddp_entries": len(ddp_ignore_list),
        "verified_trainable_tensors": len(verified_trainable),
    }


def save_and_verify_loopnull_checkpoint(
    peft_model: Any,
    output_dir: Path,
    *,
    loopnull_enabled: bool,
    basis_path: str | None = None,
    expected_sha256: str | None = None,
    expected_scale: float = 1.0,
    expected_lora_r: int = 16,
    max_orth_rel_err: float = 5e-3,
    max_reconstruct_tol: float = 2e-2,
    metadata: dict[str, Any] | None = None,
    precomputed_base_ident: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Export deployable PEFT adapter + loopnull_resume_state.pt into temp dir, run full 180-tensor
    + 60-raw-U + NaN-safe audit, and publish directory atomically."""
    from peft import get_peft_model_state_dict
    from safetensors.torch import load_file as safetensors_load_file
    from safetensors.torch import save_file as safetensors_save_file

    from halo.models.loopnull import (
        LOOPNULL_RESUME_SIDECAR,
        has_loopnull_subspace,
        load_loopnull_bases,
        materialize_loopnull_peft_state,
        remap_loopnull_restore_state,
        save_loopnull_resume_sidecar,
    )

    tmp_dir = output_dir.parent / f".{output_dir.name}.tmp.{os.getpid()}.{time.time_ns()}"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_state = get_peft_model_state_dict(peft_model)
        raw_u: dict[str, torch.Tensor] = {}

        if loopnull_enabled:
            if not has_loopnull_subspace(peft_model):
                raise RuntimeError("loopnull_enabled=True but model has no SubspaceLoraA modules!")
            mat_state, raw_u = materialize_loopnull_peft_state(peft_model, raw_state)
        else:
            mat_state = {k: v.detach().cpu().clone() for k, v in raw_state.items()}

        peft_model.peft_config["default"].save_pretrained(str(tmp_dir))
        cfg_path = tmp_dir / "adapter_config.json"
        if not cfg_path.is_file():
            raise RuntimeError(f"save_pretrained did not write adapter_config.json into {tmp_dir}")
        os.chmod(cfg_path, 0o644)
        st_path = tmp_dir / "adapter_model.safetensors"
        safetensors_save_file({k: v.contiguous().cpu() for k, v in mat_state.items()}, str(st_path))
        os.chmod(st_path, 0o644)

        sidecar_path = None
        if loopnull_enabled and raw_u:
            sidecar_path = save_loopnull_resume_sidecar(peft_model, str(tmp_dir), raw_u)
            if sidecar_path is not None and Path(sidecar_path).is_file():
                os.chmod(sidecar_path, 0o644)

        # Full disk reload verification against EXACT 180 full PEFT key names (no suffix matching!) and exact 2D shapes!
        reloaded = safetensors_load_file(str(st_path))
        arch_shapes = expected_inkling2_lora_shapes(expected_lora_r)
        expected_full_keys = set(arch_shapes.keys())
        if set(mat_state.keys()) != expected_full_keys:
            raise RuntimeError(
                f"Materialized adapter full-key set mismatch vs pinned 180-key Inkling-2-Mini schema: "
                f"missing={sorted(expected_full_keys - set(mat_state))[:5]}, "
                f"extra={sorted(set(mat_state) - expected_full_keys)[:5]}"
            )
        if set(reloaded.keys()) != expected_full_keys:
            raise RuntimeError(
                f"Reloaded disk adapter full-key set mismatch vs pinned 180-key Inkling-2-Mini schema: "
                f"missing={sorted(expected_full_keys - set(reloaded))[:5]}, "
                f"extra={sorted(set(reloaded) - expected_full_keys)[:5]}"
            )

        prelude_keys = [k for k in reloaded if any(f".layers.{l}." in k for l in range(6))]
        if prelude_keys:
            raise RuntimeError(f"INVARIANT VIOLATION: Prelude L0-5 adapter keys present: {prelude_keys[:5]}")

        nonzero_b = 0
        allowed_dtypes = (torch.bfloat16, torch.float16, torch.float32)
        for k, exp_shape in arch_shapes.items():
            t = reloaded[k]
            src = mat_state[k].detach().cpu()
            if t.dtype not in allowed_dtypes:
                raise RuntimeError(f"Adapter tensor has disallowed dtype on {k}: {t.dtype} (expected float16/bfloat16/float32)")
            if t.dtype != src.dtype:
                raise RuntimeError(f"Saved adapter dtype mismatch on {k}: disk={t.dtype} != materialized={src.dtype}")
            if t.ndim != 2:
                raise RuntimeError(f"Adapter tensor must be 2D on {k}, got shape {tuple(t.shape)}")
            if tuple(t.shape) != exp_shape:
                raise RuntimeError(
                    f"Pinned architecture shape mismatch on {k}: disk={tuple(t.shape)} != pinned={exp_shape}"
                )
            if not torch.isfinite(t).all():
                raise RuntimeError(f"Non-finite (NaN/Inf) value in saved adapter tensor: {k}")
            if not torch.equal(t, src):
                raise RuntimeError(f"Saved disk adapter tensor does not match materialized source bit-for-bit on {k}")
            if k.endswith(".lora_B.weight") and float(t.float().abs().max().item()) > 0.0:
                nonzero_b += 1

        if nonzero_b == 0:
            raise RuntimeError("All saved lora_B.weight tensors are identically zero (no training occurred!)")

        from halo.models.loopnull import _base_model_identity

        base_ident = (
            dict(precomputed_base_ident)
            if precomputed_base_ident is not None
            else _base_model_identity(peft_model)
        )
        audit: dict[str, Any] = {
            "checkpoint_dir": str(output_dir),
            "num_adapter_tensors": len(reloaded),
            "nonzero_lora_B_tensors": nonzero_b,
            "prelude_adapter_keys": 0,
            "all_tensors_finite": True,
            "adapter_safetensors_sha256": _sha256_bytes(st_path.read_bytes()),
            "adapter_config_sha256": _sha256_bytes(cfg_path.read_bytes()),
            "loopnull_enabled": bool(loopnull_enabled),
            "sidecar_saved": sidecar_path is not None and Path(sidecar_path).is_file(),
            **base_ident,
        }

        if loopnull_enabled:
            assert basis_path is not None
            bases, _, basis_sha = load_loopnull_bases(basis_path, expected_sha256)
            proj_to_fam = {
                "q_proj": "q_rel",
                "relative_position_bias": "q_rel",
                "k_proj": "k",
                "v_proj": "v",
                "o_proj": "o",
            }
            max_rel_orth = 0.0
            max_reconstruct_err = 0.0
            checked_core_a = 0
            sidecar_data = torch.load(Path(tmp_dir) / LOOPNULL_RESUME_SIDECAR, map_location="cpu", weights_only=False)
            disk_raw_u: dict[str, torch.Tensor] = sidecar_data["raw_u_state"]
            if len(disk_raw_u) != 60:
                raise RuntimeError(f"Expected 60 raw U tensors in sidecar, found {len(disk_raw_u)}")
            for uk, ut in disk_raw_u.items():
                if not torch.isfinite(ut).all():
                    raise RuntimeError(f"Non-finite raw U tensor in sidecar: {uk}")

            for k, tensor in reloaded.items():
                if not k.endswith(".lora_A.weight"):
                    continue
                for layer_idx in range(6, 18):
                    token = f".layers.{layer_idx}.self_attn."
                    if token in k:
                        proj = k.split(token, 1)[1].split(".", 1)[0]
                        fam = proj_to_fam[proj]
                        q = bases[f"L{layer_idx:02d}.{fam}"].float()  # [d_in, k]
                        a_f = tensor.float()  # [r, d_in]
                        a_norm = float(torch.linalg.norm(a_f).item())
                        if not math.isfinite(a_norm) or a_norm <= 0.0:
                            raise RuntimeError(f"Invalid Core lora_A norm on {k}: {a_norm}")
                        proj_a = (a_f @ q) @ q.T
                        orth_err = float(torch.linalg.norm(a_f - proj_a).item()) / a_norm
                        max_rel_orth = max(max_rel_orth, orth_err)

                        # Recompute A directly from disk raw_u @ Q^T * scale and check BF16 match!
                        u_matches = [ut for uk, ut in disk_raw_u.items() if uk.endswith(k.split("base_model.model.", 1)[-1])]
                        if len(u_matches) != 1:
                            raise RuntimeError(f"Sidecar raw_u lookup failed for {k}: {len(u_matches)} matches")
                        recomp = (expected_scale * (u_matches[0].float() @ q.T)).to(tensor.dtype).float()
                        rec_abs_err = float((recomp - a_f).abs().max().item())
                        recomp_norm = max(float(torch.linalg.norm(recomp).item()), 1e-8)
                        rec_rel_err = float(torch.linalg.norm(recomp - a_f).item()) / recomp_norm
                        max_reconstruct_err = max(max_reconstruct_err, rec_abs_err, rec_rel_err)
                        checked_core_a += 1
                        break

            if checked_core_a != 60:
                raise RuntimeError(f"Expected 60 Core L6-17 lora_A tensors, found {checked_core_a}")
            if max_rel_orth > max_orth_rel_err:
                raise RuntimeError(f"LoopNull subspace leakage: max_rel_orth={max_rel_orth:.6f} > {max_orth_rel_err}")
            if not math.isfinite(max_reconstruct_err) or max_reconstruct_err > max_reconstruct_tol:
                raise RuntimeError(
                    f"LoopNull Core A reconstruction mismatch: max_reconstruct_err={max_reconstruct_err:.6f} > {max_reconstruct_tol}"
                )

            remapped = remap_loopnull_restore_state(peft_model, dict(reloaded), str(tmp_dir))
            max_restore_diff = 0.0
            for k, orig_u in raw_u.items():
                matched_keys = [rk for rk in remapped if rk.endswith(k.split("base_model.model.", 1)[-1])]
                if not matched_keys:
                    raise RuntimeError(f"Remapped restore missing key for {k}")
                diff = float((remapped[matched_keys[0]].float() - orig_u.float()).abs().max().item())
                if not math.isfinite(diff):
                    raise RuntimeError(f"Non-finite restore diff for {k}")
                max_restore_diff = max(max_restore_diff, diff)
            if max_restore_diff > 0.0:
                raise RuntimeError(f"Sidecar restore not bit-exact: max_abs_diff={max_restore_diff}")

            audit.update(
                {
                    "basis_sha256": basis_sha,
                    "checked_core_lora_a": checked_core_a,
                    "checked_raw_u": len(disk_raw_u),
                    "max_rel_orthogonal_leakage": max_rel_orth,
                    "max_reconstruct_abs_diff": max_reconstruct_err,
                    "sidecar_restore_max_abs_diff": max_restore_diff,
                    "sidecar_sha256": _sha256_bytes((tmp_dir / LOOPNULL_RESUME_SIDECAR).read_bytes()),
                    "schema_and_subspace_pass": True,
                    "reload_parity_verified": False,
                    "PASS": False,
                }
            )
        else:
            audit["schema_and_subspace_pass"] = True
            audit["reload_parity_verified"] = False
            audit["PASS"] = False

        if metadata:
            audit["training_metadata"] = metadata
        (tmp_dir / "sft_loopnull_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")

        # Publish into a fresh immutable directory (never destructively removes an existing checkpoint!)
        if output_dir.exists():
            raise FileExistsError(f"Refusing to overwrite existing immutable checkpoint directory: {output_dir}")
        os.replace(tmp_dir, output_dir)
        return audit
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def finalize_checkpoint_reload_audit(
    ckpt_dir: Path,
    audit: dict[str, Any],
    *,
    reload_logit_max_abs_diff: float,
    parity_details: dict[str, float] | None = None,
    probe_panel: list[dict[str, Any]] | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Atomically stamp `PASS: True` into `sft_loopnull_audit.json` ONLY AFTER reload parity succeeds!"""
    if not audit.get("schema_and_subspace_pass"):
        raise RuntimeError("Cannot finalize checkpoint audit without schema_and_subspace_pass=True")
    if isinstance(reload_logit_max_abs_diff, bool) or not isinstance(reload_logit_max_abs_diff, (int, float)):
        raise RuntimeError(f"Non-numeric reload_logit_max_abs_diff: {reload_logit_max_abs_diff!r}")
    if not math.isfinite(float(reload_logit_max_abs_diff)):
        raise RuntimeError(f"Non-finite reload_logit_max_abs_diff: {reload_logit_max_abs_diff}")
    audit["disk_reload_logit_max_abs_diff"] = float(reload_logit_max_abs_diff)
    if parity_details:
        for pk, pv in parity_details.items():
            if isinstance(pv, bool) or not isinstance(pv, (int, float)):
                raise RuntimeError(f"Non-numeric reload parity metric {pk}: {pv!r} (structured data belongs in probe_panel/extra_metadata)")
            fv = float(pv)
            if not math.isfinite(fv):
                raise RuntimeError(f"Non-finite reload parity metric {pk}: {pv}")
            audit[pk] = fv
    if probe_panel is not None:
        if not isinstance(probe_panel, list) or any(not isinstance(item, dict) for item in probe_panel):
            raise RuntimeError("probe_panel must be a list of dicts")
        audit["disk_reload_probe_panel"] = list(probe_panel)
    if extra_metadata is not None:
        if not isinstance(extra_metadata, dict):
            raise RuntimeError("extra_metadata must be a dict")
        tm = dict(audit.get("training_metadata") or {})
        tm.update(extra_metadata)
        audit["training_metadata"] = tm
        for mk in (
            "post_reload_peak_gpu_gb",
            "post_reload_peak_gpu_allocated_gb_by_rank",
            "post_reload_peak_gpu_reserved_gb_by_rank",
        ):
            if mk in extra_metadata:
                audit[mk] = extra_metadata[mk]
    audit["reload_parity_verified"] = True
    audit["PASS"] = True
    audit["finalized_at_utc"] = datetime.now(UTC).isoformat()
    audit_path = ckpt_dir / "sft_loopnull_audit.json"
    tmp = audit_path.with_suffix(f".json.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    os.chmod(tmp, 0o644)
    os.replace(tmp, audit_path)
    return audit


def publish_best_checkpoint_pointer(out_dir: Path, target_ckpt_dir: Path, *, val_loss: float, epoch: int, audit: dict[str, Any]) -> Path:
    """Non-destructively update `checkpoint_best.json` via atomic os.replace ONLY for fully PASSed checkpoints!"""
    if audit.get("PASS") is not True or audit.get("reload_parity_verified") is not True:
        raise RuntimeError(
            f"Refusing to promote checkpoint {target_ckpt_dir.name}: PASS={audit.get('PASS')} "
            f"reload_parity_verified={audit.get('reload_parity_verified')}"
        )
    pointer_path = out_dir / "checkpoint_best.json"
    payload = {
        "updated_at_utc": datetime.now(UTC).isoformat(),
        "best_checkpoint_dir": str(target_ckpt_dir.resolve()),
        "best_checkpoint_name": target_ckpt_dir.name,
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "adapter_safetensors_sha256": audit.get("adapter_safetensors_sha256"),
        "adapter_config_sha256": audit.get("adapter_config_sha256"),
        "sidecar_sha256": audit.get("sidecar_sha256"),
        "base_weights_sha256": audit.get("base_weights_sha256"),
        "base_buffers_sha256": audit.get("base_buffers_sha256"),
        "base_shards_sha256": audit.get("base_shards_sha256"),
        "disk_reload_logit_max_abs_diff": audit.get("disk_reload_logit_max_abs_diff"),
        "disk_reload_per_layer_max_abs_diff": audit.get("disk_reload_per_layer_max_abs_diff"),
        "disk_reload_mean_kl_div": audit.get("disk_reload_mean_kl_div"),
        "disk_reload_top1_agree": audit.get("disk_reload_top1_agree"),
        "disk_reload_late_max_abs_diff": audit.get("disk_reload_late_max_abs_diff"),
        "disk_reload_late_mean_abs_diff": audit.get("disk_reload_late_mean_abs_diff"),
        "disk_reload_late_mean_kl_div": audit.get("disk_reload_late_mean_kl_div"),
        "disk_reload_late_top1_agree": audit.get("disk_reload_late_top1_agree"),
        "disk_reload_late_probe_tokens": audit.get("disk_reload_late_probe_tokens"),
        "disk_reload_probe_panel": audit.get("disk_reload_probe_panel"),
        "post_reload_peak_gpu_gb": audit.get("post_reload_peak_gpu_gb"),
        "post_reload_peak_gpu_allocated_gb_by_rank": audit.get("post_reload_peak_gpu_allocated_gb_by_rank"),
        "post_reload_peak_gpu_reserved_gb_by_rank": audit.get("post_reload_peak_gpu_reserved_gb_by_rank"),
    }
    tmp = pointer_path.with_suffix(f".json.tmp.{os.getpid()}.{time.time_ns()}")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, pointer_path)
    return pointer_path


def gather_peak_gpu_gb_collective(
    device: torch.device,
    *,
    world_size: int,
    sample_fn: Any | None = None,
) -> tuple[list[float], list[float]]:
    """Collectively gather per-rank peak GPU allocated/reserved GiB along with any rank-local telemetry
    read error in ONE all_gather so a local CUDA counter fault NEVER leaves a peer waiting (Audit #43)."""
    local_exc: BaseException | None = None
    alloc = 0.0
    resv = 0.0
    try:
        if sample_fn is not None:
            a_v, r_v = sample_fn()
            alloc, resv = float(a_v), float(r_v)
        elif torch.cuda.is_available():
            alloc = round((torch.cuda.max_memory_allocated(device) / (1024**3)), 2)
            resv = round((torch.cuda.max_memory_reserved(device) / (1024**3)), 2)
    except BaseException as exc:
        local_exc = exc

    if world_size > 1 and dist.is_available() and dist.is_initialized():
        local_err = f"{type(local_exc).__name__}: {local_exc}" if local_exc is not None else None
        gathered: list[tuple[float, float, str | None]] = [(0.0, 0.0, None)] * world_size
        dist.all_gather_object(gathered, (alloc, resv, local_err))
        if local_exc is not None:
            raise local_exc
        peer_errs = [f"rank {r}: {err}" for r, (_a, _r, err) in enumerate(gathered) if err is not None]
        if peer_errs:
            raise RuntimeError(f"Collective abort during peak_gpu_telemetry: peer rank failure(s): {'; '.join(peer_errs)}")
        return [float(a) for a, _r, _e in gathered], [float(r) for _a, r, _e in gathered]

    if local_exc is not None:
        raise local_exc
    return [alloc], [resv]


def _collective_abort_if_any_rank_failed(local_exc: BaseException | None, context: str) -> None:
    """Agree across all ranks BEFORE crossing a collective or committing a checkpoint so a single-rank failure
    never hangs peers or allows rank 0 to stamp PASS/promote after another rank rejected."""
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
        raise RuntimeError(f"Collective abort during {context}: peer rank failure(s): {'; '.join(peer_errs)}")


def validate_training_config(args: argparse.Namespace) -> None:
    """Fail-closed validation of training hyperparameters (Astra Audit #40 P0: refuse reentrant GC on looped layers)."""
    if getattr(args, "gradient_checkpointing", False) and getattr(args, "use_reentrant_checkpointing", False):
        raise ValueError(
            "REFUSED: --use-reentrant-checkpointing silently corrupts DDP/FSDP2 gradients on 3-pass looped layers "
            "(Astra Audit #40 P0: 0.112 grad error vs 5.96e-8 non-reentrant). Use --no-use-reentrant-checkpointing."
        )


def select_stratified_val_subset(
    val_examples: list[TokenizedSFTExample],
    max_examples: int,
    *,
    seed: int,
) -> list[TokenizedSFTExample]:
    """Deterministically select up to `max_examples` stratified round-robin across `(teacher_model, tier)` cells."""
    if max_examples <= 0 or len(val_examples) <= max_examples:
        return list(val_examples)
    rng = random.Random(seed + 777)
    by_cell: dict[str, list[TokenizedSFTExample]] = {}
    for ex in val_examples:
        by_cell.setdefault(f"{ex.teacher_model}|tier{ex.tier}", []).append(ex)
    cells = sorted(by_cell.keys())
    for c in cells:
        by_cell[c].sort(key=lambda x: x.task_id)
        rng.shuffle(by_cell[c])
    selected: list[TokenizedSFTExample] = []
    idx = 0
    while len(selected) < max_examples:
        progressed = False
        for c in cells:
            bucket = by_cell[c]
            if idx < len(bucket):
                selected.append(bucket[idx])
                progressed = True
                if len(selected) >= max_examples:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def _select_teacher_first_stratified(
    examples: list[TokenizedSFTExample],
    max_examples: int,
    *,
    seed: int,
) -> list[TokenizedSFTExample]:
    """Select round-robin across `teacher_model`s FIRST, cycling through each teacher's tiers so every
    source family (e.g. Kimi, DeepSeek, RFT) is covered even when `max_examples` < total cells."""
    if max_examples <= 0 or len(examples) <= max_examples:
        return list(examples)
    rng = random.Random(seed + 13)
    by_teacher: dict[str, dict[int, list[TokenizedSFTExample]]] = {}
    for ex in examples:
        by_teacher.setdefault(ex.teacher_model, {}).setdefault(ex.tier, []).append(ex)
    teacher_queues: dict[str, list[TokenizedSFTExample]] = {}
    for t_name in sorted(by_teacher.keys()):
        tier_map = by_teacher[t_name]
        tiers = sorted(tier_map.keys())
        for tr in tiers:
            tier_map[tr].sort(key=lambda x: x.task_id)
            rng.shuffle(tier_map[tr])
        q: list[TokenizedSFTExample] = []
        idx = 0
        while True:
            progressed = False
            for tr in tiers:
                if idx < len(tier_map[tr]):
                    q.append(tier_map[tr][idx])
                    progressed = True
            if not progressed:
                break
            idx += 1
        teacher_queues[t_name] = q

    teachers = sorted(teacher_queues.keys())
    selected: list[TokenizedSFTExample] = []
    idx = 0
    while len(selected) < max_examples:
        progressed = False
        for t_name in teachers:
            q = teacher_queues[t_name]
            if idx < len(q):
                selected.append(q[idx])
                progressed = True
                if len(selected) >= max_examples:
                    break
        if not progressed:
            break
        idx += 1
    return selected


def build_reload_parity_probes(
    val_examples: list[TokenizedSFTExample],
    train_examples: list[TokenizedSFTExample],
    device: torch.device,
    *,
    max_probes: int = 8,
    max_probe_tokens: int = 512,
    seed: int = 42,
    return_metadata: bool = False,
) -> list[torch.Tensor] | tuple[list[torch.Tensor], list[dict[str, Any]]]:
    """Select up to `max_probes` teacher-first stratified examples and extract contiguous windows covering assistant turns."""
    pool = list(val_examples) if val_examples else list(train_examples)
    chosen = _select_teacher_first_stratified(pool, max_probes, seed=seed)
    probes: list[torch.Tensor] = []
    meta: list[dict[str, Any]] = []
    for ex in chosen:
        ids = ex.input_ids
        if len(ids) <= max_probe_tokens:
            start, end = 0, len(ids)
            window = ids
        else:
            # Anchor window so it spans the first assistant transition (prompt context + assistant completion tokens).
            first_asst = next((i for i, y in enumerate(ex.labels) if y != IGNORE_INDEX), 0)
            start = max(0, min(first_asst - (max_probe_tokens // 4), len(ids) - max_probe_tokens))
            end = start + max_probe_tokens
            window = ids[start:end]
        probes.append(torch.tensor([window], dtype=torch.long, device=device))
        meta.append(
            {
                "task_id": ex.task_id,
                "seed": ex.seed,
                "teacher_model": ex.teacher_model,
                "tier": ex.tier,
                "slice": [int(start), int(end)],
                "total_tokens": int(len(ids)),
            }
        )
    if return_metadata:
        return probes, meta
    return probes


def build_full_prefix_late_probes(
    val_examples: list[TokenizedSFTExample],
    train_examples: list[TokenizedSFTExample],
    device: torch.device,
    *,
    max_probes: int = 1,
    late_tokens: int = 32,
) -> tuple[list[tuple[torch.Tensor, list[int]]], list[dict[str, Any]]]:
    """Select the longest validation example(s) and return `(full_input_ids_tensor, late_positions)`
    for full-prefix late-position reload parity verification (Audit #45 32k gate)."""
    if max_probes <= 0 or late_tokens <= 0:
        return [], []
    pool = list(val_examples) if val_examples else list(train_examples)
    if not pool:
        return [], []
    # Deterministic longest-first ordering (tie-broken by seed, task_id)
    chosen = sorted(pool, key=lambda ex: (-len(ex.input_ids), ex.seed, ex.task_id))[:max_probes]
    probes: list[tuple[torch.Tensor, list[int]]] = []
    meta: list[dict[str, Any]] = []
    for ex in chosen:
        ids = ex.input_ids
        seq_len = len(ids)
        # Audit #46 P0: Causal LM predicts supervised target token at index `i` from hidden state at `i - 1`!
        pred_pos = [i - 1 for i in range(1, seq_len) if ex.labels[i] != IGNORE_INDEX]
        if len(pred_pos) < late_tokens:
            raise RuntimeError(
                f"Full-prefix late probe requires >= {late_tokens} supervised predictor positions, "
                f"got {len(pred_pos)} for seed={ex.seed} task={ex.task_id}"
            )
        sel = pred_pos[-late_tokens:]
        probes.append((torch.tensor([ids], dtype=torch.long, device=device), sel))
        meta.append(
            {
                "kind": "full_prefix_late",
                "task_id": ex.task_id,
                "seed": ex.seed,
                "teacher_model": ex.teacher_model,
                "tier": ex.tier,
                "full_seq_len": int(seq_len),
                "late_predictor_positions_range": [int(sel[0]), int(sel[-1])],
                "late_target_positions_range": [int(sel[0] + 1), int(sel[-1] + 1)],
                "num_late_positions": int(len(sel)),
            }
        )
    return probes, meta


@torch.no_grad()
def verify_disk_reload_logit_parity_via_fresh_adapter(
    peft_model: Any,
    ckpt_dir: Path,
    sample_input_ids: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, ...],
    *,
    full_prefix_late_probes: list[tuple[torch.Tensor, list[int]]] | None = None,
    max_abs_tol: float = 5e-2,
    per_layer_abs_tol: float = 2e-3,
    max_mean_kl_tol: float = 1e-1,
    max_mean_abs_tol: float = 3.5e-1,
    min_top1_agree: float = 0.90,
    expected_lora_module_paths: set[str] | None = None,
    details_out: dict[str, Any] | None = None,
    collective_sync: bool = False,
) -> float:
    """Load saved disk adapter into a fresh standard PEFT adapter slot (no SubspaceLoraA) on the same frozen base,
    REJECT any PEFT missing/unexpected key discrepancies, verify exact per-layer algebraic equivalence across
    ALL adapted LoRA modules (and every expected module path when specified) AND full-model forward-pass
    logit/KL parity across all probe tensors (plus optional full-prefix late-position slices), then delete the
    temp slot.

    When `collective_sync=True` (FSDP2 / multi-rank), agrees across ALL ranks BEFORE entering sharded Gate-2
    forwards and after probe evaluation so a rank-local adapter read/Gate-1 failure NEVER strands peers in an
    FSDP2 collective, and reduces worst-case metrics across all ranks.
    """
    use_coll = bool(collective_sync and dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1)
    peft_model.eval()
    lm = _unwrap_peft_to_causal_lm(peft_model)
    probe_list = [sample_input_ids] if isinstance(sample_input_ids, torch.Tensor) else list(sample_input_ids)
    late_list = list(full_prefix_late_probes or [])
    if not probe_list and not late_list:
        raise ValueError("verify_disk_reload_logit_parity_via_fresh_adapter requires at least one probe tensor")

    # Unified probe sequence: `(input_ids, selected_positions_or_None, is_late_probe)`
    all_probes: list[tuple[torch.Tensor, list[int] | None, bool]] = [(p, None, False) for p in probe_list] + [
        (p, pos, True) for (p, pos) in late_list
    ]

    peft_model.set_adapter("default")
    live_logits_list: list[torch.Tensor] = []
    live_local_exc: BaseException | None = None
    for pids, sel_pos, _is_late in all_probes:
        am = torch.ones_like(pids)
        h_live = lm.model(input_ids=pids, attention_mask=am, use_cache=False).last_hidden_state
        try:
            if sel_pos is not None:
                pos_t = torch.tensor(sel_pos, dtype=torch.long, device=h_live.device)
                h_sel = h_live.index_select(1, pos_t)
                l_live = lm.lm_head(h_sel).float()
            else:
                l_live = lm.lm_head(h_live).float()
            if getattr(lm, "logit_softcap", None) is not None:
                l_live = lm.logit_softcap(l_live)
            live_logits_list.append(l_live)
        except BaseException as exc:
            if live_local_exc is None:
                live_local_exc = exc
        if use_coll:
            _collective_abort_if_any_rank_failed(live_local_exc, context="reload_parity:live_probe")
        elif live_local_exc is not None:
            raise live_local_exc

    verify_name = "_disk_reload_verify"
    adapter_loaded = False
    pre_gate2_exc: BaseException | None = None
    checked_paths: set[str] = set()
    expected_live_paths: set[str] = set()
    per_layer_max_diff = 0.0
    checked_layers = 0
    try:
        try:
            load_res = peft_model.load_adapter(str(ckpt_dir), adapter_name=verify_name, is_trainable=False)
            adapter_loaded = True
            if load_res is None:
                raise RuntimeError("PEFT load_adapter returned None instead of IncompatibleKeys receipt!")
            missing = list(getattr(load_res, "missing_keys", []) or [])
            unexpected = list(getattr(load_res, "unexpected_keys", []) or [])
            if missing or unexpected:
                raise RuntimeError(
                    f"PEFT load_adapter key discrepancies rejected: "
                    f"missing={len(missing)} ({missing[:5]}), unexpected={len(unexpected)} ({unexpected[:5]})"
                )

            # Gate 1 (MANDATORY whenever adapted PeftLoraLinear modules exist or expected_lora_module_paths is given):
            # Verify EVERY adapted LoRA module path individually on a fixed BF16 probe so zeroing/tampering ANY single
            # exported B/A matrix ALWAYS fails even if full-model argmax happens to agree!
            try:
                from peft.tuners.lora.layer import Linear as _PeftLoraLinear
            except ImportError:
                _PeftLoraLinear = ()  # type: ignore[assignment]
            if _PeftLoraLinear:
                g = torch.Generator(device="cpu")
                g.manual_seed(20261205)
                for mod_name, mod in peft_model.named_modules():
                    if not isinstance(mod, _PeftLoraLinear):
                        continue
                    if "default" in getattr(mod, "lora_A", {}):
                        expected_live_paths.add(mod_name)
                        if verify_name not in getattr(mod, "lora_A", {}) or verify_name not in getattr(mod, "lora_B", {}):
                            raise RuntimeError(f"Reloaded adapter {verify_name!r} missing adapted LoRA module: {mod_name}")
                        base_w = mod.get_base_layer().weight
                        x_probe = torch.randn((1, 16, mod.in_features), generator=g, dtype=torch.float32).to(
                            device=base_w.device, dtype=base_w.dtype
                        )
                        peft_model.set_adapter("default")
                        y_live = mod(x_probe).float()
                        peft_model.set_adapter(verify_name)
                        y_disk = mod(x_probe).float()
                        ldiff = float((y_live - y_disk).abs().max().item())
                        if not math.isfinite(ldiff):
                            raise RuntimeError(f"Non-finite per-layer reload parity diff on {mod_name}: {ldiff}")
                        per_layer_max_diff = max(per_layer_max_diff, ldiff)
                        checked_paths.add(mod_name)

            checked_layers = len(checked_paths)
            if expected_lora_module_paths is not None:
                if checked_paths != expected_lora_module_paths:
                    miss_p = sorted(expected_lora_module_paths - checked_paths)
                    extra_p = sorted(checked_paths - expected_lora_module_paths)
                    raise RuntimeError(
                        f"Disk-reload numerical probe module-path mismatch: checked={checked_layers} vs "
                        f"expected={len(expected_lora_module_paths)} (missing={miss_p[:5]}, extra={extra_p[:5]})"
                    )
            elif expected_live_paths and checked_paths != expected_live_paths:
                raise RuntimeError(
                    f"Disk-reload numerical probe missed adapted modules: checked={checked_layers} vs live={len(expected_live_paths)}"
                )

            if checked_layers > 0 and per_layer_max_diff > per_layer_abs_tol:
                raise RuntimeError(
                    f"Disk-reload per-layer algebraic parity FAILED across {checked_layers} LoRA layers: "
                    f"per_layer_max_abs_diff={per_layer_max_diff:.6f} > {per_layer_abs_tol}"
                )
        except BaseException as exc:
            pre_gate2_exc = exc

        # Astra Audit #41 P0 fix: ALL ranks MUST agree on adapter read + Gate 1 BEFORE ANY rank enters sharded Gate-2 forwards!
        if use_coll:
            _collective_abort_if_any_rank_failed(pre_gate2_exc, context="reload_parity:pre_gate2")
        elif pre_gate2_exc is not None:
            raise pre_gate2_exc

        # Gate 2: Full-model forward-pass distributional & logit parity across ALL probe tensors (worst-case envelope).
        peft_model.set_adapter(verify_name)
        diff = 0.0
        mean_diff = 0.0
        mean_kl = 0.0
        top1_agree = 1.0
        total_probe_tokens = 0
        late_diff = 0.0
        late_mean_diff = 0.0
        late_mean_kl = 0.0
        late_top1_agree = 1.0
        late_probe_tokens = 0
        gate2_local_exc: BaseException | None = None
        for (pids, sel_pos, is_late), l_live in zip(all_probes, live_logits_list):
            am = torch.ones_like(pids)
            h_disk = lm.model(input_ids=pids, attention_mask=am, use_cache=False).last_hidden_state
            try:
                if sel_pos is not None:
                    pos_t = torch.tensor(sel_pos, dtype=torch.long, device=h_disk.device)
                    h_sel = h_disk.index_select(1, pos_t)
                    l_disk = lm.lm_head(h_sel).float()
                    n_tok_p = len(sel_pos)
                else:
                    l_disk = lm.lm_head(h_disk).float()
                    n_tok_p = int(pids.numel())
                if getattr(lm, "logit_softcap", None) is not None:
                    l_disk = lm.logit_softcap(l_disk)
                d_i = float((l_live - l_disk).abs().max().item())
                md_i = float((l_live - l_disk).abs().mean().item())
                log_p_live = F.log_softmax(l_live, dim=-1)
                log_p_disk = F.log_softmax(l_disk, dim=-1)
                kl_i = float((log_p_live.exp() * (log_p_live - log_p_disk)).sum(dim=-1).mean().item())
                t1_i = float((l_live.argmax(dim=-1) == l_disk.argmax(dim=-1)).float().mean().item())
                if not (math.isfinite(d_i) and math.isfinite(md_i) and math.isfinite(kl_i)):
                    if gate2_local_exc is None:
                        gate2_local_exc = RuntimeError(f"Non-finite disk-reload logits: max={d_i}, mean={md_i}, kl={kl_i}")
                else:
                    diff = max(diff, d_i)
                    mean_diff = max(mean_diff, md_i)
                    mean_kl = max(mean_kl, kl_i)
                    top1_agree = min(top1_agree, t1_i)
                    if is_late:
                        late_diff = max(late_diff, d_i)
                        late_mean_diff = max(late_mean_diff, md_i)
                        late_mean_kl = max(late_mean_kl, kl_i)
                        late_top1_agree = min(late_top1_agree, t1_i)
                        late_probe_tokens += n_tok_p
                total_probe_tokens += n_tok_p
            except BaseException as exc:
                if gate2_local_exc is None:
                    gate2_local_exc = exc
            # Agree after every probe BEFORE entering the next sharded forward or final metric all_reduce!
            if use_coll:
                _collective_abort_if_any_rank_failed(gate2_local_exc, context="reload_parity:gate2_probe")
            elif gate2_local_exc is not None:
                raise gate2_local_exc

        # Reduce WORST metrics across all ranks so rank 0 records the true global worst envelope!
        if use_coll:
            dev = all_probes[0][0].device
            max_t = torch.tensor(
                [diff, per_layer_max_diff, mean_diff, mean_kl, late_diff, late_mean_diff, late_mean_kl],
                dtype=torch.float64,
                device=dev,
            )
            dist.all_reduce(max_t, op=dist.ReduceOp.MAX)
            diff, per_layer_max_diff, mean_diff, mean_kl, late_diff, late_mean_diff, late_mean_kl = [
                float(x) for x in max_t.tolist()
            ]
            min_t = torch.tensor([top1_agree, late_top1_agree], dtype=torch.float64, device=dev)
            dist.all_reduce(min_t, op=dist.ReduceOp.MIN)
            top1_agree, late_top1_agree = [float(x) for x in min_t.tolist()]

        if details_out is not None:
            details_out["disk_reload_per_layer_max_abs_diff"] = float(per_layer_max_diff)
            details_out["disk_reload_checked_lora_layers"] = float(checked_layers)
            details_out["disk_reload_logit_mean_abs_diff"] = float(mean_diff)
            details_out["disk_reload_mean_kl_div"] = float(mean_kl)
            details_out["disk_reload_top1_agree"] = float(top1_agree)
            details_out["disk_reload_num_probes"] = float(len(all_probes))
            details_out["disk_reload_probe_tokens"] = float(total_probe_tokens)
            if late_list:
                details_out["disk_reload_late_max_abs_diff"] = float(late_diff)
                details_out["disk_reload_late_mean_abs_diff"] = float(late_mean_diff)
                details_out["disk_reload_late_mean_kl_div"] = float(late_mean_kl)
                details_out["disk_reload_late_top1_agree"] = float(late_top1_agree)
                details_out["disk_reload_late_probe_tokens"] = float(late_probe_tokens)

        exact_ok = diff <= max_abs_tol
        moe_dist_ok = (
            checked_layers > 0
            and (expected_lora_module_paths is None or checked_paths == expected_lora_module_paths)
            and per_layer_max_diff <= per_layer_abs_tol
            and mean_kl <= max_mean_kl_tol
            and mean_diff <= max_mean_abs_tol
            and top1_agree >= min_top1_agree
        )
        if not (exact_ok or moe_dist_ok):
            raise RuntimeError(
                f"Disk-reload fresh-adapter logit parity FAILED across {len(all_probes)} probe(s) ({total_probe_tokens} toks): "
                f"max_abs_diff={diff:.6f} (> {max_abs_tol}), "
                f"per_layer_max={per_layer_max_diff:.6f} ({checked_layers} layers), "
                f"mean_abs_diff={mean_diff:.6f}, mean_kl={mean_kl:.6f}, top1_agree={top1_agree:.4f}"
            )
        return diff
    finally:
        peft_model.set_adapter("default")
        if adapter_loaded and hasattr(peft_model, "delete_adapter"):
            try:
                peft_model.delete_adapter(verify_name)
            except Exception:
                pass
        peft_model.train()


def commit_checkpoint_with_unanimous_parity(
    *,
    is_main: bool,
    world_size: int,
    ckpt_name: str,
    save_fn: Any,
    verify_fn: Any,
    finalize_and_promote_fn: Any,
    run_verify_on_all_ranks: bool = True,
    post_verify_collective_fn: Any | None = None,
) -> dict[str, Any]:
    """Astra Audit #40/#42 P0-hardened multi-rank checkpoint commit protocol:
      1. Rank 0 saves unverified checkpoint (PASS=False); any I/O failure is broadcast BEFORE peers barrier.
      2. All ranks synchronize, then EVERY rank runs disk-reload parity verification (`verify_fn`).
      3. Unanimous all-rank agreement via `_collective_abort_if_any_rank_failed` is MANDATORY BEFORE
         running optional `post_verify_collective_fn` (e.g. gathering post-reload GPU peaks across ranks)
         and BEFORE rank 0 stamps `PASS=True` or promotes `checkpoint_best.json`.
      4. Finalize/promote errors on rank 0 are likewise broadcast so peers never hang at the trailing barrier.
    """
    save_exc: BaseException | None = None
    audit: dict[str, Any] = {}
    if is_main:
        try:
            audit = save_fn()
        except BaseException as exc:
            save_exc = exc
    _collective_abort_if_any_rank_failed(save_exc, context=f"save:{ckpt_name}")
    if world_size > 1 and dist.is_initialized():
        dist.barrier()

    parity_exc: BaseException | None = None
    parity_result: Any = None
    if run_verify_on_all_ranks or is_main:
        try:
            parity_result = verify_fn()
        except BaseException as exc:
            parity_exc = exc
    # UNANIMOUS APPROVAL GATE: if ANY rank rejected reload parity, EVERY rank raises BEFORE PASS/promote!
    _collective_abort_if_any_rank_failed(parity_exc, context=f"reload_parity:{ckpt_name}")

    if post_verify_collective_fn is not None:
        post_exc: BaseException | None = None
        try:
            post_verify_collective_fn()
        except BaseException as exc:
            post_exc = exc
        _collective_abort_if_any_rank_failed(post_exc, context=f"post_verify:{ckpt_name}")

    promote_exc: BaseException | None = None
    final_audit: dict[str, Any] = audit
    if is_main:
        try:
            final_audit = finalize_and_promote_fn(audit, parity_result)
        except BaseException as exc:
            promote_exc = exc
    _collective_abort_if_any_rank_failed(promote_exc, context=f"promote:{ckpt_name}")
    if world_size > 1 and dist.is_initialized():
        dist.barrier()
    return final_audit


def verify_collective_base_model_identity(
    peft_model: Any,
    *,
    world_size: int,
    ckpt_name: str,
    identity_fn: Any | None = None,
) -> dict[str, str]:
    """Compute frozen base-model identity collectively across all ranks, catching rank-local post-gather
    disk/hashing errors BEFORE crossing `dist.all_gather_object` so a peer can never hang (Audit #42 P0)."""
    if identity_fn is None:
        from halo.models.loopnull import _base_model_identity as identity_fn

    live_base_ident: dict[str, str] | None = None
    read_exc: BaseException | None = None
    try:
        live_base_ident = identity_fn(peft_model)
    except BaseException as exc:
        read_exc = exc
    _collective_abort_if_any_rank_failed(read_exc, context=f"base_identity_read:{ckpt_name}")
    assert live_base_ident is not None

    base_exc: BaseException | None = None
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        ident_triples: list[tuple[str, str, str]] = [("", "", "")] * world_size
        dist.all_gather_object(
            ident_triples,
            (
                live_base_ident.get("base_weights_sha256", ""),
                live_base_ident.get("base_buffers_sha256", ""),
                live_base_ident.get("base_shards_sha256", ""),
            ),
        )
        if len(set(ident_triples)) != 1:
            base_exc = RuntimeError(f"Frozen base identity diverged across ranks at {ckpt_name}: {ident_triples}")
    _collective_abort_if_any_rank_failed(base_exc, context=f"base_identity:{ckpt_name}")
    return live_base_ident


def run_verified_checkpoint_commit(
    *,
    peft_model: Any,
    ckpt_dir: Path,
    out_dir: Path,
    ckpt_name: str,
    epoch_num: int,
    val_m: dict[str, Any],
    best_val_loss: float,
    reload_probes: list[torch.Tensor],
    reload_probe_meta: list[dict[str, Any]],
    full_prefix_late_probes: list[tuple[torch.Tensor, list[int]]] | None = None,
    expected_lora_module_paths: set[str] | None,
    per_layer_abs_tol: float,
    max_mean_kl_tol: float,
    max_mean_abs_tol: float,
    is_main: bool,
    world_size: int,
    save_fn: Any,
    gather_peak_gpu_gb_fn: Any,
    rec: dict[str, Any],
    history: list[dict[str, Any]],
) -> tuple[dict[str, Any], float]:
    """Production checkpoint save -> all-rank reload parity -> cross-rank post-reload memory gather ->
    atomic PASS=True audit finalization (with structured probe panel & post-reload peaks) -> best pointer promotion."""
    post_peaks_box: dict[str, list[float]] = {"alloc": [], "resv": []}
    updated_best = float(best_val_loss)

    def _do_verify() -> tuple[float, dict[str, float]]:
        parity_details: dict[str, float] = {}
        diff_val = verify_disk_reload_logit_parity_via_fresh_adapter(
            peft_model,
            ckpt_dir,
            reload_probes,
            full_prefix_late_probes=full_prefix_late_probes,
            per_layer_abs_tol=per_layer_abs_tol,
            max_mean_kl_tol=max_mean_kl_tol,
            max_mean_abs_tol=max_mean_abs_tol,
            expected_lora_module_paths=expected_lora_module_paths,
            details_out=parity_details,
            collective_sync=(world_size > 1),
        )
        return diff_val, parity_details

    def _collect_post_reload_peaks() -> None:
        p_alloc, p_resv = gather_peak_gpu_gb_fn()
        post_peaks_box["alloc"] = list(p_alloc)
        post_peaks_box["resv"] = list(p_resv)

    def _do_finalize_and_promote(audit_in: dict[str, Any], parity_res: tuple[float, dict[str, float]]) -> dict[str, Any]:
        nonlocal updated_best
        reload_logit_diff, parity_details = parity_res
        post_alloc_gb = post_peaks_box["alloc"]
        post_resv_gb = post_peaks_box["resv"]
        post_meta: dict[str, Any] = {
            "post_reload_peak_gpu_gb": max(post_alloc_gb) if post_alloc_gb else 0.0,
            "post_reload_peak_gpu_allocated_gb_by_rank": post_alloc_gb,
            "post_reload_peak_gpu_reserved_gb_by_rank": post_resv_gb,
        }
        rec.update(post_meta)
        final_audit = finalize_checkpoint_reload_audit(
            ckpt_dir,
            audit_in,
            reload_logit_max_abs_diff=reload_logit_diff,
            parity_details=parity_details,
            probe_panel=reload_probe_meta,
            extra_metadata=post_meta,
        )
        history.append(rec)
        print(
            f"Saved & verified {ckpt_dir}: PASS={final_audit['PASS']} max_orth={final_audit.get('max_rel_orthogonal_leakage')} "
            f"per_layer_diff={parity_details.get('disk_reload_per_layer_max_abs_diff', 0.0):.5f} "
            f"mean_kl={parity_details.get('disk_reload_mean_kl_div', 0.0):.6f} "
            f"top1={parity_details.get('disk_reload_top1_agree', 1.0):.4f} "
            f"probes={int(parity_details.get('disk_reload_num_probes', 1))} "
            f"reload_logit_diff={reload_logit_diff:.5f} "
            f"post_peak_alloc={post_alloc_gb} post_peak_resv={post_resv_gb}",
            flush=True,
        )
        if int(val_m.get("val_tokens", 0)) > 0 and float(val_m["val_loss"]) < updated_best:
            updated_best = float(val_m["val_loss"])
            ptr = publish_best_checkpoint_pointer(out_dir, ckpt_dir, val_loss=updated_best, epoch=epoch_num, audit=final_audit)
            print(f"Updated {ptr} -> {ckpt_dir.name} (val_loss={updated_best:.4f})", flush=True)
        return final_audit

    final_audit = commit_checkpoint_with_unanimous_parity(
        is_main=is_main,
        world_size=world_size,
        ckpt_name=ckpt_name,
        save_fn=save_fn,
        verify_fn=_do_verify,
        finalize_and_promote_fn=_do_finalize_and_promote,
        run_verify_on_all_ranks=(world_size > 1),
        post_verify_collective_fn=_collect_post_reload_peaks,
    )
    return final_audit, updated_best


@torch.no_grad()
def verify_fresh_reload_logit_parity(
    live_peft_model: nn.Module,
    fresh_reloaded_peft_model: nn.Module,
    sample_input_ids: torch.Tensor,
    *,
    max_abs_tol: float = 5e-2,
) -> float:
    """Compare fixed-token logits between live trained SubspaceLoraA model and a freshly reloaded PEFT model."""
    live_peft_model.eval()
    fresh_reloaded_peft_model.eval()
    lm_live = _unwrap_peft_to_causal_lm(live_peft_model)
    lm_fresh = _unwrap_peft_to_causal_lm(fresh_reloaded_peft_model)
    am = torch.ones_like(sample_input_ids)
    h1 = lm_live.model(input_ids=sample_input_ids, attention_mask=am, use_cache=False).last_hidden_state
    h2 = lm_fresh.model(input_ids=sample_input_ids, attention_mask=am, use_cache=False).last_hidden_state
    l1 = lm_live.lm_head(h1).float()
    l2 = lm_fresh.lm_head(h2).float()
    if getattr(lm_live, "logit_softcap", None) is not None:
        l1 = lm_live.logit_softcap(l1)
    if getattr(lm_fresh, "logit_softcap", None) is not None:
        l2 = lm_fresh.logit_softcap(l2)
    diff = float((l1 - l2).abs().max().item())
    if not math.isfinite(diff) or diff > max_abs_tol:
        raise RuntimeError(f"Fresh-reload logit parity failed: max_abs_diff={diff} > {max_abs_tol}")
    return diff


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float = 0.05) -> float:
    if total_steps <= 1:
        return peak_lr
    if warmup_steps > 0 and step < warmup_steps:
        return peak_lr * float(step + 1) / float(warmup_steps)
    progress = min(max(float(step - warmup_steps) / float(max(1, total_steps - warmup_steps)), 0.0), 1.0)
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress)))


@torch.no_grad()
def evaluate_val_split(
    wrapper: LoopNullSFTWrapper,
    val_examples: list[TokenizedSFTExample],
    device: torch.device,
    *,
    rank: int,
    world_size: int,
    sync_forward_count: bool = False,
) -> dict[str, float]:
    """Evaluate validation split on the unwrapped `LoopNullSFTWrapper`.

    When `sync_forward_count=True` (required under FSDP2 sharded weights!), pads shorter rank shards
    with dummy no-grad forwards so every rank enters the exact same number of FSDP2 all-gathers.
    """
    wrapper.eval()
    local_loss = 0.0
    local_tokens = 0
    local_correct = 0

    if sync_forward_count and world_size > 1 and val_examples:
        n_rounds = math.ceil(len(val_examples) / world_size)
        for r_idx in range(n_rounds):
            idx = r_idx * world_size + rank
            is_real = idx < len(val_examples)
            ex = val_examples[idx] if is_real else val_examples[0]
            input_ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            labels = torch.tensor([ex.labels], dtype=torch.long, device=device)
            loss_sum, n_tok, n_corr = wrapper(input_ids, attention_mask, labels)
            if is_real:
                local_loss += float(loss_sum.item())
                local_tokens += int(n_tok.item())
                local_correct += int(n_corr.item())
    else:
        for idx in range(rank, len(val_examples), world_size):
            ex = val_examples[idx]
            input_ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
            attention_mask = torch.ones_like(input_ids)
            labels = torch.tensor([ex.labels], dtype=torch.long, device=device)
            loss_sum, n_tok, n_corr = wrapper(input_ids, attention_mask, labels)
            local_loss += float(loss_sum.item())
            local_tokens += int(n_tok.item())
            local_correct += int(n_corr.item())

    stats_t = torch.tensor([local_loss, float(local_tokens), float(local_correct)], dtype=torch.float64, device=device)
    if world_size > 1 and dist.is_initialized():
        dist.all_reduce(stats_t, op=dist.ReduceOp.SUM)
    tot_loss, tot_toks, tot_corr = stats_t.tolist()
    wrapper.train()
    return {
        "val_loss": tot_loss / max(1.0, tot_toks),
        "val_token_acc": tot_corr / max(1.0, tot_toks),
        "val_tokens": int(tot_toks),
    }


def _load_inkling_model(model_path: str, device: torch.device, *, world_size: int = 1) -> tuple[nn.Module, Any]:
    """Load Inkling-2-Mini via Halo's canonical `load_distributed_model` (letting Halo resolve inkling2_relative_flex)."""
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model

    pc = ParallelismConfig(
        world_size=world_size,
        gpus_per_node=world_size,
        ep_size=1,
        cp_size=1,
        tp_size=1,
        pp_size=1,
        use_grouped_gemm=True,
        frozen_quantized_experts=False,
    )
    model, tokenizer = load_distributed_model(
        model_name_or_path=model_path,
        parallelism_config=pc,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation=None,  # Halo resolves inkling2_relative_flex automatically!
    )
    return model.to(device), tokenizer


def _trainable_fingerprint(params: list[torch.nn.Parameter]) -> float:
    return float(sum(float(p.detach().float().abs().sum().item()) for p in params))


def _named_trainable_digest(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, p in sorted((n, p) for n, p in module.named_parameters() if p.requires_grad):
        arr = p.detach().float().cpu().contiguous().numpy().tobytes()
        h.update(f"{name}|{tuple(p.shape)}|{p.dtype}|".encode("utf-8"))
        h.update(hashlib.sha256(arr).hexdigest().encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def verify_collective_trainable_update_and_agreement(
    module: nn.Module,
    trainable_params: list[torch.nn.Parameter],
    *,
    init_param_digest: str,
    world_size: int,
    ckpt_name: str,
) -> tuple[float, str]:
    """Collective check that all DDP ranks hold bit-identical trainable tensors AND actually updated from `init_param_digest`."""
    rank_fp = _trainable_fingerprint(trainable_params)
    rank_digest = _named_trainable_digest(module)
    local_exc: BaseException | None = None
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        gathered_digests: list[str] = [""] * world_size
        dist.all_gather_object(gathered_digests, rank_digest)
        if len(set(gathered_digests)) != 1:
            local_exc = RuntimeError(f"DDP rank parameter digest divergence at {ckpt_name}: {gathered_digests}")
    if local_exc is None and rank_digest == init_param_digest:
        local_exc = RuntimeError(f"No trainable weight change detected at {ckpt_name} (digest={rank_digest[:12]})!")
    _collective_abort_if_any_rank_failed(local_exc, context=f"param_check:{ckpt_name}")
    return rank_fp, rank_digest


def run_training(args: argparse.Namespace) -> None:
    validate_training_config(args)
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoTokenizer
    from halo.models.loopnull import LoopNullConfig, apply_loopnull_to_peft_model

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    if world_size > 1:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    is_main = rank == 0

    random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed + rank)

    out_dir = Path(args.output_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # Fail fast: verify gold_export_manifest.json + dataset BEFORE loading the 52 GB model
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = "<|endoftext|>"
    tok_sha = tokenizer_template_sha256(Path(args.model_path))

    train_ex, val_ex, ds_stats = load_verified_gold_dataset(
        Path(args.export_manifest),
        tokenizer,
        expected_tokenizer_sha256=tok_sha,
        max_seq_len=args.max_seq_len,
        val_fraction=args.val_fraction,
        seed=args.seed,
        world_size=world_size,
        mask_error_assistant_turns=args.mask_error_assistant_turns,
        mask_error_val_turns=args.mask_error_val_turns,
    )
    if is_main:
        print(f"Verified gold dataset loaded: {json.dumps(ds_stats)}", flush=True)
        (out_dir / "dataset_stats.json").write_text(json.dumps(ds_stats, indent=2) + "\n", encoding="utf-8")

    model, _ = _load_inkling_model(args.model_path, device, world_size=world_size)
    model.config.use_cache = False
    if args.gradient_checkpointing:
        # Prefer nonreentrant checkpointing when supported by the pinned build; fallback to reentrant if requested.
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": bool(args.use_reentrant_checkpointing)}
        )

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
    )
    peft_model = get_peft_model(model, lora_cfg)

    if args.loopnull_enabled:
        ln_cfg = LoopNullConfig(
            loopnull_enabled=True,
            loopnull_basis_path=args.loopnull_basis_path,
            loopnull_scale=args.loopnull_scale,
            loopnull_expected_sha256=args.loopnull_expected_sha256,
        )
        ln_cfg.validate()
        ln_summary = apply_loopnull_to_peft_model(peft_model, ln_cfg)
        if is_main:
            print(f"LoopNull applied: {json.dumps(ln_summary)}", flush=True)

    peft_model.to(device)
    wrapper = LoopNullSFTWrapper(peft_model, chunk_size=args.ce_chunk_size).to(device)
    expected_180_live_names = expected_inkling2_live_trainable_names()
    assert len(expected_180_live_names) == 180
    verify_expected_trainable_parameters(
        wrapper,
        expected_trainable_names=expected_180_live_names,
        require_fp32_replicated=True,
    )
    trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)

    fsdp2_info: dict[str, Any] = {"enabled": False}
    if args.fsdp2_shard_frozen_moe and world_size > 1:
        fsdp2_info = shard_frozen_moe_layers_fsdp2(
            wrapper,
            world_size=world_size,
            reshard_after_forward=True,
            expected_sharded_modules=args.expected_sharded_moe_blocks,
            expected_trainable_names=expected_180_live_names,
        )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if is_main:
        attn_used = getattr(getattr(model.config, "text_config", model.config), "_attn_implementation", "unknown")
        print(
            f"Loaded {type(model).__name__} | attn={attn_used} | trainable={n_trainable:,} "
            f"| world_size={world_size} | fsdp2_frozen_moe={json.dumps(fsdp2_info)}",
            flush=True,
        )

    # Wrap the ENTIRE loss-producing LoopNullSFTWrapper in DDP so every backward synchronizes cleanly!
    ddp_model: nn.Module = (
        DDP(wrapper, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)
        if world_size > 1
        else wrapper
    )
    # Astra Audit #41 P0 fix: capture baseline digest AFTER DDP broadcasts rank-0 weights to all ranks!
    init_param_digest = _named_trainable_digest(wrapper)

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )

    per_rank_per_epoch = len(train_ex) // world_size
    if per_rank_per_epoch <= 0:
        raise RuntimeError(f"Zero training rows per rank: train_rows={len(train_ex)}, world_size={world_size}")
    micro_per_opt = args.grad_accum
    steps_per_epoch = math.ceil(per_rank_per_epoch / micro_per_opt)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(round(total_steps * args.warmup_ratio)))

    val_eval_ex = select_stratified_val_subset(val_ex, args.max_val_examples, seed=args.seed)

    sync_val = bool(fsdp2_info.get("enabled", False))
    val0 = evaluate_val_split(wrapper, val_eval_ex, device, rank=rank, world_size=world_size, sync_forward_count=sync_val)
    if is_main:
        print(
            f"[Epoch 0 / Base] val_loss={val0['val_loss']:.4f} val_acc={100*val0['val_token_acc']:.2f}% "
            f"(val_examples={len(val_eval_ex)}/{len(val_ex)})",
            flush=True,
        )

    best_val_loss = float("inf")
    global_step = 0
    history: list[dict[str, Any]] = [{"epoch": 0, "step": 0, **val0}]
    expected_90_modules = {
        k.rsplit(".lora_A.weight", 1)[0]
        for k in expected_inkling2_lora_shapes(args.lora_r)
        if k.endswith(".lora_A.weight")
    }
    assert len(expected_90_modules) == 90, f"Expected 90 Inkling-2-Mini LoRA module paths, got {len(expected_90_modules)}"
    reload_probes, reload_probe_meta = build_reload_parity_probes(
        val_eval_ex,
        train_ex,
        device,
        max_probes=args.reload_num_probes,
        max_probe_tokens=args.reload_probe_tokens,
        seed=args.seed,
        return_metadata=True,
    )
    late_probes, late_probe_meta = build_full_prefix_late_probes(
        val_eval_ex,
        train_ex,
        device,
        max_probes=args.reload_late_probe_count,
        late_tokens=args.reload_late_probe_tokens,
    )
    if late_probe_meta:
        reload_probe_meta = list(reload_probe_meta) + list(late_probe_meta)

    from halo.models.loopnull import _base_model_identity

    def _gather_peak_gpu_gb() -> tuple[list[float], list[float]]:
        return gather_peak_gpu_gb_collective(device, world_size=world_size)

    def _eval_save_verify_checkpoint(*, ckpt_name: str, epoch_num: int, elapsed_sec: float) -> None:
        nonlocal best_val_loss
        rank_fp, rank_digest = verify_collective_trainable_update_and_agreement(
            wrapper,
            trainable_params,
            init_param_digest=init_param_digest,
            world_size=world_size,
            ckpt_name=ckpt_name,
        )

        val_m = evaluate_val_split(
            wrapper, val_eval_ex, device, rank=rank, world_size=world_size, sync_forward_count=sync_val
        )
        # Collective base identity check BEFORE rank-0 save (Audit #42 P0: catches rank-local disk errors before all_gather!)
        live_base_ident = verify_collective_base_model_identity(
            peft_model,
            world_size=world_size,
            ckpt_name=ckpt_name,
            identity_fn=_base_model_identity,
        )

        pre_alloc_gb, pre_resv_gb = _gather_peak_gpu_gb()
        ckpt_dir = out_dir / ckpt_name
        rec: dict[str, Any] = {}
        if is_main:
            rec = {
                "checkpoint": ckpt_name,
                "epoch": epoch_num,
                "step": global_step,
                "elapsed_seconds": round(elapsed_sec, 1),
                "param_fingerprint": rank_fp,
                "param_digest_sha256": rank_digest,
                "peak_gpu_gb": max(pre_alloc_gb),
                "peak_gpu_allocated_gb_by_rank": pre_alloc_gb,
                "peak_gpu_reserved_gb_by_rank": pre_resv_gb,
                "reload_probe_panel": reload_probe_meta,
                **val_m,
            }
            print(
                f"=== Checkpoint {ckpt_name} (ep={epoch_num}/{args.epochs}, step={global_step}/{total_steps}, {elapsed_sec:.1f}s) | "
                f"val_loss={val_m['val_loss']:.4f} val_acc={100*val_m['val_token_acc']:.2f}% "
                f"peak_alloc={pre_alloc_gb} peak_resv={pre_resv_gb} ===",
                flush=True,
            )

        def _do_save() -> dict[str, Any]:
            return save_and_verify_loopnull_checkpoint(
                peft_model,
                ckpt_dir,
                loopnull_enabled=args.loopnull_enabled,
                basis_path=args.loopnull_basis_path if args.loopnull_enabled else None,
                expected_sha256=args.loopnull_expected_sha256 if args.loopnull_enabled else None,
                expected_scale=args.loopnull_scale,
                expected_lora_r=args.lora_r,
                metadata=rec,
                precomputed_base_ident=live_base_ident,
            )

        _, best_val_loss = run_verified_checkpoint_commit(
            peft_model=peft_model,
            ckpt_dir=ckpt_dir,
            out_dir=out_dir,
            ckpt_name=ckpt_name,
            epoch_num=epoch_num,
            val_m=val_m,
            best_val_loss=best_val_loss,
            reload_probes=reload_probes,
            reload_probe_meta=reload_probe_meta,
            full_prefix_late_probes=late_probes,
            expected_lora_module_paths=expected_90_modules,
            per_layer_abs_tol=args.reload_per_layer_abs_tol,
            max_mean_kl_tol=args.reload_max_mean_kl_tol,
            max_mean_abs_tol=args.reload_max_mean_abs_tol,
            is_main=is_main,
            world_size=world_size,
            save_fn=_do_save,
            gather_peak_gpu_gb_fn=_gather_peak_gpu_gb,
            rec=rec,
            history=history,
        )

    for epoch in range(1, args.epochs + 1):
        rng = random.Random(args.seed + 1000 * epoch)
        perm = list(range(len(train_ex)))
        rng.shuffle(perm)
        usable = per_rank_per_epoch * world_size
        shard = [train_ex[i] for i in perm[rank:usable:world_size]]

        ddp_model.train()
        t_ep = time.perf_counter()

        for batch_start in range(0, len(shard), micro_per_opt):
            micro_batch = shard[batch_start : batch_start + micro_per_opt]
            optimizer.zero_grad(set_to_none=True)

            local_tok_total = sum(ex.n_assistant_tokens for ex in micro_batch)
            tok_tensor = torch.tensor([float(local_tok_total)], dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(tok_tensor, op=dist.ReduceOp.SUM)
            world_tok_total = max(1.0, float(tok_tensor.item()))
            loss_scale = float(world_size) / world_tok_total

            step_loss_sum = 0.0
            step_corr_sum = 0

            for m_idx, ex in enumerate(micro_batch):
                is_last_micro = m_idx == len(micro_batch) - 1
                sync_ctx = (
                    ddp_model.no_sync()
                    if (world_size > 1 and not is_last_micro)
                    else _nullcontext()
                )
                with sync_ctx:
                    input_ids = torch.tensor([ex.input_ids], dtype=torch.long, device=device)
                    attention_mask = torch.ones_like(input_ids)
                    labels = torch.tensor([ex.labels], dtype=torch.long, device=device)
                    # Call ddp_model(...) directly (NOT unwrapped!) so DDP reducers run on the final microbatch!
                    loss_sum, _, n_corr = ddp_model(input_ids, attention_mask, labels)
                    (loss_sum * loss_scale).backward()
                    step_loss_sum += float(loss_sum.item())
                    step_corr_sum += int(n_corr.item())

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm).item())
            if not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite grad_norm={grad_norm} at step {global_step + 1}")
            lr_now = _cosine_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now
            optimizer.step()
            global_step += 1

            red = torch.tensor([step_loss_sum, float(step_corr_sum)], dtype=torch.float64, device=device)
            if world_size > 1:
                dist.all_reduce(red, op=dist.ReduceOp.SUM)
            mean_loss = float(red[0].item()) / world_tok_total
            mean_acc = float(red[1].item()) / world_tok_total
            if is_main:
                try:
                    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0
                except Exception:
                    peak_gb = -1.0
                print(
                    f"[Ep {epoch}/{args.epochs} Step {global_step:03d}/{total_steps:03d}] "
                    f"loss={mean_loss:.4f} acc={100*mean_acc:.2f}% grad={grad_norm:.3f} lr={lr_now:.2e} "
                    f"toks={int(world_tok_total)} peak_gb={peak_gb:.2f}",
                    flush=True,
                )

            is_epoch_end_batch = (batch_start + micro_per_opt) >= len(shard)
            if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0) and not is_epoch_end_batch:
                _eval_save_verify_checkpoint(
                    ckpt_name=f"checkpoint-step{global_step}",
                    epoch_num=epoch,
                    elapsed_sec=time.perf_counter() - t_ep,
                )
                ddp_model.train()

        _eval_save_verify_checkpoint(
            ckpt_name=f"checkpoint-epoch{epoch}",
            epoch_num=epoch,
            elapsed_sec=time.perf_counter() - t_ep,
        )

    if global_step != total_steps:
        raise RuntimeError(f"Expected {total_steps} optimizer steps, executed {global_step}")

    if is_main:
        summary = {
            "timestamp_utc": datetime.now(UTC).isoformat(),
            "args": vars(args),
            "dataset_stats": ds_stats,
            "best_val_loss": best_val_loss,
            "total_steps": global_step,
            "history": history,
        }
        (out_dir / "sft_training_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"SFT training finished cleanly! Summary -> {out_dir / 'sft_training_summary.json'}", flush=True)

    if world_size > 1 and dist.is_initialized():
        dist.destroy_process_group()


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Astra Audit #14-hardened Stage-2 LoopNull-SFT trainer for Inkling-2-Mini.")
    p.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    p.add_argument("--export-manifest", required=True, help="Path to verified gold_export_manifest.json")
    p.add_argument("--output-dir", required=True)
    # Astra Audit #14 recommended first-candidate hyperparameters: r=16, alpha=32, dropout=0.0, lr=1e-4, 2 epochs
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.0)
    p.add_argument("--lora-target-modules", default=DEFAULT_LORA_TARGET_REGEX)
    p.add_argument("--loopnull-enabled", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--loopnull-basis-path", default=DEFAULT_LOOPNULL_BASIS)
    p.add_argument("--loopnull-expected-sha256", default=DEFAULT_LOOPNULL_SHA256)
    p.add_argument("--loopnull-scale", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lr", type=float, default=1.0e-4)
    p.add_argument("--warmup-ratio", type=float, default=0.10)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-seq-len", type=int, default=20480)
    p.add_argument("--val-fraction", type=float, default=0.10)
    p.add_argument("--ce-chunk-size", type=int, default=512)
    p.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--use-reentrant-checkpointing", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--fsdp2-shard-frozen-moe", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--expected-sharded-moe-blocks", type=int, default=24)
    p.add_argument("--save-every-steps", type=int, default=0)
    p.add_argument("--max-val-examples", type=int, default=0)
    p.add_argument("--reload-per-layer-abs-tol", type=float, default=2e-3)
    p.add_argument("--reload-max-mean-kl-tol", type=float, default=1e-1)
    p.add_argument("--reload-max-mean-abs-tol", type=float, default=3.5e-1)
    p.add_argument("--reload-num-probes", type=int, default=8)
    p.add_argument("--reload-probe-tokens", type=int, default=512)
    p.add_argument("--reload-late-probe-tokens", type=int, default=0)
    p.add_argument("--reload-late-probe-count", type=int, default=1)
    p.add_argument("--mask-error-assistant-turns", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--mask-error-val-turns", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
