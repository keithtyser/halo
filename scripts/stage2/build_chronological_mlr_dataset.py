#!/usr/bin/env python3
"""Build an Exact-Context Step-Aligned Chronological Maximum Likelihood Replay (MLR) dataset
(arXiv:2611.33102v2, Astra Audit #60) from Halo GRPO mlr_archive/ + verified Phase-2 anchors.

Guarantees:
1. Exact multi-branch commit-ledger join across committed_steps_rank{0,1}.jsonl (strict monotonic 1..max_step).
2. Explicit exclusion of WC-v5 flagged rollouts, reward_errors (e.g. WC API timeout), and error episodes.
3. Mode B (default): WC-clean, accepted submit_final tool receipt, reward > 0. Mode A: all WC-clean.
4. Failed tool-call assistant turns (joined by tool_call_id) and untrainable turns are masked from loss while
   preserving their history inside subsequent recovery turns' exact prompt_token_ids.
5. Exact-context prefix combining: merges consecutive eligible turns ONLY when
   prompt_{t+1}[:len(seg)] == seg and len(prompt_{t+1}) + len(comp_{t+1}) <= max_length (zero context drift).
6. Strict within-step greedy FIFO packing (NEVER cross-step BFD, NEVER shuffled).
7. Exact 90% replay / 5% Phase-2 Autofit / 5% Phase-2 Standalone global token-weighted loss scales per step,
   drawing anchors STRICTLY from the Phase-2 training split (zero overlap with held-out val split).
8. Rank-interleaved chronological layout: [r0_m0, r1_m0, ..., r0_m{G-1}, r1_m{G-1}] per step s=1..max_step,
   with 16-token zero-loss dummy padding packs only when a step has < G microbatches per rank.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_from_disk
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_loopnull_sft as tls

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.preprocessed.metadata import (
    PreprocessedDatasetMetadata,
    PreprocessingConfig,
    verify_preprocessed_dataset,
)
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.preprocessed.tokenization import resolve_label_eos_token_ids
from halo.data.sources.loading import load_datasets_auto
from halo.data.sources.paths import METADATA_FILE

IGNORE_INDEX = -100
AUTOFIT_TEACHER_TAG = "/home/keith/halo-scratch/models/Inkling-2-Mini-stage2b_expert_attn_lora_r16_ep1_fsdp2_mxfp8"
DUMMY_PACK_LEN = 16

GROUP_REPLAY = 0
GROUP_ANCHOR_AUTOFIT = 1
GROUP_ANCHOR_STANDALONE = 2
GROUP_DUMMY = 3


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_committed_rollouts(
    archive_dir: Path,
    *,
    max_step: int | None = None,
    world_size: int = 2,
) -> tuple[dict[int, list[dict[str, Any]]], dict[str, Any]]:
    """Join rank commit ledgers with branch rollout shards, verifying monotonic completeness across ranks."""
    committed_map: dict[tuple[str, int, int], int] = {}
    rank_steps: dict[int, set[int]] = {}
    ledger_hashes: dict[str, str] = {}

    for rank in range(world_size):
        lpath = archive_dir / f"committed_steps_rank{rank}.jsonl"
        if not lpath.is_file():
            raise FileNotFoundError(f"Missing commit ledger: {lpath}")
        ledger_hashes[lpath.name] = _sha256_file(lpath)
        seen_steps: list[int] = []
        for line in lpath.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            gstep = int(entry["committed_global_step"])
            if max_step is not None and gstep > max_step:
                continue
            seen_steps.append(gstep)
            lo, hi = entry["gen_seq_range"]
            branch_id = str(entry["branch_id"])
            for gseq in range(int(lo), int(hi) + 1):
                key = (branch_id, rank, gseq)
                if key in committed_map:
                    raise RuntimeError(f"Duplicate committed rollout key: {key}")
                committed_map[key] = gstep
        if not seen_steps:
            raise RuntimeError(f"No committed steps found in {lpath}")
        if seen_steps != sorted(seen_steps) or len(seen_steps) != len(set(seen_steps)):
            raise RuntimeError(f"Non-monotonic or duplicate committed_global_step in {lpath}")
        expected = list(range(1, seen_steps[-1] + 1))
        if seen_steps != expected:
            raise RuntimeError(f"Gap in committed_global_step for rank {rank}: expected 1..{seen_steps[-1]}")
        rank_steps[rank] = set(seen_steps)

    if len({frozenset(s) for s in rank_steps.values()}) != 1:
        raise RuntimeError(f"Rank commit ledgers disagree on committed steps: { {r: len(s) for r, s in rank_steps.items()} }")

    effective_max_step = max(rank_steps[0])
    if max_step is not None and effective_max_step < max_step:
        raise RuntimeError(f"Requested max_step={max_step} but archive only has {effective_max_step} committed steps")

    by_step: dict[int, list[dict[str, Any]]] = {s: [] for s in range(1, effective_max_step + 1)}
    shard_hashes: dict[str, str] = {}
    uncommitted_dropped = 0
    seen_rollout_keys: set[tuple[str, int, int]] = set()

    for shard_path in sorted(archive_dir.glob("rank*_branch*.jsonl")):
        shard_hashes[shard_path.name] = _sha256_file(shard_path)
        with shard_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                key = (str(row["branch_id"]), int(row["rank"]), int(row["generation_order"]))
                gstep = committed_map.get(key)
                if gstep is None:
                    uncommitted_dropped += 1
                    continue
                if key in seen_rollout_keys:
                    raise RuntimeError(f"Duplicate rollout record in shards for key={key}")
                seen_rollout_keys.add(key)
                row["_committed_global_step"] = gstep
                by_step[gstep].append(row)

    missing_keys = set(committed_map.keys()) - seen_rollout_keys
    if missing_keys:
        raise RuntimeError(f"Missing {len(missing_keys)} committed rollouts from shards (sample: {next(iter(missing_keys))})")

    for s in by_step:
        by_step[s].sort(
            key=lambda r: (
                int(r["rank"]),
                int(r.get("slot_in_batch", 0)),
                int(r["generation_order"]),
            )
        )

    provenance = {
        "effective_max_step": effective_max_step,
        "total_committed_rollouts": len(seen_rollout_keys),
        "uncommitted_dropped": uncommitted_dropped,
        "ledger_hashes": ledger_hashes,
        "shard_hashes": shard_hashes,
    }
    return by_step, provenance


def is_wc_clean_and_scored(row: dict[str, Any]) -> tuple[bool, str]:
    """Explicit judge & error check (never trust `valid` alone)."""
    if row.get("error"):
        return False, "episode_error"
    if row.get("reward_errors"):
        return False, "reward_errors"
    rd = row.get("reward_details") or {}
    rc = row.get("reward_components") or {}
    has_receipt = (isinstance(rd, dict) and "scientific_integrity" in rd) or (
        isinstance(rc, dict) and "reward/scientific_integrity" in rc
    )
    if not has_receipt:
        return False, "wc_missing_receipt"
    if isinstance(rd, dict) and any("flagged" in str(v).lower() for v in rd.values()):
        return False, "wc_flagged"
    return True, "ok"


def has_accepted_submission(row: dict[str, Any]) -> bool:
    """Verify explicit validated terminal submit_final tool receipt."""
    for m in row.get("messages") or []:
        if m.get("role") == "tool" and m.get("name") == "submit_final":
            if not m.get("tool_failed") and "validated" in str(m.get("content") or "").lower():
                return True
    return False


def select_episode(row: dict[str, Any], *, mode: str) -> tuple[bool, str]:
    clean, reason = is_wc_clean_and_scored(row)
    if not clean:
        return False, reason
    if mode == "A":
        return True, "selected_A"
    if mode in ("B", "elite"):
        if not has_accepted_submission(row):
            return False, "no_accepted_submission"
        if float(row.get("reward") or 0.0) <= 0.0:
            return False, "non_positive_reward"
        return True, "selected_B"
    raise ValueError(f"Unsupported mode={mode!r}; expected 'A', 'B', or 'elite'")


def select_step_episodes(step_rows: list[dict[str, Any]], *, mode: str) -> tuple[list[dict[str, Any]], Counter]:
    """Select episodes for a single source RL step.

    Mode 'elite' (Astra Audit #61): WC-clean + accepted submission +
    [(advantage > 0 and reward >= 0.70) OR (top-2 by reward within source step and reward >= 0.65)].
    """
    reasons: Counter = Counter()
    if mode != "elite":
        kept = []
        for r in step_rows:
            ok, reason = select_episode(r, mode=mode)
            reasons[reason] += 1
            if ok:
                kept.append(r)
        return kept, reasons

    # First screen WC-clean + accepted submit + reward > 0
    b_candidates: list[tuple[int, dict[str, Any]]] = []
    for idx, r in enumerate(step_rows):
        ok, reason = select_episode(r, mode="B")
        if not ok:
            reasons[reason] += 1
        else:
            b_candidates.append((idx, r))

    # Determine top-2 indices by reward within the source step (stable deterministic tie-break by idx)
    ranked = sorted(b_candidates, key=lambda pair: (-float(pair[1].get("reward") or 0.0), pair[0]))
    top2_idxs = {pair[0] for pair in ranked[:2]}

    kept = []
    for idx, r in b_candidates:
        rew = float(r.get("reward") or 0.0)
        adv = float(r.get("advantage") or 0.0)
        if (adv > 0.0 and rew >= 0.70) or (idx in top2_idxs and rew >= 0.65):
            reasons["selected_elite"] += 1
            kept.append(r)
        else:
            reasons["dropped_below_elite"] += 1
    return kept, reasons


def is_early_write_and_verify_gold(row: dict[str, Any], max_turn: int = 6) -> bool:
    """True iff a verified standalone gold writes submission.csv and validates/reads it back by turn <= max_turn."""
    msgs = row.get("messages") or []
    failed_tc_ids = {
        m.get("tool_call_id")
        for m in msgs
        if m.get("role") == "tool" and (bool(m.get("tool_failed")) or int(m.get("exit_code", 0) or 0) != 0)
    }
    asst_turn = 0
    wrote_early = False
    verified_early = False
    for m in msgs:
        if m.get("role") != "assistant":
            continue
        asst_turn += 1
        if asst_turn > max_turn:
            break
        tcs = m.get("tool_calls") or []
        tc_ids = [tc.get("id") for tc in tcs if isinstance(tc, dict) and tc.get("id")]
        if any(tid in failed_tc_ids for tid in tc_ids):
            continue
        txt = json.dumps(tcs)
        if "submission.csv" in txt and ("to_csv" in txt or "write_script" in txt):
            wrote_early = True
            if any(k in txt for k in ["read_csv('submission.csv')", 'read_csv("submission.csv")', "isna", "isnull", "isfinite", "shape", "equals"]):
                verified_early = True
        elif wrote_early and "submission.csv" in txt and "read_csv" in txt:
            verified_early = True
    return wrote_early and verified_early


@dataclass
class TokenSegment:
    input_ids: list[int]
    labels: list[int]
    n_supervised_shifted: int
    n_turns_merged: int


def count_shifted_targets(labels: list[int]) -> int:
    """Count positions predicted by causal shifted CE: labels[1:] != IGNORE_INDEX."""
    return sum(1 for y in labels[1:] if y != IGNORE_INDEX)


def extract_exact_context_segments(
    row: dict[str, Any],
    *,
    max_length: int = 32768,
    mask_failed_tool_turns: bool = True,
    mask_untrainable_turns: bool = True,
) -> tuple[list[TokenSegment], dict[str, int]]:
    """Build exact-context causal token segments from archived per-turn prompt_token_ids + token_ids.

    Combines adjacent eligible turns ONLY when prompt_{t+1}[:len(seg)] == seg and total len <= max_length,
    guaranteeing bit-for-bit identical causal left-context for every supervised target token.
    """
    msgs = row.get("messages") or []
    failed_tc_ids: set[str] = set()
    for m in msgs:
        if m.get("role") == "tool" and bool(m.get("tool_failed")) and m.get("tool_call_id"):
            failed_tc_ids.add(str(m["tool_call_id"]))

    stats = {
        "total_asst_turns": 0,
        "masked_untrainable": 0,
        "masked_tool_failed": 0,
        "dropped_missing_tokens": 0,
        "dropped_over_max_length": 0,
        "eligible_turns": 0,
        "prefix_merges": 0,
        "segments_emitted": 0,
    }

    segments: list[TokenSegment] = []
    cur_ids: list[int] | None = None
    cur_labels: list[int] | None = None
    cur_turns = 0

    def _flush() -> None:
        nonlocal cur_ids, cur_labels, cur_turns
        if cur_ids is not None and cur_labels is not None:
            n_sup = count_shifted_targets(cur_labels)
            if n_sup > 0:
                segments.append(
                    TokenSegment(
                        input_ids=cur_ids,
                        labels=cur_labels,
                        n_supervised_shifted=n_sup,
                        n_turns_merged=cur_turns,
                    )
                )
                stats["segments_emitted"] += 1
        cur_ids = None
        cur_labels = None
        cur_turns = 0

    for idx, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        stats["total_asst_turns"] += 1

        if mask_untrainable_turns and bool(m.get("untrainable")):
            stats["masked_untrainable"] += 1
            continue

        if mask_failed_tool_turns:
            tcs = m.get("tool_calls") or []
            tc_ids = [str(tc["id"]) for tc in tcs if isinstance(tc, dict) and tc.get("id")]
            failed = any(tid in failed_tc_ids for tid in tc_ids)
            if (
                not failed
                and not tc_ids
                and idx + 1 < len(msgs)
                and msgs[idx + 1].get("role") == "tool"
                and bool(msgs[idx + 1].get("tool_failed"))
            ):
                failed = True
            if failed:
                stats["masked_tool_failed"] += 1
                continue

        prompt_ids = m.get("prompt_token_ids") or []
        comp_ids = m.get("token_ids") or []
        if not prompt_ids or not comp_ids:
            stats["dropped_missing_tokens"] += 1
            continue

        total_len = len(prompt_ids) + len(comp_ids)
        if total_len > max_length:
            stats["dropped_over_max_length"] += 1
            continue

        p = [int(x) for x in prompt_ids]
        c = [int(x) for x in comp_ids]
        stats["eligible_turns"] += 1

        if (
            cur_ids is not None
            and cur_labels is not None
            and len(p) >= len(cur_ids)
            and p[: len(cur_ids)] == cur_ids
            and total_len <= max_length
        ):
            gap = len(p) - len(cur_ids)
            cur_ids = p + c
            cur_labels = cur_labels + ([IGNORE_INDEX] * gap) + c
            cur_turns += 1
            stats["prefix_merges"] += 1
        else:
            _flush()
            cur_ids = p + c
            cur_labels = ([IGNORE_INDEX] * len(p)) + c
            cur_turns = 1

    _flush()
    return segments, stats


def fifo_pack_segments(segments: list[TokenSegment], *, max_length: int = 32768) -> list[dict[str, Any]]:
    """Greedy sequential FIFO packing strictly preserving segment order, with exact seq_lengths boundaries."""
    packs: list[dict[str, Any]] = []
    cur_ids: list[int] = []
    cur_labels: list[int] = []
    cur_seq_lengths: list[int] = []
    cur_sup = 0

    def _emit() -> None:
        nonlocal cur_ids, cur_labels, cur_seq_lengths, cur_sup
        if cur_ids:
            # Verify DataCollatorWithPacking document-boundary invariant: first token of every doc has label -100
            offset = 0
            for L in cur_seq_lengths:
                assert cur_labels[offset] == IGNORE_INDEX, (
                    f"Document boundary at offset={offset} has non-ignored first label {cur_labels[offset]}"
                )
                offset += L
            assert offset == len(cur_ids) == len(cur_labels)
            assert count_shifted_targets(cur_labels) == cur_sup
            packs.append(
                {
                    "input_ids": cur_ids,
                    "labels": cur_labels,
                    "seq_lengths": cur_seq_lengths,
                    "n_supervised": cur_sup,
                }
            )
        cur_ids = []
        cur_labels = []
        cur_seq_lengths = []
        cur_sup = 0

    for seg in segments:
        L = len(seg.input_ids)
        if L > max_length:
            raise ValueError(f"Segment len {L} exceeds max_length {max_length}")
        if cur_ids and len(cur_ids) + L > max_length:
            _emit()
        # Defensive: ensure first token of every packed doc is IGNORE_INDEX so shifted CE never crosses docs
        seg_labels = list(seg.labels)
        seg_labels[0] = IGNORE_INDEX
        cur_ids.extend(seg.input_ids)
        cur_labels.extend(seg_labels)
        cur_seq_lengths.append(L)
        cur_sup += count_shifted_targets(seg_labels)

    _emit()
    return packs


def make_dummy_pack(pad_token_id: int) -> dict[str, Any]:
    return {
        "input_ids": [int(pad_token_id)] * DUMMY_PACK_LEN,
        "labels": [IGNORE_INDEX] * DUMMY_PACK_LEN,
        "seq_lengths": [DUMMY_PACK_LEN],
        "n_supervised": 0,
    }


def build_step_aligned_rows(
    step_replay_packs: dict[int, list[dict[str, Any]]],
    autofit_anchors: list[TokenSegment],
    standalone_anchors: list[TokenSegment],
    *,
    pad_token_id: int,
    world_size: int = 2,
    replay_weight: float = 0.90,
    autofit_weight: float = 0.05,
    standalone_weight: float = 0.05,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Construct rank-interleaved chronological rows with exact step-boundary alignment and exact loss weights."""
    if world_size != 2:
        raise ValueError(f"build_step_aligned_rows currently expects world_size=2, got {world_size}")
    if abs((replay_weight + autofit_weight + standalone_weight) - 1.0) > 1e-9:
        raise ValueError("Loss weights must sum to 1.0")

    source_steps = sorted(s for s, packs in step_replay_packs.items() if packs)
    if not source_steps:
        raise RuntimeError("No non-empty replay steps found!")
    steps = source_steps

    use_anchors = (autofit_weight > 0.0 or standalone_weight > 0.0)
    if autofit_weight > 0.0 and not autofit_anchors:
        raise RuntimeError("autofit_weight > 0 but no autofit anchors provided")
    if standalone_weight > 0.0 and not standalone_anchors:
        raise RuntimeError("standalone_weight > 0 but no standalone anchors provided")

    # Deterministic shuffled anchor cycles (train split ONLY)
    rng = random.Random(seed)
    af_pool = list(autofit_anchors)
    sa_pool = list(standalone_anchors)
    rng.shuffle(af_pool)
    rng.shuffle(sa_pool)

    # Determine fixed microbatches per rank G across all steps so HF Trainer grad_accum = G matches step boundaries 1:1
    max_replay_packs = max(len(step_replay_packs[s]) for s in steps)
    replay_micros_per_rank = (max_replay_packs + world_size - 1) // world_size
    anchor_micros_per_rank = 1 if use_anchors else 0
    grad_accum_steps = replay_micros_per_rank + anchor_micros_per_rank

    rows: list[dict[str, Any]] = []
    total_replay_sup = 0
    total_af_sup = 0
    total_sa_sup = 0
    total_dummy_packs = 0
    total_real_packs = 0
    per_step_meta: list[dict[str, Any]] = []

    for idx, s in enumerate(steps):
        rpacks = step_replay_packs[s]
        if not rpacks:
            raise RuntimeError(f"Step {s} has 0 replay packs; cannot compute replay loss")
        t_rep = sum(int(p["n_supervised"]) for p in rpacks)
        if t_rep <= 0:
            raise RuntimeError(f"Step {s} has 0 supervised replay tokens")
        total_replay_sup += t_rep

        # Assign replay packs alternating across ranks (balanced load!)
        rank_slots: list[list[tuple[dict[str, Any], int, float]]] = [[] for _ in range(world_size)]
        rep_scale = replay_weight / float(t_rep)
        for pi, pack in enumerate(rpacks):
            rank_slots[pi % world_size].append((pack, GROUP_REPLAY, rep_scale))
            total_real_packs += 1

        # Pad replay slots to replay_micros_per_rank with tiny zero-loss dummy packs
        for r in range(world_size):
            while len(rank_slots[r]) < replay_micros_per_rank:
                rank_slots[r].append((make_dummy_pack(pad_token_id), GROUP_DUMMY, 0.0))
                total_dummy_packs += 1

        t_af = 0
        t_sa = 0
        if use_anchors:
            # Rank 0 gets 1 Autofit anchor pack; Rank 1 gets 1 Standalone anchor pack
            if autofit_weight > 0.0:
                af_seg = af_pool[idx % len(af_pool)]
                af_pack = fifo_pack_segments([af_seg], max_length=max(32768, len(af_seg.input_ids)))[0]
                t_af = int(af_pack["n_supervised"])
                assert t_af > 0
                total_af_sup += t_af
                rank_slots[0].append((af_pack, GROUP_ANCHOR_AUTOFIT, autofit_weight / float(t_af)))
                total_real_packs += 1
            else:
                rank_slots[0].append((make_dummy_pack(pad_token_id), GROUP_DUMMY, 0.0))
                total_dummy_packs += 1

            if standalone_weight > 0.0:
                sa_seg = sa_pool[idx % len(sa_pool)]
                sa_pack = fifo_pack_segments([sa_seg], max_length=max(32768, len(sa_seg.input_ids)))[0]
                t_sa = int(sa_pack["n_supervised"])
                assert t_sa > 0
                total_sa_sup += t_sa
                rank_slots[1].append((sa_pack, GROUP_ANCHOR_STANDALONE, standalone_weight / float(t_sa)))
                total_real_packs += 1
            else:
                rank_slots[1].append((make_dummy_pack(pad_token_id), GROUP_DUMMY, 0.0))
                total_dummy_packs += 1

        # Verify exact weight sums for step s
        sum_rep_w = sum(p["n_supervised"] * sc for r in range(world_size) for p, g, sc in rank_slots[r] if g == GROUP_REPLAY)
        sum_af_w = sum(p["n_supervised"] * sc for r in range(world_size) for p, g, sc in rank_slots[r] if g == GROUP_ANCHOR_AUTOFIT)
        sum_sa_w = sum(p["n_supervised"] * sc for r in range(world_size) for p, g, sc in rank_slots[r] if g == GROUP_ANCHOR_STANDALONE)
        assert abs(sum_rep_w - replay_weight) < 1e-9, f"Step {s} replay weight sum {sum_rep_w} != {replay_weight}"
        assert abs(sum_af_w - autofit_weight) < 1e-9, f"Step {s} autofit weight sum {sum_af_w} != {autofit_weight}"
        assert abs(sum_sa_w - standalone_weight) < 1e-9, f"Step {s} standalone weight sum {sum_sa_w} != {standalone_weight}"

        opt_step = idx + 1  # Contiguous 1..M optimizer step index preserving strict chronological source_step order
        # Emit in rank-interleaved order: micro 0 [r0, r1], micro 1 [r0, r1], ..., micro G-1 [r0, r1]
        for m_idx in range(grad_accum_steps):
            for r in range(world_size):
                pack, grp, scale = rank_slots[r][m_idx]
                rows.append(
                    {
                        "input_ids": pack["input_ids"],
                        "labels": pack["labels"],
                        "seq_lengths": pack["seq_lengths"],
                        "mlr_step": int(opt_step),
                        "mlr_source_step": int(s),
                        "mlr_rank": int(r),
                        "mlr_micro": int(m_idx),
                        "mlr_group": int(grp),
                        "mlr_loss_scale": float(scale),
                    }
                )

        per_step_meta.append(
            {
                "opt_step": opt_step,
                "source_step": s,
                "replay_packs": len(rpacks),
                "replay_sup_tokens": t_rep,
                "autofit_sup_tokens": t_af,
                "standalone_sup_tokens": t_sa,
            }
        )

    assert len(rows) == len(steps) * world_size * grad_accum_steps
    summary = {
        "num_steps": len(steps),
        "world_size": world_size,
        "grad_accum_steps": grad_accum_steps,
        "total_rows": len(rows),
        "total_real_packs": total_real_packs,
        "total_dummy_packs": total_dummy_packs,
        "total_replay_sup_tokens": total_replay_sup,
        "total_autofit_sup_tokens": total_af_sup,
        "total_standalone_sup_tokens": total_sa_sup,
        "replay_weight": replay_weight,
        "autofit_weight": autofit_weight,
        "standalone_weight": standalone_weight,
        "per_step_preview": per_step_meta[:3] + per_step_meta[-3:],
    }
    return rows, summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--archive-dir",
        default="/home/keith/halo-scratch/checkpoints/stage2_round2_local_tailrl_wcv5_192/mlr_archive",
    )
    ap.add_argument(
        "--phase2-manifest",
        default="/home/keith/halo-scratch/sft_gold/phase2_champion_option_b_wcv4_pinned/gold_export_manifest.json",
    )
    ap.add_argument(
        "--phase2-val-packed-dir",
        default="/home/keith/halo-scratch/sft_gold/phase2_champion_option_b_wcv4_32k_packed",
    )
    ap.add_argument("--model-path", default="/home/keith/halo-scratch/models/Inkling-2-Mini")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--mode", choices=["A", "B", "elite"], default="B")
    ap.add_argument("--early-file-standalone-anchors", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--max-step", type=int, default=128)
    ap.add_argument("--max-length", type=int, default=32768)
    ap.add_argument("--world-size", type=int, default=2)
    ap.add_argument("--replay-weight", type=float, default=0.90)
    ap.add_argument("--autofit-weight", type=float, default=0.05)
    ap.add_argument("--standalone-weight", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    archive_dir = Path(args.archive_dir).resolve()
    model_path = Path(args.model_path).resolve()
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), trust_remote_code=True)
    tokenizer.pad_token = "<|endoftext|>"
    pad_token_id = int(tokenizer.pad_token_id)

    print(f"[MLR] Loading committed rollouts from {archive_dir} (mode={args.mode}, max_step={args.max_step})...")
    by_step, provenance = load_committed_rollouts(archive_dir, max_step=args.max_step, world_size=args.world_size)
    print(f"[MLR] Loaded {provenance['total_committed_rollouts']} committed rollouts across {provenance['effective_max_step']} steps (uncommitted dropped={provenance['uncommitted_dropped']})")

    selection_reasons = Counter()
    agg_turn_stats = Counter()
    step_replay_packs: dict[int, list[dict[str, Any]]] = {}
    selected_episodes = 0
    selected_tasks: set[str] = set()
    total_input_positions = 0
    total_sup_targets = 0

    skipped_empty_steps = []
    for s in sorted(by_step.keys()):
        kept_rows, step_reasons = select_step_episodes(by_step[s], mode=args.mode)
        selection_reasons.update(step_reasons)
        step_segs: list[TokenSegment] = []
        for row in kept_rows:
            selected_episodes += 1
            if row.get("ml_task_id"):
                selected_tasks.add(str(row["ml_task_id"]))
            segs, tstats = extract_exact_context_segments(row, max_length=args.max_length)
            agg_turn_stats.update(tstats)
            step_segs.extend(segs)
            for seg in segs:
                total_input_positions += len(seg.input_ids)
                total_sup_targets += seg.n_supervised_shifted
        if step_segs:
            step_replay_packs[s] = fifo_pack_segments(step_segs, max_length=args.max_length)
        else:
            skipped_empty_steps.append(s)
    if skipped_empty_steps:
        print(f"[MLR] Skipped {len(skipped_empty_steps)} empty source steps (reindexing {len(step_replay_packs)} chronological updates)")

    print(f"[MLR] Selection reasons: {dict(selection_reasons)}")
    print(f"[MLR] Selected {selected_episodes} episodes covering {len(selected_tasks)}/{provenance['effective_max_step']} tasks")
    print(f"[MLR] Turn stats: {dict(agg_turn_stats)}")
    print(f"[MLR] Exact-context replay: {total_input_positions:,d} input positions, {total_sup_targets:,d} supervised shifted targets")

    # Load verified Phase-2 train-split anchors (STRICTLY disjoint from Phase-2 val split!)
    autofit_anchors: list[TokenSegment] = []
    standalone_anchors: list[TokenSegment] = []
    anchor_val_task_ids: set[str] = set()
    anchor_train_task_ids: set[str] = set()
    if args.autofit_weight > 0.0 or args.standalone_weight > 0.0:
        tok_sha = tls.tokenizer_template_sha256(model_path)
        train_exs, val_exs, ds_stats = tls.load_verified_gold_dataset(
            Path(args.phase2_manifest).resolve(),
            tokenizer,
            expected_tokenizer_sha256=tok_sha,
            max_seq_len=args.max_length,
            val_fraction=0.05,
            seed=42,  # MUST match Phase-2 Champion SFT exact split seed!
            world_size=args.world_size,
            mask_error_assistant_turns=True,
            mask_error_val_turns=False,
        )
        anchor_train_task_ids = {ex.task_id for ex in train_exs}
        anchor_val_task_ids = {ex.task_id for ex in val_exs}
        overlap = anchor_train_task_ids & anchor_val_task_ids
        if overlap:
            raise RuntimeError(f"Anchor train/val overlap detected: {len(overlap)} tasks!")
        early_file_keys: set[tuple[str, int]] | None = None
        if args.early_file_standalone_anchors:
            m_path = Path(args.phase2_manifest).resolve()
            m_meta = json.loads(m_path.read_text(encoding="utf-8"))
            gold_file = m_path.parent / m_meta["gold_jsonl_file"]
            early_file_keys = set()
            with gold_file.open("r", encoding="utf-8") as gfh:
                for gline in gfh:
                    if not gline.strip():
                        continue
                    grow = json.loads(gline)
                    if grow.get("teacher_model") != AUTOFIT_TEACHER_TAG and is_early_write_and_verify_gold(grow, max_turn=6):
                        early_file_keys.add((str(grow["task_id"]), int(grow["seed"])))
            print(f"[MLR] Early-file (<=Turn 6 write+verify) standalone gold filter matched {len(early_file_keys)} verified rows")

        for ex in train_exs:
            lbls = list(ex.labels)
            lbls[0] = IGNORE_INDEX
            seg = TokenSegment(
                input_ids=list(ex.input_ids),
                labels=lbls,
                n_supervised_shifted=count_shifted_targets(lbls),
                n_turns_merged=1,
            )
            if ex.teacher_model == AUTOFIT_TEACHER_TAG:
                autofit_anchors.append(seg)
            else:
                if early_file_keys is None or (str(ex.task_id), int(ex.seed)) in early_file_keys:
                    standalone_anchors.append(seg)
        print(
            f"[MLR] Loaded verified Phase-2 train-split anchors (0/{len(anchor_val_task_ids)} val overlap): "
            f"autofit={len(autofit_anchors)}, standalone={len(standalone_anchors)}"
        )

    train_rows, layout_summary = build_step_aligned_rows(
        step_replay_packs,
        autofit_anchors,
        standalone_anchors,
        pad_token_id=pad_token_id,
        world_size=args.world_size,
        replay_weight=args.replay_weight,
        autofit_weight=args.autofit_weight,
        standalone_weight=args.standalone_weight,
        seed=args.seed,
    )
    print(
        f"[MLR] Step-aligned layout: {layout_summary['num_steps']} steps x 2 ranks x "
        f"grad_accum={layout_summary['grad_accum_steps']} = {layout_summary['total_rows']} rows "
        f"(real_packs={layout_summary['total_real_packs']}, dummy_packs={layout_summary['total_dummy_packs']})"
    )

    train_ds = Dataset.from_dict(
        {
            "input_ids": [r["input_ids"] for r in train_rows],
            "labels": [r["labels"] for r in train_rows],
            "seq_lengths": [r["seq_lengths"] for r in train_rows],
            "mlr_step": [r["mlr_step"] for r in train_rows],
            "mlr_rank": [r["mlr_rank"] for r in train_rows],
            "mlr_micro": [r["mlr_micro"] for r in train_rows],
            "mlr_group": [r["mlr_group"] for r in train_rows],
            "mlr_loss_scale": [r["mlr_loss_scale"] for r in train_rows],
        }
    )

    # Reuse exact 93 Phase-2 held-out validation packs for apple-to-apple Step 0 / 64 / 128 eval parity!
    p2_val_ds = load_from_disk(args.phase2_val_packed_dir)["test"]
    print(f"[MLR] Attached exact Phase-2 held-out validation split: {len(p2_val_ds)} packs")

    out_dir = Path(args.output_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = PreprocessingConfig(
        model_name_or_path=str(model_path),
        pad_token="<|endoftext|>",
        mode="chat",
        max_length=args.max_length,
        pack_sequences=True,
        packing_strategy="bfd",
        train_on_completions_only=True,
        assistant_message_template="<|message_model|>",
        num_shards=1,
        is_vlm=False,
    )
    eos_token_ids = resolve_label_eos_token_ids(cfg, tokenizer)
    metadata = PreprocessedDatasetMetadata(
        model_name=str(model_path),
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=tokenizer.chat_template,
        eos_token_ids=sorted(eos_token_ids),
        final_turn_closer_ids=resolve_final_turn_closers(tokenizer, eos_token_ids, template_owner=tokenizer),
        max_length=args.max_length,
        packed=True,
        packing_strategy="bfd",
        train_on_completions_only=True,
        is_vlm=False,
        has_pixel_values=False,
        num_shards=1,
        total_train_examples=len(train_ds),
        total_test_examples=len(p2_val_ds),
        config=asdict(cfg),
    )

    dd = DatasetDict({"train": train_ds, "test": p2_val_ds})
    dd.save_to_disk(str(out_dir))
    write_stamped_sidecar(str(out_dir / METADATA_FILE), metadata)

    full_summary = {
        "mode": args.mode,
        "archive_dir": str(archive_dir),
        "phase2_manifest": str(args.phase2_manifest),
        "provenance": provenance,
        "selection_reasons": dict(selection_reasons),
        "selected_episodes": selected_episodes,
        "selected_unique_tasks": len(selected_tasks),
        "turn_stats": dict(agg_turn_stats),
        "exact_context_input_positions": total_input_positions,
        "exact_context_supervised_targets": total_sup_targets,
        "anchor_autofit_pool": len(autofit_anchors),
        "anchor_standalone_pool": len(standalone_anchors),
        "anchor_val_disjoint_verified": True,
        "layout": layout_summary,
    }
    (out_dir / "mlr_build_summary.json").write_text(json.dumps(full_summary, indent=2), encoding="utf-8")

    # Verify Halo preprocessed metadata compatibility
    ds_loaded, is_pre = load_datasets_auto(str(out_dir), test_size=None, dataset_ratio=None)
    assert is_pre is True
    verify_preprocessed_dataset(
        metadata,
        required_max_length=args.max_length,
        required_model=str(model_path),
        required_train_on_completions_only=True,
        required_packing=True,
        run_processing_class=tokenizer,
        required_eos_token_ids=frozenset(eos_token_ids),
    )
    assert len(ds_loaded["train"]) == len(train_ds) and len(ds_loaded["test"]) == len(p2_val_ds)
    print(f"[MLR] SUCCESS! Saved & verified step-aligned chronological MLR dataset at {out_dir}")


if __name__ == "__main__":
    main()
