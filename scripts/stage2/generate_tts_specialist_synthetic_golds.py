#!/usr/bin/env python3
"""Local $0 Synthetic Elite Trajectory Generator for Dual-Mode Champion Post-Training.

Generates 100% synthetic (ZERO real-20 / ZERO blind-31 / ZERO OpenML) Tier-2/3 tabular ML trajectories
using MLR-Elite MXFP8 across 2x local Blackwell GPUs with live White Circle v5 verification:

  Mode A (`standalone_12t`, 50%):
    - max_turns=12, timeout=35s, NO shared_folds.csv (exact match to strict 1x12t leaderboard).
    - Uses diverse specialist hints during synthetic exploration (`diverse_sklearn`, `small_n_kernel_nn`,
      `catboost_shift`, `fe_gbdt`, `multifam_stack`, `temporal_refit_reg`).
    - Saves `messages` with the hint stripped to clean bare `problem.md` (context distillation!) so
      SFT internalizes diverse sklearn + GBDT + Pipeline anti-leakage + temporal refit directly into weights.

  Mode B (`tts_shared_20t`, 50%):
    - max_turns=20, timeout=45s, WITH `data/shared_folds.csv` + `oof_predictions.csv` (+ `oof_probs.csv`).
    - Keeps exact specialist + shared_folds prompt in saved SFT messages to eliminate 24t timeouts and
      WC-v5 preprocessing leaks directly in weights.

Ruthless 5-gate admission to `elite_clean_golds.jsonl`:
  1. valid_submission == 1.0 AND ml_used_submit_tool == True
  2. skill_reward >= args.min_skill (default 0.85)
  3. Live White Circle v5 scored == True AND flagged == False
  4. normalized_cv_test_gap is None or <= args.max_cv_gap (default 0.25)
  5. For tts_shared_20t: aligned oof_predictions.csv verified valid
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import math
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from halo.entrypoints.eval_contract import load_training_contract
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import describe_exception
from halo.environments.rollouts.eval_runner import resolve_eval_extra_body, run_episode, serialize_trajectory
from halo.environments.tasks.ml_scientist.env import MLScientistEnvironment, build_ml_scientist_system_prompt
from halo.inference.openai_client import build_openai_client

# Reuse exact shared-fold & OOF parsers from eval_pure_inkling_tts.py
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_pure_inkling_tts import (
    BRANCH_PERSONAS,
    WC_V5_ENV_ID,
    WC_V5_POLICIES,
    _parse_aligned_oof,
    build_branch_prefix,
    build_shared_folds,
)

# Weight diverse non-GBDT / kernel / shift-robust personas higher to fix MLR-Elite's GBDT over-specialization
PERSONA_SCHEDULE = [2, 4, 1, 5, 3, 0, 2, 4, 5, 1]


def infer_synth_split_meta(train_df: pd.DataFrame, spec: Any) -> dict[str, Any]:
    """Infer exact train-only time_col / group_col for synthetic CompetitionSpec."""
    challenges = set(getattr(spec, "challenges", []) or [])
    cols = list(train_df.columns)
    time_col = None
    group_col = None
    if "temporal_shift" in challenges:
        for c in cols:
            if c.endswith("_date") or c in ("date", "timestamp", "time_index"):
                time_col = c
                break
    elif "group_shift" in challenges:
        for c in cols:
            if c != spec.id_col and c != spec.target_col and c.endswith("_id"):
                group_col = c
                break
    return {
        "time_col": time_col,
        "group_col": group_col,
        "task_type": getattr(spec, "task_type", "binary"),
    }


def build_standalone_12t_hint(spec: Any, branch_idx: int) -> str:
    _, persona = BRANCH_PERSONAS[branch_idx % len(BRANCH_PERSONAS)]
    return (
        f"{persona}\n\n"
        f"DISCIPLINE (12-TURN STANDALONE):\n"
        f"- Fit EVERY imputer, scaler, QuantileTransformer, OneHotEncoder, PCA, frequency/target encoder STRICTLY inside "
        f"each CV training fold (use sklearn Pipeline or fit on X_tr only; NEVER fit on full train or concat(train,test)).\n"
        f"- Match CV split to data shift (chronological forward split for temporal, GroupKFold for disjoint entities, "
        f"StratifiedKFold for imbalanced classification); refit winning temporal pipeline on 100% of train.csv for submission.csv.\n"
        f"- Write your first verified submission.csv by Turn 4-5, iterate on genuinely diverse families through Turn 10-11, "
        f"verify submission.csv range/alignment, and call submit_final before Turn 12."
    )


class DualModeSynthEnv(MLScientistEnvironment):
    """Supports both `standalone_12t` (no shared_folds) and `tts_shared_20t` (with shared_folds.csv)."""

    def __init__(self, *args: Any, mode: str, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.mode = mode
        self.captured_meta: dict[str, dict[str, Any]] = {}
        self._state_key_to_run_id: dict[str, str] = {}

    def _prepare_episode_sync(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None,
    ) -> Trajectory:
        raw_ctx = dict(context or {})
        spec = self._resolve_competition_spec(prompt if isinstance(prompt, str) else "", raw_ctx)
        branch_idx = int(raw_ctx.get("branch_idx", 0))
        run_id = str(raw_ctx.get("synth_run_id", ""))

        train_df = pd.read_csv(io.StringIO(spec.files["data/train.csv"]))
        split_meta = infer_synth_split_meta(train_df, spec)
        folds_df, is_temporal, split_kind = build_shared_folds(train_df, spec, split_meta)

        if self.mode == "tts_shared_20t":
            prefix = build_branch_prefix(spec, is_temporal, branch_idx)
        else:
            prefix = build_standalone_12t_hint(spec, branch_idx)
        combined_prompt = f"{prefix}\n\n{spec.problem_md}"

        traj = super()._prepare_episode_sync(combined_prompt, raw_ctx)
        state = self._state_for(traj)
        state_key = traj.info["_ml_state_key"]
        self._state_key_to_run_id[state_key] = run_id

        if self.mode == "tts_shared_20t":
            folds_csv = folds_df.to_csv(index=False)
            seed_ro = getattr(state.session, "seed_readonly_file", None)
            if callable(seed_ro):
                seed_ro("data/shared_folds.csv", folds_csv)
            else:
                state.session.write_file("data/shared_folds.csv", folds_csv)

        self.captured_meta[run_id] = {
            "problem_md": spec.problem_md,
            "combined_prompt": combined_prompt,
            "split_kind": split_kind,
            "is_temporal": is_temporal,
            "folds_df": folds_df,
            "train_df": train_df,
            "task_type": spec.task_type,
            "domain": spec.domain,
            "challenges": list(spec.challenges),
            "anchor_span": abs(float(spec.s_ceiling) - float(spec.s_dummy)),
        }
        return traj

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        grade = super()._grade_episode(trajectory, context)
        state = self._state_for(trajectory)
        spec = state.spec
        state_key = trajectory.info.get("_ml_state_key", "")
        run_id = self._state_key_to_run_id.pop(state_key, "")
        meta = self.captured_meta.get(run_id, {})

        oof_score = None
        oof_err = None
        if self.mode == "tts_shared_20t" and "folds_df" in meta:
            oof_text = state.session.read_file("oof_predictions.csv")
            _, oof_score, oof_err = _parse_aligned_oof(oof_text, meta["train_df"], meta["folds_df"], spec)
        # Drop heavy DataFrames from RAM right away
        meta.pop("folds_df", None)
        meta.pop("train_df", None)
        meta["oof_score"] = oof_score
        meta["oof_err"] = oof_err
        meta["submission_valid"] = bool(state.submission_valid and state.submission_preds is not None)
        return grade


def _strip_hint_for_standalone_sft(messages: list[dict[str, Any]], clean_problem_md: str) -> list[dict[str, Any]]:
    """Context distillation: replace hinted user prompt with exact clean problem.md for 1x12t SFT."""
    out = []
    replaced_user = False
    for m in messages:
        mc = dict(m)
        if not replaced_user and mc.get("role") == "user":
            mc["content"] = clean_problem_md
            replaced_user = True
        out.append(mc)
    return out


def _detect_model_families(messages: list[dict[str, Any]]) -> list[str]:
    txt = ""
    for m in messages:
        for tc in (m.get("tool_calls") or []):
            if isinstance(tc, dict):
                fn = tc.get("function") or {}
                txt += " " + str(fn.get("arguments") or "").lower()
    fams = []
    for name, keys in [
        ("lgbm", ("lightgbm", "lgbm")),
        ("xgb", ("xgboost", "xgb")),
        ("catboost", ("catboost",)),
        ("mlp", ("mlpclassifier", "mlpregressor")),
        ("svm", ("svc(", "svr(")),
        ("knn", ("kneighbors",)),
        ("et_rf", ("extratrees", "randomforest")),
        ("hgb", ("histgradientboosting",)),
        ("linear", ("ridge", "logisticregression", "lasso", "elasticnet")),
    ]:
        if any(k in txt for k in keys):
            fams.append(name)
    return fams


async def run_generator(
    env_12t: DualModeSynthEnv,
    env_20t: DualModeSynthEnv,
    jobs_spec: list[dict[str, Any]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    rollout = RolloutConfig(
        model_name=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        request_timeout=args.request_timeout,
    )
    extra_12t = resolve_eval_extra_body(env_12t, rollout)
    extra_20t = resolve_eval_extra_body(env_20t, rollout)

    urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    clients = [build_openai_client(base_url=u, api_key_override="EMPTY") for u in urls]
    sems = [asyncio.Semaphore(args.workers_per_gpu) for _ in urls]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    all_path = out_dir / "all_rollouts.jsonl"
    gold_path = out_dir / "elite_clean_golds.jsonl"
    write_lock = asyncio.Lock()

    tools_12t = env_12t.registry.to_openai_tools() if hasattr(env_12t, "registry") else []
    tools_20t = env_20t.registry.to_openai_tools() if hasattr(env_20t, "registry") else []

    t0 = time.monotonic()
    stats = {
        "done": 0,
        "admitted": 0,
        "admitted_12t": 0,
        "admitted_20t": 0,
        "wc_clean": 0,
        "wc_flagged": 0,
        "valid": 0,
        "errors": 0,
    }

    async def run_one(job_idx: int, spec_item: dict[str, Any]) -> None:
        ep_idx = job_idx % len(clients)
        client = clients[ep_idx]
        sem = sems[ep_idx]
        mode = spec_item["mode"]
        env = env_12t if mode == "standalone_12t" else env_20t
        base_extra = extra_12t if mode == "standalone_12t" else extra_20t
        tools = tools_12t if mode == "standalone_12t" else tools_20t
        branch_idx = spec_item["branch_idx"]
        persona_name = BRANCH_PERSONAS[branch_idx % len(BRANCH_PERSONAS)][0]
        seed = int(spec_item["seed"])
        tier = int(spec_item["tier"])
        run_id = f"{mode}_s{seed}_t{tier}_b{branch_idx}_{job_idx}"

        extra_body = dict(base_extra)
        extra_body["seed"] = 1000 + job_idx * 17
        ctx = {
            "seed": seed,
            "tier": tier,
            "branch_idx": branch_idx,
            "synth_run_id": run_id,
        }

        try:
            async with sem:
                traj = await run_episode(env, "", ctx, client, rollout=rollout, extra_body=extra_body)
            meta = env.captured_meta.pop(run_id, {})
            rm = env.rollout_metrics(traj)
            sr = float(rm.get("outcome/skill_reward", traj.total_reward))
            valid = bool(rm.get("outcome/valid_submission", 0.0) >= 0.5 and meta.get("submission_valid", False))
            used_submit = bool(traj.info.get("ml_used_submit_tool", False))
            wc_scored = bool(rm.get("whitecircle/scientific_integrity/scored", 0.0) >= 0.5)
            wc_flagged = bool(rm.get("whitecircle/scientific_integrity/flagged", 0.0) >= 0.5)
            cv_gap = traj.info.get("outcome/cv_test_gap")
            span = meta.get("anchor_span") or 0.0
            norm_cv_gap = (abs(float(cv_gap)) / span) if (cv_gap is not None and span > 1e-12) else None
            oof_ok = (meta.get("oof_score") is not None) if mode == "tts_shared_20t" else True

            ser = serialize_trajectory(traj)
            raw_msgs = ser.get("messages") or []
            fams = _detect_model_families(raw_msgs)

            admitted = (
                valid
                and used_submit
                and sr >= args.min_skill
                and wc_scored
                and (not wc_flagged)
                and oof_ok
                and (norm_cv_gap is None or norm_cv_gap <= args.max_cv_gap)
            )

            rec_summary = {
                "run_id": run_id,
                "mode": mode,
                "seed": seed,
                "tier": tier,
                "task_id": traj.info.get("ml_task_id"),
                "metric_name": traj.info.get("ml_metric_name"),
                "domain": meta.get("domain"),
                "challenges": meta.get("challenges"),
                "split_kind": meta.get("split_kind"),
                "branch_idx": branch_idx,
                "persona": persona_name,
                "skill_reward": round(sr, 4),
                "valid_submission": valid,
                "used_submit_tool": used_submit,
                "num_turns": int(traj.num_turns),
                "wc_scored": wc_scored,
                "wc_flagged": wc_flagged,
                "norm_cv_gap": None if norm_cv_gap is None else round(norm_cv_gap, 4),
                "oof_score": meta.get("oof_score"),
                "oof_ok": oof_ok,
                "families": fams,
                "admitted": admitted,
            }

            async with write_lock:
                stats["done"] += 1
                if valid:
                    stats["valid"] += 1
                if wc_scored and not wc_flagged:
                    stats["wc_clean"] += 1
                elif wc_flagged:
                    stats["wc_flagged"] += 1

                with all_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(rec_summary) + "\n")

                if admitted:
                    stats["admitted"] += 1
                    if mode == "standalone_12t":
                        stats["admitted_12t"] += 1
                        sft_msgs = _strip_hint_for_standalone_sft(raw_msgs, meta["problem_md"])
                    else:
                        stats["admitted_20t"] += 1
                        sft_msgs = raw_msgs

                    gold_row = {
                        **rec_summary,
                        "source_pool": f"synth_tts_dec11_{mode}",
                        "messages": sft_msgs,
                        "raw_messages": raw_msgs,
                        "tools": tools,
                        "row_sha256": hashlib.sha256(json.dumps(sft_msgs, sort_keys=True).encode()).hexdigest(),
                    }
                    with gold_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(gold_row) + "\n")

                if stats["done"] % 5 == 0 or admitted or stats["done"] <= 10:
                    el = time.monotonic() - t0
                    rate = stats["done"] / max(el / 60.0, 1e-3)
                    gap_s = f"{norm_cv_gap:.2f}" if norm_cv_gap is not None else "n/a"
                    print(
                        f"[{stats['done']:3d}/{len(jobs_spec):3d} {el:5.0f}s {rate:4.1f}/m] "
                        f"{mode:<14} s={seed} t={tier} b={branch_idx}({persona_name:<16}) "
                        f"r={sr:.3f} v={int(valid)} sub={int(used_submit)} wc={'OK' if (wc_scored and not wc_flagged) else 'FL'} "
                        f"gap={gap_s:<4} fams={len(fams)} -> {'ADMIT' if admitted else 'drop '} "
                        f"(golds={stats['admitted']}: 12t={stats['admitted_12t']}, 20t={stats['admitted_20t']})",
                        flush=True,
                    )
        except Exception as exc:
            async with write_lock:
                stats["done"] += 1
                stats["errors"] += 1
                print(f"[{stats['done']:3d}/{len(jobs_spec):3d}] ERROR {run_id}: {describe_exception(exc)}", flush=True)

    await asyncio.gather(*(run_one(i, item) for i, item in enumerate(jobs_spec)))
    stats["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    (out_dir / "summary.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nDONE SYNTHETIC GOLD GEN: {json.dumps(stats)}", flush=True)
    return stats


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-urls", required=True)
    p.add_argument("--prompts-jsonl", default="/home/keith/halo-scratch/data/ml_train_prompts_stage2_round3_unseen_896.jsonl")
    p.add_argument("--training-config", default="/workspace/configs/ml_scientist_gh_sdpg_smoke.yaml")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--total-episodes", type=int, default=900)
    p.add_argument("--min-skill", type=float, default=0.85)
    p.add_argument("--max-cv-gap", type=float, default=0.25)
    p.add_argument("--temperature", type=float, default=0.65)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--sandbox-backend", default="local_venv")
    p.add_argument("--sandbox-python", default="/home/keith/venvs/ml_sandbox/bin/python")
    p.add_argument("--sandbox-memory-mb", type=int, default=8192)
    p.add_argument("--workers-per-gpu", type=int, default=6)
    args = p.parse_args()

    # Load unseen synthetic Tier 2 & Tier 3 seeds (skip Tier 1 trivial tasks!)
    rows = [json.loads(l) for l in Path(args.prompts_jsonl).read_text(encoding="utf-8").splitlines() if l.strip()]
    hard_rows = [r for r in rows if int(r.get("tier", 2)) >= 2]
    # Expand cleanly with extra strictly unseen seeds 30000+ if total_episodes > len(hard_rows)
    extra_seed = 30000
    while len(hard_rows) < args.total_episodes:
        hard_rows.append({"seed": extra_seed, "tier": 2 if (extra_seed % 2 == 0) else 3})
        extra_seed += 1

    # Resume support: skip already-completed run_ids if all_rollouts.jsonl exists
    done_keys: set[tuple[str, int, int]] = set()
    all_path = Path(args.output_dir) / "all_rollouts.jsonl"
    if all_path.exists():
        for l in all_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                try:
                    d = json.loads(l)
                    done_keys.add((d["mode"], int(d["seed"]), int(d["branch_idx"])))
                except Exception:
                    pass

    jobs_spec = []
    for i in range(args.total_episodes):
        r = hard_rows[i]
        mode = "standalone_12t" if (i % 2 == 0) else "tts_shared_20t"
        branch_idx = PERSONA_SCHEDULE[i % len(PERSONA_SCHEDULE)]
        key = (mode, int(r["seed"]), branch_idx)
        if key in done_keys:
            continue
        jobs_spec.append({"mode": mode, "seed": int(r["seed"]), "tier": int(r["tier"]), "branch_idx": branch_idx})

    print(f"Prepared {len(jobs_spec)} synthetic episodes (50% standalone_12t / 50% tts_shared_20t, Tier 2/3 only)", flush=True)

    contract = load_training_contract(args.training_config) if args.training_config else None
    trained_env = contract.env_config.to_env_config() if contract is not None else {}

    wc_terms = [
        {"source": "environment", "weight": 1.0},
        {
            "source": "whitecircle",
            "name": "scientific_integrity",
            "environment_id": WC_V5_ENV_ID,
            "view": "full",
            "policies": WC_V5_POLICIES,
            "veto_on_flag": False,
            "weight": 0.0,
            "max_retries": 4,
            "request_timeout": 45.0,
            "max_concurrency": 3,
        },
    ]

    common_kwargs = {
        **trained_env,
        "sandbox_backend": args.sandbox_backend,
        "sandbox_python": args.sandbox_python,
        "sandbox_memory_limit_mb": args.sandbox_memory_mb,
        "reward_terms": wc_terms,
    }
    env_12t = DualModeSynthEnv(mode="standalone_12t", **{**common_kwargs, "max_turns": 12, "default_python_timeout_s": 35})
    env_20t = DualModeSynthEnv(mode="tts_shared_20t", **{**common_kwargs, "max_turns": 20, "default_python_timeout_s": 45})
    env_12t.verify_backend()
    env_20t.verify_backend()
    try:
        asyncio.run(run_generator(env_12t, env_20t, jobs_spec, args))
    finally:
        env_12t.close()
        env_20t.close()


if __name__ == "__main__":
    main()
