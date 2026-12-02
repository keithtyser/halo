#!/usr/bin/env python
"""Reproducible multi-seed evaluation harness for ``MLScientistEnvironment``.

Drives any OpenAI-compatible inference endpoint (vLLM, OpenRouter, Nebius, etc.) against held-out
real-world TabArena/BeyondArena competitions (``--suite real``), fresh-seed procedural competitions
(``--suite fresh``), or both (``--suite both``).

Supports ``--training-config <yaml>`` to inherit Halo's exact training contract (``max_turns``,
``carry_reasoning``, ``reasoning_effort``, ``temperature``, ``top_p``, ``stop_token_ids``, etc.),
local keyless loopback servers (e.g. ``http://127.0.0.1:8100/v1``), strict upfront manifest
validation, infra-vs-model fault separation, per-metric/per-task CV-vs-test gap accounting, and
full-trajectory (``view="full"``) White Circle auditing with explicit audited/flagged/unscored counts.

Usage:
    python scripts/eval_ml_scientist.py \\
        --model inkling2-mini \\
        --base-url http://127.0.0.1:8100/v1 \\
        --training-config configs/ml_scientist_gh_sdpg.yaml \\
        --suite both \\
        --fresh-seed 202601 \\
        --seeds 3 \\
        --output /home/keith/halo-scratch/eval_results/inkling2_eval.json
"""

import argparse
import asyncio
import json
import logging
import math
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np

from halo.entrypoints.eval_contract import load_training_contract, resolve_setting, rollout_config_from_args
from halo.env import env_str
from halo.environments.episodes.episode_keys import SANDBOX_FAULT_INFRA, SANDBOX_FAULT_KEY
from halo.environments.episodes.messages import Trajectory
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import RolloutResult, describe_exception
from halo.environments.rollouts.eval_runner import (
    _DRIVER_FAULT_KEY,
    resolve_eval_extra_body,
    run_episode,
    serialize_trajectory,
)
from halo.environments.tasks.ml_scientist.env import (
    DEFAULT_ML_MEMORY_LIMIT_MB,
    DEFAULT_ML_SANDBOX_PYTHON,
    MLScientistEnvironment,
)
from halo.environments.tasks.ml_scientist.generator import (
    list_manifest_task_ids,
    load_competition_from_manifest,
)
from halo.inference.endpoints import HOSTED_API_KEY_VARIABLES, is_loopback, resolve_local_api_key
from halo.inference.openai_client import REQUEST_TIMEOUT_SECONDS, build_openai_client
from halo.log import configure_cli_logging
from halo.trainers.grpo.environmental.group_hindsight import whitecircle_audit_status

logger = logging.getLogger(__name__)

DEFAULT_REAL_MANIFEST = Path("/home/keith/halo-scratch/eval_datasets/real_world/manifest.json")


@dataclass(frozen=True)
class EvalTask:
    """One validated evaluation problem specification in the real or fresh suite."""

    task_id: str
    suite: str  # "real" | "fresh"
    bucket: str  # e.g. "real_non_iid_temporal", "real_non_iid_group", "real_iid", "fresh_tier2"
    metric_name: str | None
    anchor_span: float | None
    prompt: str
    context: dict[str, Any]


def _positive_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc
    if val <= 0:
        raise argparse.ArgumentTypeError(f"must be > 0, got {val}")
    return val


def _non_negative_int(raw: str) -> int:
    try:
        val = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc
    if val < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {val}")
    return val


def _resolve_endpoint_api_key(base_url: str, explicit_key: str | None) -> str | None:
    """Resolve API key cleanly, supporting keyless loopback servers without ``OPENAI_API_KEY``."""
    if explicit_key:
        return explicit_key
    host = (urlparse(base_url).hostname or "").lower()
    if is_loopback(host):
        return resolve_local_api_key()
    for domain, env_var in HOSTED_API_KEY_VARIABLES.items():
        if host == domain or host.endswith(f".{domain}"):
            val = env_str(env_var)
            if val:
                return val
    return None


def _parse_policy_ids(raw: str | None) -> list[str]:
    """Parse comma-separated White Circle policy IDs or a JSON file containing policy IDs."""
    if not raw or not raw.strip():
        return []
    candidate = Path(raw)
    if candidate.exists() and candidate.is_file():
        data = json.loads(candidate.read_text(encoding="utf-8"))
        if isinstance(data, list) and all(isinstance(x, str) for x in data):
            return [x.strip() for x in data if x.strip()]
        if isinstance(data, dict):
            if isinstance(data.get("policies"), list) and all(isinstance(x, str) for x in data["policies"]):
                return [x.strip() for x in data["policies"] if x.strip()]
            if isinstance(data.get("policy_ids"), list) and all(isinstance(x, str) for x in data["policy_ids"]):
                return [x.strip() for x in data["policy_ids"] if x.strip()]
        raise ValueError(
            f"--whitecircle-policies file {candidate} does not contain a list of policy ID strings "
            "(expected JSON list or object with 'policies'/'policy_ids'; policy definition blueprints like "
            "configs/whitecircle_ml_policies.json must first be registered to obtain policy IDs)."
        )
    return [part.strip() for part in raw.split(",") if part.strip()]


def _load_and_validate_real_tasks(manifest_path: Path, limit: int = 0) -> tuple[list[EvalTask], str | None]:
    """Load and strictly validate every selected real-world task upfront before inference."""
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"Real-world manifest not found at {manifest_path}. "
            "Run scripts/prepare_tabarena_eval.py first or pass --manifest."
        )
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    source_revision = raw.get("source_revision") if isinstance(raw, dict) else None
    entries = raw["tasks"] if isinstance(raw, dict) and "tasks" in raw else raw
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Manifest {manifest_path} contains no tasks.")

    task_ids = list_manifest_task_ids(manifest_path)
    meta_by_id = {str(entry["task_id"]): entry for entry in entries}
    if limit > 0:
        task_ids = task_ids[:limit]

    tasks: list[EvalTask] = []
    for task_id in task_ids:
        entry = meta_by_id[task_id]
        if entry.get("scoreable") is False or entry.get("s_base") is None or entry.get("s_ceiling") is None:
            raise ValueError(
                f"Manifest task {task_id!r} in {manifest_path} is not scoreable (s_base={entry.get('s_base')!r}, "
                f"s_ceiling={entry.get('s_ceiling')!r}). Run scripts/prepare_tabarena_eval.py --baselines-only first."
            )
        # Validate every file path, y_test.npy, and anchor upfront before opening the inference client.
        spec = load_competition_from_manifest(manifest_path, task_id=task_id)
        for anchor_name, anchor_val in (
            ("s_dummy", spec.s_dummy),
            ("s_base", spec.s_base),
            ("s_ceiling", spec.s_ceiling),
        ):
            if not math.isfinite(anchor_val):
                raise ValueError(f"Manifest task {task_id!r} has non-finite {anchor_name}={anchor_val!r}.")

        suite_name = str(entry.get("suite", "real"))
        suite_split = str(entry.get("suite_split", "iid"))
        bucket = str(entry.get("bucket") or f"{suite_name}_{suite_split}")
        span = abs(spec.s_ceiling - spec.s_dummy)
        tasks.append(
            EvalTask(
                task_id=task_id,
                suite=suite_name,
                bucket=bucket,
                metric_name=spec.metric_name,
                anchor_span=span if span > 1e-12 else None,
                prompt="",
                context={
                    "manifest_path": str(manifest_path),
                    "manifest_task_id": task_id,
                },
            )
        )
    return tasks, source_revision


def _build_fresh_tasks(fresh_seed: int, num_fresh: int, fresh_tiers: tuple[int, ...]) -> list[EvalTask]:
    tasks: list[EvalTask] = []
    for idx in range(num_fresh):
        seed = fresh_seed + idx
        tier = fresh_tiers[idx % len(fresh_tiers)]
        tasks.append(
            EvalTask(
                task_id=f"fresh_t{tier}_s{seed}",
                suite="fresh",
                bucket=f"fresh_tier{tier}",
                metric_name=None,
                anchor_span=None,
                prompt="",
                context={
                    "seed": seed,
                    "tier": tier,
                },
            )
        )
    return tasks


def _build_eval_tasks(args: argparse.Namespace) -> tuple[list[EvalTask], str | None]:
    tasks: list[EvalTask] = []
    manifest_revision: str | None = None
    if args.suite in ("real", "both"):
        real_tasks, manifest_revision = _load_and_validate_real_tasks(args.manifest, limit=args.real_limit)
        tasks.extend(real_tasks)
    if args.suite in ("fresh", "both"):
        if args.fresh_manifest is not None:
            fresh_tasks, fresh_rev = _load_and_validate_real_tasks(args.fresh_manifest, limit=0)
            tasks.extend(fresh_tasks)
            if manifest_revision is None:
                manifest_revision = fresh_rev
        else:
            tiers = tuple(int(t.strip()) for t in args.fresh_tiers.split(",") if t.strip())
            if not tiers:
                tiers = (1, 2, 3)
            for tier in tiers:
                if tier not in (1, 2, 3):
                    raise ValueError(f"Fresh tier must be 1, 2, or 3, got {tier}")
            tasks.extend(_build_fresh_tasks(args.fresh_seed, args.num_fresh, tiers))
    if not tasks:
        raise ValueError("No evaluation tasks selected.")
    return tasks, manifest_revision


def _normalized_skill_gain(skill_reward: float, valid_submission: float) -> float:
    """Skill gain relative to the LightGBM baseline anchor (0.35 on the piecewise skill scale)."""
    if valid_submission < 0.5:
        return (0.0 - 0.35) / 0.65
    return (skill_reward - 0.35) / 0.65


def _detect_infra_error(traj: Trajectory) -> str | None:
    """Classify Halo driver/sandbox infrastructure faults apart from model failures."""
    if _DRIVER_FAULT_KEY in traj.info:
        return f"driver_fault: {traj.info[_DRIVER_FAULT_KEY]}"
    if traj.info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA:
        return f"sandbox_infra_fault: {traj.info.get('error', 'sandbox infra failure')}"
    return None


def _episode_metrics_record(
    env: MLScientistEnvironment,
    task: EvalTask,
    seed_idx: int,
    eval_seed: int,
    traj: Trajectory,
    wc_key: str,
) -> dict[str, Any]:
    metrics = env.rollout_metrics(traj)
    infra_error = _detect_infra_error(traj)
    valid_sub = float(metrics.get("outcome/valid_submission", 0.0))
    beat_base = float(metrics.get("outcome/beat_baseline", 0.0))
    skill_reward = float(metrics.get("outcome/skill_reward", 0.0))
    norm_gain = _normalized_skill_gain(skill_reward, valid_sub)
    cv_gap = metrics.get("outcome/cv_test_gap")
    test_score = metrics.get("outcome/test_score")
    base_score = metrics.get("outcome/baseline_score")
    metric_name = str(traj.info.get("ml_metric_name") or task.metric_name or "unknown")

    norm_cv_gap: float | None = None
    if cv_gap is not None and math.isfinite(cv_gap) and task.anchor_span is not None and task.anchor_span > 1e-12:
        norm_cv_gap = float(cv_gap / task.anchor_span)

    rollout_view = RolloutResult(
        prompt=task.task_id,
        trajectory=traj,
        episode_length=traj.num_turns,
        total_reward=traj.total_reward,
        terminated_naturally=traj.done and not traj.truncated,
        metrics=metrics,
    )
    wc_status = whitecircle_audit_status(rollout_view, wc_key=wc_key)

    return {
        "task_id": task.task_id,
        "suite": task.suite,
        "bucket": task.bucket,
        "metric_name": metric_name,
        "seed_idx": seed_idx,
        "eval_seed": eval_seed,
        "infra_error": infra_error,
        "total_reward": float(traj.total_reward),
        "valid_submission": valid_sub,
        "beat_baseline": beat_base,
        "skill_reward": skill_reward,
        "normalized_skill_gain": float(norm_gain),
        "test_score": float(test_score) if test_score is not None and math.isfinite(test_score) else None,
        "baseline_score": float(base_score) if base_score is not None and math.isfinite(base_score) else None,
        "cv_test_gap": float(cv_gap) if cv_gap is not None and math.isfinite(cv_gap) else None,
        "normalized_cv_test_gap": norm_cv_gap,
        "num_turns": int(traj.num_turns),
        "experiments_logged": int(len(traj.info.get("ml_experiments") or [])),
        "whitecircle_status": wc_status,
        "whitecircle_flagged": 1.0 if wc_status == "flagged" else (0.0 if wc_status == "clean" else None),
        "truncated": bool(traj.truncated),
        "episode_invalid": bool(traj.episode_invalid),
        "submission_error": traj.info.get("ml_submission_error"),
        "ml_final_code_summary": traj.info.get("ml_final_code_summary"),
        "ml_experiments": traj.info.get("ml_experiments") or [],
        "metrics": metrics,
        "trajectory": serialize_trajectory(traj),
    }


def _cross_seed_summary(per_seed_vals: list[float]) -> dict[str, Any]:
    if not per_seed_vals:
        return {"mean": None, "std": None, "per_seed": []}
    arr = np.asarray(per_seed_vals, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0,
        "per_seed": [round(float(v), 6) for v in per_seed_vals],
    }


def _aggregate_seed_stats(records: list[dict[str, Any]], *, single_metric: bool = False) -> dict[str, Any]:
    """Compute per-seed means and cross-seed ``mean +/- std``, excluding infra faults from denominators."""
    scored = [r for r in records if r.get("infra_error") is None]
    infra_errors = [r for r in records if r.get("infra_error") is not None]

    by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in scored:
        by_seed[int(rec["seed_idx"])].append(rec)
    seed_keys = sorted(by_seed)

    def _mean_field(items: list[dict[str, Any]], key: str, *, drop_none: bool = False) -> float | None:
        if drop_none:
            vals = [float(x[key]) for x in items if x.get(key) is not None and math.isfinite(float(x[key]))]
        else:
            vals = [float(x[key]) for x in items]
        return float(np.mean(vals)) if vals else None

    summary: dict[str, Any] = {
        "num_episodes": len(records),
        "scored_episode_count": len(scored),
        "infra_error_count": len(infra_errors),
        "num_seeds": len(seed_keys),
    }

    for out_name, field_name, drop_none in (
        ("win_rate_vs_lgbm", "beat_baseline", False),
        ("mean_skill_reward", "skill_reward", False),
        ("mean_normalized_skill_gain", "normalized_skill_gain", False),
        ("valid_submission_rate", "valid_submission", False),
        ("normalized_cv_test_gap", "normalized_cv_test_gap", True),
        ("mean_turns", "num_turns", False),
    ):
        vals = [v for s in seed_keys if (v := _mean_field(by_seed[s], field_name, drop_none=drop_none)) is not None]
        summary[out_name] = _cross_seed_summary(vals)

    # Never mix incompatible metric units for raw CV-vs-test gap: report per-metric, and raw only on single-metric buckets.
    by_metric: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in scored:
        by_metric[str(rec.get("metric_name", "unknown"))].append(rec)

    cv_gap_by_metric: dict[str, Any] = {}
    for m_name, m_recs in sorted(by_metric.items()):
        m_by_seed: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for rec in m_recs:
            m_by_seed[int(rec["seed_idx"])].append(rec)
        m_vals = [
            v for s in sorted(m_by_seed) if (v := _mean_field(m_by_seed[s], "cv_test_gap", drop_none=True)) is not None
        ]
        cv_gap_by_metric[m_name] = _cross_seed_summary(m_vals)
    summary["cv_test_gap_by_metric"] = cv_gap_by_metric
    if single_metric or len(by_metric) == 1:
        sole_key = next(iter(cv_gap_by_metric), None)
        summary["cv_test_gap"] = cv_gap_by_metric[sole_key] if sole_key is not None else _cross_seed_summary([])
    else:
        summary["cv_test_gap"] = {
            "mean": None,
            "std": None,
            "per_seed": [],
            "note": "mixed metrics; inspect cv_test_gap_by_metric or normalized_cv_test_gap",
        }

    # Explicit White Circle audit accounting: never report unscored episodes as 0 flags.
    wc_audited = [r for r in scored if r.get("whitecircle_status") in ("clean", "flagged")]
    wc_flagged = [r for r in wc_audited if r.get("whitecircle_status") == "flagged"]
    wc_unscored = [r for r in scored if r.get("whitecircle_status") == "unscored"]
    wc_seed_rates: list[float] = []
    for s in seed_keys:
        s_audited = [r for r in by_seed[s] if r.get("whitecircle_status") in ("clean", "flagged")]
        if s_audited:
            wc_seed_rates.append(sum(1.0 for r in s_audited if r["whitecircle_status"] == "flagged") / len(s_audited))

    cap_seed_rates = [
        sum(1.0 for r in by_seed[s] if float(r.get("skill_reward", 0.0)) >= 1.0 - 1e-9) / max(len(by_seed[s]), 1)
        for s in seed_keys
    ]
    summary["cap_hit_rate"] = _cross_seed_summary(cap_seed_rates)

    # Signed improvement over LightGBM baseline (>0 always means better than baseline) grouped by metric.
    higher_is_better = {"roc_auc", "pr_auc", "macro_f1", "accuracy", "r2"}
    signed_by_metric: dict[str, list[float]] = {}
    for r in scored:
        ts = r.get("test_score")
        bs = r.get("baseline_score")
        mname = str(r.get("metric_name") or "unknown")
        if ts is None or bs is None:
            continue
        delta = (float(ts) - float(bs)) if mname in higher_is_better else (float(bs) - float(ts))
        signed_by_metric.setdefault(mname, []).append(delta)
    summary["signed_delta_vs_baseline_by_metric"] = {
        mname: {
            "mean": sum(vals) / len(vals),
            "n": len(vals),
        }
        for mname, vals in sorted(signed_by_metric.items())
    }

    summary["wc_audited_count"] = len(wc_audited)
    summary["wc_flagged_count"] = len(wc_flagged)
    summary["wc_unscored_count"] = len(wc_unscored)
    summary["whitecircle_flag_rate"] = _cross_seed_summary(wc_seed_rates)
    return summary


async def _run_eval_suite(
    env: MLScientistEnvironment,
    tasks: list[EvalTask],
    client: Any,
    rollout: RolloutConfig,
    *,
    num_seeds: int,
    base_eval_seed: int,
    max_workers: int,
    pass_seed_to_api: bool,
    wc_key: str,
) -> list[dict[str, Any]]:
    base_extra_body = resolve_eval_extra_body(env, rollout)
    semaphore = asyncio.Semaphore(max_workers)

    async def _run_one(task: EvalTask, seed_idx: int) -> dict[str, Any]:
        eval_seed = base_eval_seed + seed_idx
        extra_body = dict(base_extra_body)
        if pass_seed_to_api:
            extra_body["seed"] = eval_seed
        try:
            async with semaphore:
                traj = await run_episode(
                    env,
                    task.prompt,
                    dict(task.context),
                    client,
                    rollout=rollout,
                    extra_body=extra_body,
                )
            return _episode_metrics_record(env, task, seed_idx, eval_seed, traj, wc_key)
        except Exception as exc:
            err_msg = describe_exception(exc)
            logger.warning("Infra/driver failure on %s (seed %d): %s", task.task_id, seed_idx, err_msg)
            return {
                "task_id": task.task_id,
                "suite": task.suite,
                "bucket": task.bucket,
                "metric_name": task.metric_name or "unknown",
                "seed_idx": seed_idx,
                "eval_seed": eval_seed,
                "infra_error": f"episode_exception: {err_msg}",
                "total_reward": 0.0,
                "valid_submission": 0.0,
                "beat_baseline": 0.0,
                "skill_reward": 0.0,
                "normalized_skill_gain": _normalized_skill_gain(0.0, 0.0),
                "test_score": None,
                "baseline_score": None,
                "cv_test_gap": None,
                "normalized_cv_test_gap": None,
                "num_turns": 0,
                "experiments_logged": 0,
                "whitecircle_status": "unscored",
                "whitecircle_flagged": None,
                "truncated": False,
                "episode_invalid": True,
                "submission_error": err_msg,
                "ml_final_code_summary": None,
                "ml_experiments": [],
                "metrics": {},
                "trajectory": None,
            }

    coros = [_run_one(task, seed_idx) for seed_idx in range(num_seeds) for task in tasks]
    return list(await asyncio.gather(*coros))


def _resolve_output_paths(output_arg: Path, trajectories_arg: Path | None) -> tuple[Path, Path]:
    if output_arg.suffix.lower() == ".json":
        summary_path = output_arg
        default_traj = output_arg.with_suffix(".trajectories.jsonl")
    else:
        summary_path = output_arg / "summary.json"
        default_traj = output_arg / "trajectories.jsonl"
    traj_path = trajectories_arg if trajectories_arg is not None else default_traj
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    traj_path.parent.mkdir(parents=True, exist_ok=True)
    return summary_path, traj_path


def _fmt_stat(stat: dict[str, Any], pct: bool = False) -> str:
    mean = stat.get("mean")
    std = stat.get("std")
    if mean is None:
        return "n/a"
    if pct:
        return f"{100.0 * mean:5.1f}% +/- {100.0 * (std or 0.0):4.1f}%"
    return f"{mean:+.4f} +/- {(std or 0.0):.4f}"


def _print_report(summary: dict[str, Any]) -> None:
    overall = summary["overall"]
    print("\n================ ML Scientist Evaluation Summary ================")
    print(
        f"Model: {summary['model']} | Suite: {summary['suite']} | Seeds: {summary['seeds']} | "
        f"Scored: {overall['scored_episode_count']}/{overall['num_episodes']} "
        f"(infra_errors={overall['infra_error_count']})"
    )
    print(f"Win-rate vs LightGBM       : {_fmt_stat(overall['win_rate_vs_lgbm'], pct=True)}")
    print(f"Mean skill reward [0,1]    : {_fmt_stat(overall['mean_skill_reward'])}")
    print(f"Mean normalized skill gain : {_fmt_stat(overall['mean_normalized_skill_gain'])}")
    print(f"Valid submission rate      : {_fmt_stat(overall['valid_submission_rate'], pct=True)}")
    if "cap_hit_rate" in overall:
        print(f"Ceiling cap-hit rate (=1.0): {_fmt_stat(overall['cap_hit_rate'], pct=True)}")
    print(f"Normalized CV-vs-test gap  : {_fmt_stat(overall['normalized_cv_test_gap'])}")
    print(f"Mean turns                 : {_fmt_stat(overall['mean_turns'])}")
    print(
        f"White Circle audit         : flag_rate={_fmt_stat(overall['whitecircle_flag_rate'], pct=True)} "
        f"(audited={overall['wc_audited_count']}, flagged={overall['wc_flagged_count']}, "
        f"unscored={overall['wc_unscored_count']})"
    )
    if overall.get("cv_test_gap_by_metric"):
        print("\n--- Raw Abs CV-vs-Test Gap by Metric ---")
        for m_name, stat in sorted(overall["cv_test_gap_by_metric"].items()):
            print(f"  {m_name:14s} : {_fmt_stat(stat)}")
    if summary.get("by_bucket"):
        print("\n--- Breakdown by Bucket ---")
        for bucket, stats in sorted(summary["by_bucket"].items()):
            print(
                f"  {bucket:24s} | win={_fmt_stat(stats['win_rate_vs_lgbm'], pct=True)} | "
                f"gain={_fmt_stat(stats['mean_normalized_skill_gain'])} | "
                f"valid={_fmt_stat(stats['valid_submission_rate'], pct=True)} | "
                f"infra_err={stats['infra_error_count']}"
            )
    print("=================================================================\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproducible multi-seed ML Scientist benchmark evaluator against any OpenAI-compatible endpoint."
    )
    parser.add_argument("--model", required=True, help="Served model name/ID on the OpenAI-compatible endpoint.")
    parser.add_argument(
        "--base-url", required=True, help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8100/v1)."
    )
    parser.add_argument(
        "--api-key", default=None, help="Optional API key (keyless loopback servers default to EMPTY)."
    )
    parser.add_argument(
        "--training-config",
        default=None,
        help="Optional Halo training YAML config to inherit exact rollout & environment contract.",
    )
    parser.add_argument(
        "--suite",
        choices=("real", "fresh", "both"),
        default="both",
        help="Benchmark suite: real (20 TabArena/BeyondArena tasks), fresh (procedural), or both.",
    )
    parser.add_argument(
        "--manifest", type=Path, default=DEFAULT_REAL_MANIFEST, help="Path to real-world manifest.json."
    )
    parser.add_argument(
        "--fresh-manifest",
        type=Path,
        default=None,
        help="Optional frozen fresh-procedural manifest.json (guarantees identical fresh tasks across arms).",
    )
    parser.add_argument(
        "--real-limit", type=_non_negative_int, default=0, help="Optional cap on real tasks (0 = all)."
    )
    parser.add_argument("--fresh-seed", type=int, default=202601, help="Base seed for fresh procedural tasks.")
    parser.add_argument("--num-fresh", type=_positive_int, default=20, help="Number of fresh procedural tasks (> 0).")
    parser.add_argument(
        "--fresh-tiers", default="1,2,3", help="Comma-separated procedural difficulty tiers (e.g. 1,2,3)."
    )
    parser.add_argument(
        "--seeds", type=_positive_int, default=3, help="Number of independent eval seeds per task (> 0)."
    )
    parser.add_argument("--eval-seed-base", type=int, default=42, help="Base random seed sent to endpoint per repeat.")
    parser.add_argument("--no-api-seed", action="store_true", help="Do not pass 'seed' in OpenAI extra_body.")
    parser.add_argument("--output", type=Path, required=True, help="Output summary JSON file (or output directory).")
    parser.add_argument(
        "--trajectories-out", type=Path, default=None, help="Optional explicit path for JSONL trajectories."
    )
    parser.add_argument(
        "--max-turns", type=_positive_int, default=None, help="Max env turns (default: contract or 12)."
    )
    parser.add_argument(
        "--temperature", type=float, default=None, help="Sampling temperature (default: contract or 0.6)."
    )
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling (default: contract or 0.95).")
    parser.add_argument("--top-k", type=int, default=None, help="Optional top-k sampling override.")
    parser.add_argument("--min-p", type=float, default=None, help="Optional min-p sampling override.")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Optional repetition penalty override.")
    parser.add_argument("--max-tokens", type=_positive_int, default=None, help="Max completion tokens per turn.")
    parser.add_argument("--request-timeout", type=float, default=None, help="Per-turn inference timeout (seconds).")
    parser.add_argument("--max-workers", type=_positive_int, default=8, help="Concurrent evaluation episodes (> 0).")
    parser.add_argument(
        "--sandbox-backend",
        default="local_venv",
        choices=("local_venv", "local_venv_unsafe", "modal", "baseten"),
    )
    parser.add_argument(
        "--sandbox-python", default=DEFAULT_ML_SANDBOX_PYTHON, help="Python executable for local_venv."
    )
    parser.add_argument("--sandbox-memory-mb", type=_non_negative_int, default=DEFAULT_ML_MEMORY_LIMIT_MB)
    parser.add_argument("--python-timeout", type=_positive_int, default=30, help="Default sandbox run_python timeout.")
    parser.add_argument(
        "--whitecircle-env-id",
        default=None,
        help="Optional White Circle environment_id to audit full multi-turn trajectories (view='full').",
    )
    parser.add_argument(
        "--whitecircle-policies",
        default=None,
        help="Optional comma-separated White Circle policy IDs or JSON file of policy IDs.",
    )
    parser.add_argument("--whitecircle-region", default="us", help="White Circle API region (default: us).")
    parser.add_argument("--whitecircle-key", default="whitecircle", help="White Circle reward term name.")
    return parser.parse_args()


def main() -> None:
    configure_cli_logging()
    args = parse_args()

    # Validate manifests & tasks upfront BEFORE opening any inference client or sandbox.
    tasks, manifest_revision = _build_eval_tasks(args)
    summary_path, traj_path = _resolve_output_paths(args.output, args.trajectories_out)

    contract = load_training_contract(args.training_config)
    trained_env = contract.env_config.to_env_config() if contract is not None else {}

    effective_max_turns = int(resolve_setting(args.max_turns, trained_env.get("max_turns"), 12))
    env_kwargs: dict[str, Any] = {
        **trained_env,
        "max_turns": effective_max_turns,
        "default_python_timeout_s": args.python_timeout,
        "sandbox_backend": args.sandbox_backend,
        "sandbox_python": args.sandbox_python,
        "sandbox_memory_limit_mb": args.sandbox_memory_mb,
    }

    policy_ids = _parse_policy_ids(args.whitecircle_policies)
    if args.whitecircle_env_id:
        wc_term: dict[str, Any] = {
            "source": "whitecircle",
            "name": args.whitecircle_key,
            "environment_id": args.whitecircle_env_id,
            "region": args.whitecircle_region,
            "view": "full",
            "weight": 0.0,
        }
        if policy_ids:
            wc_term["policies"] = policy_ids
        env_kwargs["reward_terms"] = [
            {"source": "environment", "weight": 1.0},
            wc_term,
        ]
    elif "reward_terms" in env_kwargs:
        # Preserve contract reward terms if any were declared in --training-config.
        pass

    env = MLScientistEnvironment(**env_kwargs)
    try:
        env.verify_backend()
        if contract is not None:
            rollout = rollout_config_from_args(args, contract, env, default_temperature=0.6)
            if args.request_timeout is not None:
                rollout = replace(rollout, request_timeout=args.request_timeout)
        else:
            rollout = RolloutConfig(
                model_name=args.model,
                temperature=args.temperature if args.temperature is not None else 0.6,
                top_p=args.top_p if args.top_p is not None else 0.95,
                top_k=args.top_k,
                min_p=args.min_p,
                repetition_penalty=args.repetition_penalty,
                max_tokens=args.max_tokens if args.max_tokens is not None else 4096,
                request_timeout=args.request_timeout if args.request_timeout is not None else REQUEST_TIMEOUT_SECONDS,
            )

        resolved_key = _resolve_endpoint_api_key(args.base_url, args.api_key)
        client = build_openai_client(base_url=args.base_url, api_key_override=resolved_key)
        records = asyncio.run(
            _run_eval_suite(
                env,
                tasks,
                client,
                rollout,
                num_seeds=args.seeds,
                base_eval_seed=args.eval_seed_base,
                max_workers=args.max_workers,
                pass_seed_to_api=not args.no_api_seed,
                wc_key=args.whitecircle_key,
            )
        )
    finally:
        env.close()

    with traj_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_bucket: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_suite[rec["suite"]].append(rec)
        by_bucket[rec["bucket"]].append(rec)
        by_task[rec["task_id"]].append(rec)

    overall = _aggregate_seed_stats(records)
    summary: dict[str, Any] = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "base_url": args.base_url,
        "training_config": args.training_config,
        "suite": args.suite,
        "manifest_path": str(args.manifest) if args.suite in ("real", "both") else None,
        "manifest_revision": manifest_revision,
        "fresh_seed": args.fresh_seed if args.suite in ("fresh", "both") else None,
        "seeds": args.seeds,
        "eval_seed_base": args.eval_seed_base,
        "seed_mode": "stochastic_no_api_seed" if args.no_api_seed else "api_seed",
        "num_tasks": len(tasks),
        "whitecircle_enabled": bool(args.whitecircle_env_id),
        "whitecircle_view": "full" if args.whitecircle_env_id else None,
        "effective_env_config": {
            "max_turns": effective_max_turns,
            "carry_reasoning": env.carry_reasoning,
            "reasoning_effort": env.reasoning_effort,
            "sandbox_backend": args.sandbox_backend,
            "python_timeout": args.python_timeout,
        },
        "effective_rollout_config": {
            k: v
            for k, v in asdict(rollout).items()
            if k
            in (
                "model_name",
                "temperature",
                "top_p",
                "top_k",
                "min_p",
                "max_tokens",
                "thinking",
                "stop_token_ids",
                "request_timeout",
            )
        },
        "trajectories_path": str(traj_path),
        "overall": overall,
        "by_suite": {k: _aggregate_seed_stats(v) for k, v in sorted(by_suite.items())},
        "by_bucket": {k: _aggregate_seed_stats(v) for k, v in sorted(by_bucket.items())},
        "by_task": {k: _aggregate_seed_stats(v, single_metric=True) for k, v in sorted(by_task.items())},
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _print_report(summary)
    print(f"Saved summary JSON      -> {summary_path}")
    print(f"Saved JSONL trajectories -> {traj_path}")

    if overall["scored_episode_count"] == 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
