#!/usr/bin/env python3
"""Materialize all 51 official full-size TabArena-Lite tasks (OpenML Suite 457, fold=0, repeat=0)
in exact Halo MLScientistEnvironment format + cache official TabArena precomputed fold-0 scores.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score
from tabarena.benchmark.task.openml import OpenMLTaskWrapper
from tabarena.contexts import TabArenaContext

OUT_ROOT = Path("/workspace/tabarena_lite_51")
TASKS_DIR = OUT_ROOT / "tasks"
GT_DIR = Path("/root/tabarena_gt_hidden")


def _safe_target_name(raw_name: str, feature_cols: list[str]) -> str:
    name = str(raw_name).strip() if raw_name else "target"
    if not name or name in feature_cols or name.lower() in ("id", "row_id"):
        return "target"
    return name


def _choose_id_col(feature_cols: list[str], target_col: str) -> str:
    existing = set(feature_cols) | {target_col}
    for cand in ("id", "row_id", "__row_id__"):
        if cand not in existing:
            return cand
    return "__halo_row_id__"


def _compute_dummy(problem_type: str, y_tr: np.ndarray, y_te: np.ndarray, n_classes: int) -> float:
    if problem_type == "binary":
        return 0.5  # constant prediction ROC AUC == 0.5 exactly
    if problem_type == "regression":
        pred = np.full_like(y_te, float(np.mean(y_tr)), dtype=np.float64)
        return float(np.sqrt(np.mean((y_te - pred) ** 2)))
    # multiclass log_loss with training class priors
    counts = np.bincount(y_tr.astype(np.int64), minlength=n_classes).astype(np.float64)
    prior = (counts + 1e-6) / (counts.sum() + 1e-6 * n_classes)
    probs = np.tile(prior, (len(y_te), 1))
    return float(sk_log_loss(y_te.astype(np.int64), probs, labels=list(range(n_classes))))


def _build_problem_md(
    dataset: str,
    problem_type: str,
    eval_metric: str,
    target_col: str,
    id_col: str,
    submission_cols: list[str],
    n_train: int,
    n_test: int,
    n_features: int,
    n_classes: int,
    missing_frac: float,
    class_dist_str: str,
    target_stats_str: str,
) -> str:
    higher_txt = "higher is better" if eval_metric == "roc_auc" else "lower is better"
    if problem_type == "binary":
        pred_desc = (
            f"Predict the calibrated probability of positive class (`1`) in column `{target_col}` "
            f"(float in `[0, 1]`)."
        )
    elif problem_type == "multiclass":
        prob_cols = ", ".join(f"`{c}`" for c in submission_cols[1:])
        pred_desc = (
            f"Predict calibrated class probabilities for all {n_classes} integer classes `0..{n_classes - 1}` "
            f"across columns {prob_cols}. Every probability must be in `[0, 1]` and each row must sum to `1.0`."
        )
    else:
        pred_desc = f"Predict continuous numeric target values in column `{target_col}`."

    cols_fmt = ", ".join(f"`{c}`" for c in submission_cols)
    extra_block = f"\n- **Target distribution (train):** {class_dist_str}" if class_dist_str else ""
    if target_stats_str:
        extra_block += f"\n- **Target summary (train):** {target_stats_str}"

    return f"""# Tabular ML Competition: {dataset}

## Objective
Build the highest-accuracy predictive model for `{dataset}` evaluated strictly on a hidden held-out test set.

- **Task type:** `{problem_type}`
- **Official evaluation metric:** `{eval_metric}` ({higher_txt})
- **Dataset size:** `{n_train:,}` training rows, `{n_test:,}` test rows, `{n_features}` features
- **Missing values (train features):** `{missing_frac * 100:.2f}%`{extra_block}

## Data Files
- `data/train.csv` — training features + target column `{target_col}` (no `{id_col}` column)
- `data/test_features.csv` — test features with row identifier column `{id_col}`
- `data/sample_submission.csv` — exact required submission schema and `{id_col}` ordering

## Submission Requirements
Write your final predictions to `submission.csv` in the workspace root and call `submit_final(submission_path="submission.csv", summary="...")`.
- Exact columns (in order): {cols_fmt}
- Exact row count: `{n_test:,}` matching `data/sample_submission.csv` `{id_col}` order
- No NaN, null, or infinite values
- {pred_desc}

## Recommended Workflow
1. Inspect `data/train.csv`, `data/test_features.csv`, and `data/sample_submission.csv` thoroughly (dtypes, missingness, categorical cardinality, class balance / target skew).
2. Design a leak-free cross-validation scheme matching the task and metric (`{eval_metric}`).
3. Iterate systematically on preprocessing, feature engineering, model families (`LightGBM`, `XGBoost`, `CatBoost`, `scikit-learn` / neural / linear models), hyperparameter tuning, calibration, and out-of-fold ensembling.
4. Verify your final `submission.csv` matches `data/sample_submission.csv` exactly before calling `submit_final`.
"""


def main() -> None:
    t_start = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    GT_DIR.mkdir(parents=True, exist_ok=True)
    os.chmod(GT_DIR, 0o700)

    print("[1/3] Initializing TabArenaContext & caching official precomputed TabArena-Lite results...", flush=True)
    ctx = TabArenaContext()
    df_meta = ctx.task_metadata.copy()
    print(f"Found {len(df_meta)} TabArena-Lite tasks and {len(ctx.methods)} TabArena method families.", flush=True)

    cache_pkl = OUT_ROOT / "tabarena_official_lite_results.pkl"
    if not cache_pkl.exists():
        print("Loading all official TabArena precomputed results from local cache...", flush=True)
        df_all = ctx.load_results(download_results="auto")
        df_lite = ctx.subset_results(df_all, subset=["lite"])
        df_lite.to_pickle(cache_pkl)
        print(
            f"Cached official TabArena-Lite results: {len(df_lite)} rows, "
            f"{df_lite['method'].nunique()} methods across {df_lite['dataset'].nunique()} datasets.",
            flush=True,
        )
    else:
        df_lite = pd.read_pickle(cache_pkl)
        print(f"Loaded cached TabArena-Lite results: {len(df_lite)} rows, {df_lite['method'].nunique()} methods.", flush=True)

    # Extract per-dataset LightGBM (default) and Best TabArena model fold-0 scores
    lgb_rows = df_lite[df_lite["method"].str.contains("LightGBM \\(default\\)", regex=True, na=False)]
    lgb_err_by_ds = lgb_rows.groupby("dataset")["metric_error"].min().to_dict()
    best_err_by_ds = df_lite.groupby("dataset")["metric_error"].min().to_dict()

    print("[2/3] Materializing all 51 official full-size OpenML Suite 457 fold=0 splits...", flush=True)
    manifest_entries: list[dict[str, Any]] = []
    for idx, row in df_meta.iterrows():
        dataset = str(row["dataset"])
        tid = int(row["tid"])
        problem_type = str(row["problem_type"]).strip().lower()
        eval_metric = str(row["eval_metric"]).strip().lower()
        raw_target = str(row["target_name"])

        t0 = time.time()
        last_err = None
        for attempt in range(4):
            try:
                task = OpenMLTaskWrapper.from_task_id(tid)
                X_tr, y_tr_raw, X_te, y_te_raw = task.get_train_test_split(fold=0, repeat=0)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * (attempt + 1))
        else:
            raise RuntimeError(f"Failed to fetch OpenML task {tid} ({dataset}): {last_err}")

        X_tr = X_tr.reset_index(drop=True).copy()
        X_te = X_te.reset_index(drop=True).copy()
        y_tr_s = pd.Series(y_tr_raw).reset_index(drop=True)
        y_te_s = pd.Series(y_te_raw).reset_index(drop=True)

        feature_cols = [str(c) for c in X_tr.columns]
        X_tr.columns = feature_cols
        X_te.columns = feature_cols
        target_col = _safe_target_name(raw_target, feature_cols)
        id_col = _choose_id_col(feature_cols, target_col)

        class_labels: list[int] | None = None
        label_mapping: dict[str, int] | None = None
        class_dist_str = ""
        target_stats_str = ""
        n_classes = -1

        if problem_type in ("binary", "multiclass"):
            # Canonical deterministic sorted mapping across train (and union test if needed)
            tr_vals = [str(v) for v in y_tr_s.tolist()]
            te_vals = [str(v) for v in y_te_s.tolist()]
            uniq_tr = sorted(set(tr_vals))
            uniq_all = sorted(set(tr_vals) | set(te_vals))
            if set(te_vals) - set(tr_vals):
                print(f"  WARNING {dataset}: test has unseen classes {set(te_vals) - set(tr_vals)}", flush=True)
            label_mapping = {lbl: i for i, lbl in enumerate(uniq_all)}
            y_tr_np = np.array([label_mapping[v] for v in tr_vals], dtype=np.int64)
            y_te_np = np.array([label_mapping[v] for v in te_vals], dtype=np.int64)
            n_classes = len(uniq_all)
            class_labels = list(range(n_classes))
            counts = np.bincount(y_tr_np, minlength=n_classes)
            pcts = [f"class {c}: {int(counts[c])} ({100.0 * counts[c] / len(y_tr_np):.1f}%)" for c in range(n_classes)]
            class_dist_str = ", ".join(pcts)
        else:
            y_tr_np = pd.to_numeric(y_tr_s, errors="raise").to_numpy(dtype=np.float64)
            y_te_np = pd.to_numeric(y_te_s, errors="raise").to_numpy(dtype=np.float64)
            target_stats_str = (
                f"mean={float(np.mean(y_tr_np)):.4g}, std={float(np.std(y_tr_np)):.4g}, "
                f"min={float(np.min(y_tr_np)):.4g}, median={float(np.median(y_tr_np)):.4g}, "
                f"max={float(np.max(y_tr_np)):.4g}"
            )

        higher_is_better = eval_metric == "roc_auc"
        s_dummy = _compute_dummy(problem_type, y_tr_np, y_te_np, max(n_classes, 2))

        # Convert official TabArena metric_error to raw metric scale
        def _err_to_raw(err_val: float) -> float:
            return float(1.0 - err_val) if eval_metric == "roc_auc" else float(err_val)

        lgb_err = float(lgb_err_by_ds.get(dataset, float("nan")))
        best_err = float(best_err_by_ds.get(dataset, float("nan")))
        s_base_raw = _err_to_raw(lgb_err) if math.isfinite(lgb_err) else None
        s_ceil_raw = _err_to_raw(best_err) if math.isfinite(best_err) else None

        # Ensure Halo's validate_reward_anchors strict monotonicity (only affects Halo auxiliary norm_gain)
        if higher_is_better:
            s_base = s_base_raw if (s_base_raw is not None and s_base_raw > s_dummy + 1e-6) else s_dummy + 0.05
            s_ceil = s_ceil_raw if (s_ceil_raw is not None and s_ceil_raw > s_base + 1e-6) else min(1.0, s_base + 0.02)
            if s_ceil <= s_base:
                s_base = min(s_base, s_ceil - 1e-4)
        else:
            s_base = s_base_raw if (s_base_raw is not None and s_base_raw < s_dummy - 1e-6) else s_dummy * 0.85
            s_ceil = s_ceil_raw if (s_ceil_raw is not None and s_ceil_raw < s_base - 1e-6) else s_base * 0.90
            if s_ceil >= s_base:
                s_base = max(s_base, s_ceil + 1e-4)

        # Write task files
        tdir = TASKS_DIR / dataset
        ddir = tdir / "data"
        ddir.mkdir(parents=True, exist_ok=True)

        train_df = X_tr.copy()
        train_df[target_col] = y_tr_np
        train_df.to_csv(ddir / "train.csv", index=False)

        test_df = X_te.copy()
        test_df.insert(0, id_col, np.arange(len(test_df), dtype=np.int64))
        test_df.to_csv(ddir / "test_features.csv", index=False)

        if problem_type == "multiclass":
            prob_cols = [f"prob_{c}" for c in range(n_classes)]
            submission_cols = [id_col, *prob_cols]
            sub_data: dict[str, Any] = {id_col: np.arange(len(test_df), dtype=np.int64)}
            unif = 1.0 / n_classes
            for pc in prob_cols:
                sub_data[pc] = np.full(len(test_df), unif, dtype=np.float64)
            sample_sub = pd.DataFrame(sub_data)
        elif problem_type == "binary":
            submission_cols = [id_col, target_col]
            sample_sub = pd.DataFrame({
                id_col: np.arange(len(test_df), dtype=np.int64),
                target_col: np.full(len(test_df), float(np.mean(y_tr_np)), dtype=np.float64),
            })
        else:
            submission_cols = [id_col, target_col]
            sample_sub = pd.DataFrame({
                id_col: np.arange(len(test_df), dtype=np.int64),
                target_col: np.full(len(test_df), float(np.mean(y_tr_np)), dtype=np.float64),
            })
        sample_sub.to_csv(ddir / "sample_submission.csv", index=False)

        missing_frac = float(X_tr.isna().mean().mean()) if X_tr.size > 0 else 0.0
        problem_md = _build_problem_md(
            dataset=dataset,
            problem_type=problem_type,
            eval_metric=eval_metric,
            target_col=target_col,
            id_col=id_col,
            submission_cols=submission_cols,
            n_train=len(X_tr),
            n_test=len(X_te),
            n_features=len(feature_cols),
            n_classes=n_classes,
            missing_frac=missing_frac,
            class_dist_str=class_dist_str,
            target_stats_str=target_stats_str,
        )
        (tdir / "problem.md").write_text(problem_md, encoding="utf-8")

        # Save host-only ground truth outside workspace
        gt_path = GT_DIR / f"{dataset}_y_test.npy"
        np.save(gt_path, y_te_np.astype(np.float64))

        entry: dict[str, Any] = {
            "task_id": dataset,
            "dataset": dataset,
            "openml_tid": tid,
            "fold": 0,
            "repeat": 0,
            "suite_split": "tabarena_lite",
            "task_type": problem_type,
            "metric_name": eval_metric,
            "higher_is_better": higher_is_better,
            "id_col": id_col,
            "target_col": target_col,
            "submission_columns": submission_cols,
            "class_labels": class_labels,
            "n_classes": n_classes,
            "n_train": len(X_tr),
            "n_test": len(X_te),
            "n_features": len(feature_cols),
            "s_dummy": float(s_dummy),
            "s_base": float(s_base),
            "s_ceiling": float(s_ceil),
            "tabarena_lgb_default_error": lgb_err,
            "tabarena_best_error": best_err,
            "problem_md_path": str(tdir / "problem.md"),
            "y_test_path": str(gt_path),
            "file_paths": {
                "problem.md": str(tdir / "problem.md"),
                "data/train.csv": str(ddir / "train.csv"),
                "data/test_features.csv": str(ddir / "test_features.csv"),
                "data/sample_submission.csv": str(ddir / "sample_submission.csv"),
            },
        }
        manifest_entries.append(entry)
        print(
            f"  [{len(manifest_entries):2d}/51] {dataset:<44s} {problem_type:<10s} {eval_metric:<8s} "
            f"tr={len(X_tr):6d} te={len(X_te):5d} f={len(feature_cols):4d} "
            f"lgb_err={lgb_err:.4f} best_err={best_err:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    manifest_path = OUT_ROOT / "manifest.json"
    manifest_obj = {
        "name": "tabarena_lite_51_official_fold0",
        "openml_suite_id": 457,
        "fold": 0,
        "repeat": 0,
        "n_tasks": len(manifest_entries),
        "tasks": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    print(f"[3/3] DONE! Wrote {len(manifest_entries)} tasks to {manifest_path} in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
