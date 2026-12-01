#!/usr/bin/env python
"""Assemble 20 compact, real-world held-out ML competitions from ``TabArena/BeyondArena``.

Creates 10 non-IID (6 temporal-shift + 4 group-shift) and 10 diverse IID (imbalanced binary,
calibrated log-loss, multiclass, skewed regression) competitions sized to ~1,500-7,000 rows each
so 5-fold LightGBM finishes in <= 4 seconds per task.

Key guarantees:
  - Pins the exact HuggingFace dataset commit SHA (``source_revision``) in ``manifest.json``.
  - Stores all file paths strictly relative to the manifest directory (no absolute-path coupling).
  - Leak-free ceiling selection: model/blend weights are chosen strictly on training-only CV
    (chronological forward-chaining for temporal tasks, GroupKFold for group tasks, Stratified/KFold
    for IID) and the frozen ensemble is evaluated ONCE on ``y_test``.
  - Separates raw measured scores (``measured_dummy``, ``measured_base``, ``measured_ceiling``) from
    piecewise reward-shaping anchors (``s_dummy``, ``s_base``, ``s_ceiling``) and marks ``scoreable``.

Usage:
    # Step 1: fetch datasets & compute s_dummy (scoreable=false until baselines are computed)
    python scripts/prepare_tabarena_eval.py \\
        --output-dir /home/keith/halo-scratch/eval_datasets/real_world

    # Step 2: compute default LightGBM s_base and leak-free ensemble s_ceiling (scoreable=true)
    ~/venvs/ml_sandbox/bin/python scripts/prepare_tabarena_eval.py \\
        --output-dir /home/keith/halo-scratch/eval_datasets/real_world --baselines-only
"""

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

try:
    from huggingface_hub import HfApi, hf_hub_download
except ImportError:  # pragma: no cover - optional when running --baselines-only in ml_sandbox
    HfApi = None  # type: ignore[assignment]
    hf_hub_download = None  # type: ignore[assignment]

try:
    import lightgbm as lgb
except ImportError:  # pragma: no cover - optional when only downloading datasets
    lgb = None

try:
    import xgboost as xgb
except ImportError:  # pragma: no cover
    xgb = None

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
except ImportError:  # pragma: no cover
    CatBoostClassifier = None  # type: ignore[assignment]
    CatBoostRegressor = None  # type: ignore[assignment]

try:
    from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold
except ImportError:  # pragma: no cover
    GroupKFold = None  # type: ignore[assignment]
    KFold = None  # type: ignore[assignment]
    StratifiedKFold = None  # type: ignore[assignment]


BEYOND_ARENA_REPO = "TabArena/BeyondArena"
DEFAULT_OUTPUT_DIR = Path("/home/keith/halo-scratch/eval_datasets/real_world")
SEED = 42


@dataclass(frozen=True)
class TaskSpec:
    """Curated specification for one held-out real-world competition from BeyondArena."""

    dataset_name: str
    task_id: str
    suite_split: str  # "non_iid_temporal" | "non_iid_group" | "iid"
    metric: str  # roc_auc | pr_auc | log_loss | macro_f1 | rmse | rmsle
    max_train_rows: int = 5000
    max_test_rows: int = 2000
    max_features: int | None = None


CURATED_TASKS: tuple[TaskSpec, ...] = (
    # --- 10 Real-World Non-IID (6 Temporal Shift + 4 Group Shift) ---
    TaskSpec("mercedes_benz_greener_manufacturing", "rw_temp_mercedes_mfg", "non_iid_temporal", "rmse", 4000, 1500),
    TaskSpec("coffee_rating_prediction", "rw_temp_coffee_rating", "non_iid_temporal", "rmse", 4000, 1500),
    TaskSpec("ghanas_indigenous_intel", "rw_temp_ghana_climate", "non_iid_temporal", "macro_f1", 5000, 1500),
    TaskSpec("hotel_booking_demand", "rw_temp_hotel_bookings", "non_iid_temporal", "roc_auc", 5000, 2000),
    TaskSpec("kick", "rw_temp_kick_auction", "non_iid_temporal", "roc_auc", 5000, 2000),
    TaskSpec("anes_voting_2026", "rw_temp_anes_voting", "non_iid_temporal", "roc_auc", 4500, 1500, max_features=80),
    TaskSpec("cardiotocography", "rw_grp_cardiotocography", "non_iid_group", "macro_f1", 4000, 1500),
    TaskSpec("sat11_hand_algo_runtime", "rw_grp_sat11_runtime", "non_iid_group", "rmse", 4000, 1500),
    TaskSpec("musk", "rw_grp_musk_molecules", "non_iid_group", "roc_auc", 5000, 2000),
    TaskSpec("video_game_fps_prediction", "rw_grp_videogame_fps", "non_iid_group", "rmse", 4500, 1800),
    # --- 10 Real-World Diverse IID (Imbalanced, Calibrated, Multiclass, Regression) ---
    TaskSpec("seismic_bumps", "rw_iid_seismic_bumps", "iid", "pr_auc", 4000, 1500),
    TaskSpec("taiwanese_bankruptcy_prediction", "rw_iid_taiwan_bankruptcy", "iid", "pr_auc", 5000, 2500),
    TaskSpec("polish_companies_bankruptcy", "rw_iid_polish_bankruptcy", "iid", "roc_auc", 5000, 2000),
    TaskSpec("iranian_churn", "rw_iid_iranian_churn", "iid", "roc_auc", 4000, 1500),
    TaskSpec("marketing_campaign", "rw_iid_marketing_campaign", "iid", "log_loss", 4000, 1500),
    TaskSpec("homeq_default_prediction", "rw_iid_homeq_default", "iid", "roc_auc", 5000, 2000),
    TaskSpec("churn", "rw_iid_telecom_churn", "iid", "roc_auc", 5000, 2000),
    TaskSpec("predict_students_dropout_and_academic_success", "rw_iid_student_dropout", "iid", "macro_f1", 4000, 1500),
    TaskSpec("wine_quality", "rw_iid_wine_quality", "iid", "rmse", 5000, 2500),
    TaskSpec("miami_housing", "rw_iid_miami_housing", "iid", "rmsle", 4500, 2000),
)

HIGHER_IS_BETTER: dict[str, bool] = {
    "roc_auc": True,
    "pr_auc": True,
    "log_loss": False,
    "macro_f1": True,
    "rmse": False,
    "rmsle": False,
}


def evaluate_metric(metric_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Pure NumPy/SciPy metric evaluator matching ``halo.environments.tasks.ml_scientist.metrics``."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError(f"Invalid prediction shape {yp.shape} for target {yt.shape}")
    if not (np.all(np.isfinite(yt)) and np.all(np.isfinite(yp))):
        raise ValueError("Non-finite values in metric evaluation")

    if metric_name == "roc_auc":
        pos = yt > 0.5
        n_pos = int(np.sum(pos))
        n_neg = int(yt.size - n_pos)
        if n_pos == 0 or n_neg == 0:
            return 0.5
        ranks = rankdata(yp, method="average")
        return float((np.sum(ranks[pos]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))

    if metric_name == "pr_auc":
        y_bin = (yt > 0.5).astype(np.float64)
        n_pos = float(np.sum(y_bin))
        if n_pos <= 0.0:
            return 0.0
        order = np.argsort(-yp, kind="mergesort")
        yp_s = yp[order]
        y_s = y_bin[order]
        distinct = np.diff(yp_s) != 0
        thr_idx = np.r_[np.flatnonzero(distinct), y_s.size - 1]
        tps = np.cumsum(y_s)[thr_idx]
        fps = (thr_idx + 1).astype(np.float64) - tps
        precision = tps / (tps + fps)
        recall = tps / n_pos
        return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    if metric_name == "log_loss":
        y_bin = (yt > 0.5).astype(np.float64)
        probs = np.clip(yp, 1e-15, 1.0 - 1e-15)
        return float(-np.mean(y_bin * np.log(probs) + (1.0 - y_bin) * np.log(1.0 - probs)))

    if metric_name == "rmse":
        return float(np.sqrt(np.mean((yt - yp) ** 2)))

    if metric_name == "rmsle":
        return float(np.sqrt(np.mean((np.log1p(np.maximum(yt, 0.0)) - np.log1p(np.maximum(yp, 0.0))) ** 2)))

    if metric_name == "macro_f1":
        y_true_int = np.rint(yt).astype(np.int64)
        unique_true = np.unique(y_true_int)
        is_binary_true = unique_true.size <= 2 and bool(np.all(np.isin(unique_true, [0, 1])))
        is_discrete_pred = bool(np.all(np.isin(yp, [0.0, 1.0])))
        y_pred_int = (
            (yp >= 0.5).astype(np.int64) if (is_binary_true and not is_discrete_pred) else np.rint(yp).astype(np.int64)
        )
        classes = np.unique(np.concatenate([y_true_int, y_pred_int]))
        f1s = []
        for cls in classes:
            tp = int(np.sum((y_true_int == cls) & (y_pred_int == cls)))
            fp = int(np.sum((y_true_int != cls) & (y_pred_int == cls)))
            fn = int(np.sum((y_true_int == cls) & (y_pred_int != cls)))
            denom = 2 * tp + fp + fn
            f1s.append(0.0 if denom == 0 else (2.0 * tp) / denom)
        return float(np.mean(f1s)) if f1s else 0.0

    raise ValueError(f"Unsupported metric: {metric_name!r}")


def _resolve_beyond_arena_revision_and_prefixes(revision: str | None) -> tuple[str, dict[str, str]]:
    if HfApi is None:
        raise RuntimeError("huggingface_hub is required to fetch TabArena/BeyondArena datasets.")
    api = HfApi()
    info = api.dataset_info(BEYOND_ARENA_REPO, revision=revision)
    pinned_sha = str(info.sha)
    tree = list(api.list_repo_tree(BEYOND_ARENA_REPO, repo_type="dataset", revision=pinned_sha, recursive=True))
    prefixes = {
        item.path.split("/")[0]: item.path.rsplit("/", 1)[0] for item in tree if item.path.endswith("dataset.parquet")
    }
    return pinned_sha, prefixes


def _normalize_target(
    y_train_raw: pd.Series,
    y_test_raw: pd.Series,
    problem_type: str,
    metric: str,
) -> tuple[np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Map raw BeyondArena targets to clean numeric arrays compatible with MLScientist metrics."""
    if problem_type == "binary_classification":
        counts = y_train_raw.value_counts()
        if len(counts) != 2:
            raise ValueError(f"Expected 2 binary classes, got {len(counts)}: {counts.to_dict()}")
        pos_label = counts.index[-1]
        neg_label = counts.index[0]
        mapping = {str(neg_label): 0, str(pos_label): 1}
        y_tr = (y_train_raw == pos_label).astype(np.int64).to_numpy()
        y_te = (y_test_raw == pos_label).astype(np.int64).to_numpy()
        return (
            y_tr,
            y_te,
            "binary",
            {
                "class_labels": [0, 1],
                "class_names": [str(neg_label), str(pos_label)],
                "class_mapping": mapping,
                "num_classes": 2,
            },
        )

    if problem_type == "multiclass_classification":
        classes = sorted(y_train_raw.dropna().unique().tolist(), key=str)
        label_to_id = {lbl: idx for idx, lbl in enumerate(classes)}
        y_tr = y_train_raw.map(label_to_id).astype(np.int64).to_numpy()
        y_te_mapped = y_test_raw.map(label_to_id)
        if y_te_mapped.isna().any():
            raise ValueError("Test split contains unseen multiclass labels.")
        y_te = y_te_mapped.astype(np.int64).to_numpy()
        return (
            y_tr,
            y_te,
            "multiclass",
            {
                "class_labels": list(range(len(classes))),
                "class_names": [str(c) for c in classes],
                "class_mapping": {str(k): int(v) for k, v in label_to_id.items()},
                "num_classes": len(classes),
            },
        )

    y_tr = pd.to_numeric(y_train_raw, errors="coerce").astype(np.float64).to_numpy()
    y_te = pd.to_numeric(y_test_raw, errors="coerce").astype(np.float64).to_numpy()
    if metric == "rmsle":
        y_tr = np.maximum(y_tr, 0.0)
        y_te = np.maximum(y_te, 0.0)
    return (
        y_tr,
        y_te,
        "regression",
        {
            "class_labels": None,
            "class_names": None,
            "class_mapping": None,
            "num_classes": None,
        },
    )


def _subsample_split_indices(
    df: pd.DataFrame,
    train_idx: list[int],
    test_idx: list[int],
    spec: TaskSpec,
    target_col: str,
    time_col: str | None,
    group_col: str | None,
) -> tuple[list[int], list[int]]:
    """Deterministically cap train/test row counts while strictly preserving temporal or group shift."""
    rng = np.random.default_rng(SEED)

    if time_col and time_col in df.columns:
        tr_sub = df.iloc[train_idx][[time_col]].copy()
        tr_sub["_pos"] = train_idx
        tr_sorted = tr_sub.sort_values(time_col, kind="mergesort")["_pos"].tolist()
        te_sub = df.iloc[test_idx][[time_col]].copy()
        te_sub["_pos"] = test_idx
        te_sorted = te_sub.sort_values(time_col, kind="mergesort")["_pos"].tolist()
        return tr_sorted[-spec.max_train_rows :], te_sorted[: spec.max_test_rows]

    if group_col and group_col in df.columns:

        def _cap_by_group(indices: list[int], cap: int) -> list[int]:
            if len(indices) <= cap:
                return indices
            grp_series = df.iloc[indices][group_col]
            unique_groups = grp_series.dropna().unique().tolist()
            order = rng.permutation(len(unique_groups))
            chosen: list[int] = []
            grp_to_idx: dict[Any, list[int]] = {}
            for pos, gval in zip(indices, grp_series.tolist(), strict=True):
                grp_to_idx.setdefault(gval, []).append(pos)
            for oi in order:
                g = unique_groups[int(oi)]
                cand = grp_to_idx.get(g, [])
                if chosen and len(chosen) + len(cand) > cap:
                    continue
                chosen.extend(cand)
                if len(chosen) >= int(cap * 0.92):
                    break
            return chosen or indices[:cap]

        return _cap_by_group(train_idx, spec.max_train_rows), _cap_by_group(test_idx, spec.max_test_rows)

    def _cap_iid(indices: list[int], cap: int) -> list[int]:
        if len(indices) <= cap:
            return indices
        if spec.metric in ("roc_auc", "pr_auc", "log_loss", "macro_f1"):
            y_vals = df.iloc[indices][target_col].to_numpy()
            chosen: list[int] = []
            for cls in pd.unique(y_vals):
                cls_pos = [idx for idx, val in zip(indices, y_vals, strict=True) if val == cls]
                take = max(1, int(round(cap * len(cls_pos) / len(indices))))
                sel = rng.choice(cls_pos, size=min(len(cls_pos), take), replace=False).tolist()
                chosen.extend(int(x) for x in sel)
            rng.shuffle(chosen)
            return chosen[:cap]
        sel = rng.choice(indices, size=cap, replace=False).tolist()
        return [int(x) for x in sel]

    return _cap_iid(train_idx, spec.max_train_rows), _cap_iid(test_idx, spec.max_test_rows)


def _select_compact_features(
    train_df: pd.DataFrame,
    feature_cols: list[str],
    spec: TaskSpec,
    protected_cols: set[str],
) -> list[str]:
    """Optionally cap wide datasets using train-only missingness and cardinality (zero test peek)."""
    if spec.max_features is None or len(feature_cols) <= spec.max_features:
        return feature_cols
    kept = [c for c in feature_cols if c in protected_cols]
    remaining = [c for c in feature_cols if c not in protected_cols]
    scored = []
    for col in remaining:
        non_null = float(train_df[col].notna().mean())
        nunique = int(train_df[col].nunique(dropna=True))
        if nunique <= 1:
            continue
        scored.append((non_null, min(nunique, 50), col))
    scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
    budget = max(1, spec.max_features - len(kept))
    kept.extend(col for _, _, col in scored[:budget])
    return kept


def _compute_dummy_prediction(
    y_train: np.ndarray, task_type: str, metric: str, n_test: int
) -> tuple[np.ndarray, float]:
    """Return constant dummy prediction array for ``sample_submission.csv`` and scalar fill value."""
    if task_type == "binary":
        fill = float(np.mean(y_train))
        return np.full(n_test, fill, dtype=np.float64), fill
    if task_type == "multiclass":
        vals, counts = np.unique(y_train.astype(np.int64), return_counts=True)
        fill_int = int(vals[int(np.argmax(counts))])
        return np.full(n_test, fill_int, dtype=np.int64), float(fill_int)
    if metric == "rmsle":
        fill = float(np.expm1(np.mean(np.log1p(np.maximum(y_train, 0.0)))))
    else:
        fill = float(np.mean(y_train))
    return np.full(n_test, fill, dtype=np.float64), fill


def _render_problem_md(entry: dict[str, Any], feature_summary: list[str]) -> str:
    direction = "higher is better" if entry["higher_is_better"] else "lower is better"
    shift_desc = (
        f"Temporal split ordered by `{entry['time_col']}` (test rows occur later in time than training rows). "
        "Use time-aware validation rather than random shuffling to prevent temporal leakage."
        if entry["time_col"]
        else (
            f"Group-shifted split partitioned by `{entry['group_col']}` (test groups are unseen during training). "
            "Use GroupKFold on the group identifier so local CV mirrors unseen-group generalization."
            if entry["group_col"]
            else "Standard IID train/test split."
        )
    )
    pred_note = (
        "Submit predicted positive-class probabilities in `[0, 1]`."
        if entry["task_type"] == "binary"
        else (
            f"Submit predicted integer class IDs in `0..{entry['num_classes'] - 1}`."
            if entry["task_type"] == "multiclass"
            else "Submit predicted continuous numeric target values."
        )
    )
    lines = [
        f"# Competition: {entry['task_id']} ({entry['dataset_name']})",
        "",
        f"- **Domain**: {entry['domain']}",
        f"- **Task Type**: `{entry['task_type']}`",
        f"- **Target Column**: `{entry['target_col']}`",
        f"- **Evaluation Metric**: `{entry['metric_name']}` ({direction})",
        f"- **Split Structure**: {shift_desc}",
        f"- **Training Rows**: {entry['n_train']} | **Test Rows**: {entry['n_test']} | **Features**: {entry['n_features']}",
        "",
        "## Files",
        "- `data/train.csv`: labeled training data including the target column.",
        "- `data/test_features.csv`: unlabeled test features with an `id` column.",
        "- `data/sample_submission.csv`: template submission with columns `id," + entry["target_col"] + "`.",
        "",
        "## Submission Requirements",
        f"- Write predictions to `submission.csv` with exact columns `id,{entry['target_col']}` matching `data/test_features.csv` row order.",
        f"- {pred_note}",
        "- No NaN or infinite values allowed.",
        "",
        "## Feature Overview (First 15 Columns)",
        *feature_summary[:15],
        "",
    ]
    return "\n".join(lines)


def _prepare_single_task(spec: TaskSpec, prefix: str, revision: str, output_dir: Path) -> dict[str, Any]:
    if hf_hub_download is None:
        raise RuntimeError("huggingface_hub is required to download datasets.")

    tm_path = hf_hub_download(
        BEYOND_ARENA_REPO,
        f"{prefix}/task_metadata.predictive-ml-task-mold-v1.json",
        repo_type="dataset",
        revision=revision,
    )
    dm_path = hf_hub_download(
        BEYOND_ARENA_REPO, f"{prefix}/dataset_metadata.dataset-mold-v1.json", repo_type="dataset", revision=revision
    )
    em_path = hf_hub_download(
        BEYOND_ARENA_REPO,
        f"{prefix}/experiment_metadata.predictive-ml-splits-mold-v1.json",
        repo_type="dataset",
        revision=revision,
    )
    pq_path = hf_hub_download(BEYOND_ARENA_REPO, f"{prefix}/dataset.parquet", repo_type="dataset", revision=revision)

    tm = json.loads(Path(tm_path).read_text(encoding="utf-8"))
    dm = json.loads(Path(dm_path).read_text(encoding="utf-8"))
    em = json.loads(Path(em_path).read_text(encoding="utf-8"))
    df = pd.read_parquet(pq_path).reset_index(drop=True)

    target_col = str(tm["target_column_name"])
    problem_type = str(tm["problem_type"])
    time_col = tm.get("time_on")
    group_col = tm.get("group_on")

    raw_train_idx, raw_test_idx = em["splits"]["0"]["0"]
    valid_target = df[target_col].notna().to_numpy()
    raw_train_idx = [int(i) for i in raw_train_idx if valid_target[int(i)]]
    raw_test_idx = [int(i) for i in raw_test_idx if valid_target[int(i)]]

    train_idx, test_idx = _subsample_split_indices(
        df, raw_train_idx, raw_test_idx, spec, target_col, time_col, group_col
    )

    if "id" in df.columns and target_col != "id":
        df = df.rename(columns={"id": "orig_id"})
        if time_col == "id":
            time_col = "orig_id"
        if group_col == "id":
            group_col = "orig_id"

    feature_cols = [c for c in df.columns if c != target_col]
    train_raw = df.iloc[train_idx].reset_index(drop=True)
    test_raw = df.iloc[test_idx].reset_index(drop=True)

    protected = {c for c in (time_col, group_col) if c}
    feature_cols = _select_compact_features(train_raw, feature_cols, spec, protected)

    if group_col and group_col in feature_cols:
        tr_groups = set(train_raw[group_col].dropna().tolist())
        te_groups = set(test_raw[group_col].dropna().tolist())
        overlap = tr_groups & te_groups
        if overlap:
            test_raw = test_raw[~test_raw[group_col].isin(overlap)].reset_index(drop=True)

    y_tr, y_te, task_type, target_meta = _normalize_target(
        train_raw[target_col], test_raw[target_col], problem_type, spec.metric
    )

    train_out = train_raw[feature_cols].copy()
    train_out[target_col] = y_tr

    test_features = test_raw[feature_cols].copy()
    test_features.insert(0, "id", np.arange(len(test_features), dtype=np.int64))

    dummy_pred, dummy_fill = _compute_dummy_prediction(y_tr, task_type, spec.metric, len(y_te))
    measured_dummy = evaluate_metric(spec.metric, y_te, dummy_pred)
    sample_sub = pd.DataFrame({"id": np.arange(len(y_te), dtype=np.int64), target_col: dummy_pred})

    task_dir = output_dir / spec.task_id
    task_dir.mkdir(parents=True, exist_ok=True)
    train_out.to_csv(task_dir / "train.csv", index=False)
    test_features.to_csv(task_dir / "test_features.csv", index=False)
    sample_sub.to_csv(task_dir / "sample_submission.csv", index=False)
    np.save(task_dir / "y_test.npy", y_te)

    feat_lines = [
        f"- `{col}` (dtype=`{train_out[col].dtype}`, missing={train_out[col].isna().mean():.1%}, nunique={train_out[col].nunique(dropna=True)})"
        for col in feature_cols[:15]
    ]

    challenges: list[str] = []
    if spec.suite_split == "non_iid_temporal":
        challenges.append("temporal_shift")
    elif spec.suite_split == "non_iid_group":
        challenges.append("group_shift")
    else:
        challenges.append("iid_real_world")
    if task_type == "binary" and float(np.mean(y_tr)) < 0.12:
        challenges.append("class_imbalance")
    if spec.metric == "rmsle":
        challenges.append("skewed_target")

    # Strictly manifest-relative paths (zero absolute host paths, zero double-prefixing).
    rel_train = f"{spec.task_id}/train.csv"
    rel_test = f"{spec.task_id}/test_features.csv"
    rel_sample = f"{spec.task_id}/sample_submission.csv"
    rel_problem = f"{spec.task_id}/problem.md"
    rel_y_test = f"{spec.task_id}/y_test.npy"

    entry: dict[str, Any] = {
        "task_id": spec.task_id,
        "dataset_name": spec.dataset_name,
        "source_revision": revision,
        "suite_split": spec.suite_split,
        "tier": 2 if spec.suite_split.startswith("non_iid") else 1,
        "challenges": challenges,
        "domain": str(dm.get("domain_str", "unknown")),
        "source_dataset": str(dm.get("dataset_source", BEYOND_ARENA_REPO)),
        "source_url": str(dm.get("original_dataset_source_download_link", "")),
        "task_type": task_type,
        "metric": spec.metric,
        "metric_name": spec.metric,
        "higher_is_better": HIGHER_IS_BETTER[spec.metric],
        "target_col": target_col,
        "id_col": "id",
        "time_col": time_col if (time_col and time_col in feature_cols) else None,
        "group_col": group_col if (group_col and group_col in feature_cols) else None,
        "num_classes": target_meta["num_classes"],
        "class_labels": target_meta["class_labels"],
        "class_names": target_meta["class_names"],
        "class_mapping": target_meta["class_mapping"],
        "n_train": int(len(train_out)),
        "n_test": int(len(test_features)),
        "n_features": int(len(feature_cols)),
        "positive_rate": float(np.mean(y_tr)) if task_type == "binary" else None,
        "dummy_fill": dummy_fill,
        "measured_dummy": float(measured_dummy),
        "measured_base": None,
        "measured_ceiling": None,
        "ceiling_oof_cv": None,
        "ceiling_selected_blend": None,
        "baseline_cv_scheme": None,
        "ceiling_cv_scheme": None,
        "anchors_adjusted": False,
        "base_inverted_vs_dummy": False,
        "s_dummy": float(measured_dummy),
        "s_base": None,
        "s_ceiling": None,
        "scoreable": False,
        "lgbm_5fold_seconds": None,
        "task_dir": spec.task_id,
        "train_path": rel_train,
        "test_features_path": rel_test,
        "sample_submission_path": rel_sample,
        "problem_md_path": rel_problem,
        "y_test_path": rel_y_test,
        "file_paths": {
            "data/train.csv": rel_train,
            "data/test_features.csv": rel_test,
            "data/sample_submission.csv": rel_sample,
            "problem.md": rel_problem,
        },
    }
    (task_dir / "problem.md").write_text(_render_problem_md(entry, feat_lines), encoding="utf-8")
    return entry


def _encode_features(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    *,
    rich_features: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Deterministic feature preprocessing (fitted strictly on ``train_df``, never peeking at ``test_df``)."""
    x_tr = train_df[feature_cols].copy()
    x_te = test_df[feature_cols].copy()

    clean_names = {col: f"f_{idx}" for idx, col in enumerate(feature_cols)}
    x_tr = x_tr.rename(columns=clean_names)
    x_te = x_te.rename(columns=clean_names)

    extra_tr: dict[str, pd.Series] = {}
    extra_te: dict[str, pd.Series] = {}
    for col in list(x_tr.columns):
        s_tr = x_tr[col]
        s_te = x_te[col]
        if pd.api.types.is_bool_dtype(s_tr):
            x_tr[col] = s_tr.astype(np.float32)
            x_te[col] = s_te.astype(np.float32)
        elif pd.api.types.is_numeric_dtype(s_tr):
            x_tr[col] = pd.to_numeric(s_tr, errors="coerce").astype(np.float32)
            x_te[col] = pd.to_numeric(s_te, errors="coerce").astype(np.float32)
        else:
            if rich_features:
                dt_tr = pd.to_datetime(s_tr, errors="coerce", format="mixed")
                if dt_tr.notna().mean() > 0.8:
                    dt_te = pd.to_datetime(s_te, errors="coerce", format="mixed")
                    extra_tr[f"{col}_year"] = dt_tr.dt.year.astype(np.float32)
                    extra_te[f"{col}_year"] = dt_te.dt.year.astype(np.float32)
                    extra_tr[f"{col}_month"] = dt_tr.dt.month.astype(np.float32)
                    extra_te[f"{col}_month"] = dt_te.dt.month.astype(np.float32)
                    extra_tr[f"{col}_dow"] = dt_tr.dt.day_of_week.astype(np.float32)
                    extra_te[f"{col}_dow"] = dt_te.dt.day_of_week.astype(np.float32)
                    x_tr[col] = (dt_tr.astype("int64") // 10**9).astype(np.float32)
                    x_te[col] = (dt_te.astype("int64") // 10**9).astype(np.float32)
                    continue

            cats = pd.Index(s_tr.astype(str).unique())
            mapping = {cat: idx for idx, cat in enumerate(cats)}
            x_tr[col] = s_tr.astype(str).map(mapping).fillna(-1).astype(np.float32)
            x_te[col] = s_te.astype(str).map(mapping).fillna(-1).astype(np.float32)
            if rich_features:
                freq = s_tr.astype(str).value_counts(normalize=True)
                extra_tr[f"{col}_freq"] = s_tr.astype(str).map(freq).fillna(0.0).astype(np.float32)
                extra_te[f"{col}_freq"] = s_te.astype(str).map(freq).fillna(0.0).astype(np.float32)

    if rich_features:
        extra_tr["row_na_count"] = x_tr.isna().sum(axis=1).astype(np.float32)
        extra_te["row_na_count"] = x_te.isna().sum(axis=1).astype(np.float32)
    if extra_tr:
        x_tr = pd.concat([x_tr, pd.DataFrame(extra_tr, index=x_tr.index)], axis=1)
        x_te = pd.concat([x_te, pd.DataFrame(extra_te, index=x_te.index)], axis=1)
    return x_tr, x_te


def _make_temporal_forward_folds(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    task_type: str,
    time_col: str,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological forward-chaining validation splits strictly respecting ``time_col``."""
    order = np.argsort(train_df[time_col].to_numpy(), kind="mergesort")
    blocks = np.array_split(order, n_splits + 1)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    expected_classes = set(np.unique(y_train)) if task_type in ("binary", "multiclass") else None
    for k in range(n_splits):
        tr_idx = np.concatenate(blocks[: k + 1])
        va_idx = blocks[k + 1]
        if va_idx.size == 0 or tr_idx.size == 0:
            continue
        if expected_classes is not None and set(np.unique(y_train[tr_idx])) != expected_classes:
            # Skip early prefix folds that do not yet contain all training classes.
            continue
        folds.append((tr_idx, va_idx))
    if not folds:
        split_pt = max(1, int(0.8 * len(order)))
        folds = [(order[:split_pt], order[split_pt:])]
    return folds


def _make_split_honest_folds(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    task_type: str,
    time_col: str | None,
    group_col: str | None,
    *,
    honest: bool,
    n_splits: int = 5,
) -> tuple[str, list[tuple[np.ndarray, np.ndarray]]]:
    if KFold is None or StratifiedKFold is None or GroupKFold is None:
        raise RuntimeError("scikit-learn is required for --compute-baselines.")
    if honest and time_col and time_col in train_df.columns:
        return "temporal_forward_chain", _make_temporal_forward_folds(train_df, y_train, task_type, time_col, n_splits)
    if honest and group_col and group_col in train_df.columns:
        groups = train_df[group_col].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        if n_groups >= n_splits:
            return "group_kfold", list(GroupKFold(n_splits=n_splits).split(train_df, y_train, groups))
    if task_type in ("binary", "multiclass"):
        min_count = int(pd.Series(y_train).value_counts().min())
        splits = max(2, min(n_splits, min_count))
        scheme = "stratified_kfold" if honest else "default_5fold_naive"
        return scheme, list(StratifiedKFold(n_splits=splits, shuffle=True, random_state=SEED).split(train_df, y_train))
    scheme = "kfold" if honest else "default_5fold_naive"
    return scheme, list(KFold(n_splits=n_splits, shuffle=True, random_state=SEED).split(train_df))


def _fit_cv_family(
    family: str,
    x_tr: pd.DataFrame,
    y_tr: np.ndarray,
    x_te: pd.DataFrame,
    folds: list[tuple[np.ndarray, np.ndarray]],
    task_type: str,
    metric: str,
    num_classes: int | None,
    *,
    tuned: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Fit ``family`` across ``folds``, returning ``(oof_preds, oof_mask, test_preds)`` without touching ``y_test``."""
    log_target = task_type == "regression" and metric == "rmsle"
    y_fit = np.log1p(np.maximum(y_tr, 0.0)) if log_target else y_tr

    if family == "lgbm":
        if lgb is None:
            raise RuntimeError("lightgbm is required for --compute-baselines.")
        params: dict[str, Any] = {
            "n_estimators": 350 if tuned else 200,
            "learning_rate": 0.04 if tuned else 0.05,
            "num_leaves": 63 if tuned else 31,
            "subsample_for_bin": 50000,
            "colsample_bytree": 0.8 if tuned else 1.0,
            "subsample": 0.8 if tuned else 1.0,
            "subsample_freq": 1 if tuned else 0,
            "min_child_samples": 15 if tuned else 20,
            "random_state": SEED + (100 if tuned else 0),
            "n_jobs": 4,
            "verbose": -1,
        }

        def _make_model():
            if task_type == "multiclass":
                return lgb.LGBMClassifier(objective="multiclass", num_class=num_classes, **params)
            if task_type == "binary":
                return lgb.LGBMClassifier(objective="binary", **params)
            return lgb.LGBMRegressor(objective="regression", **params)

    elif family == "xgb":
        if xgb is None:
            return None
        params = {
            "n_estimators": 300,
            "learning_rate": 0.04,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "tree_method": "hist",
            "random_state": SEED + 7,
            "n_jobs": 4,
            "verbosity": 0,
        }

        def _make_model():
            if task_type == "multiclass":
                return xgb.XGBClassifier(objective="multi:softprob", num_class=num_classes, **params)
            if task_type == "binary":
                return xgb.XGBClassifier(objective="binary:logistic", **params)
            return xgb.XGBRegressor(objective="reg:squarederror", **params)

    elif family == "catboost":
        if CatBoostClassifier is None or CatBoostRegressor is None:
            return None
        params = {
            "iterations": 350,
            "learning_rate": 0.05,
            "depth": 6,
            "random_seed": SEED + 13,
            "thread_count": 4,
            "verbose": 0,
            "allow_writing_files": False,
        }

        def _make_model():
            if task_type == "multiclass":
                return CatBoostClassifier(loss_function="MultiClass", classes_count=num_classes, **params)
            if task_type == "binary":
                return CatBoostClassifier(loss_function="Logloss", **params)
            return CatBoostRegressor(loss_function="RMSE", **params)

    else:
        raise ValueError(f"Unknown model family: {family!r}")

    oof_mask = np.zeros(len(x_tr), dtype=bool)
    if task_type == "multiclass":
        assert num_classes is not None
        oof = np.zeros((len(x_tr), num_classes), dtype=np.float64)
        test_preds = np.zeros((len(x_te), num_classes), dtype=np.float64)
        for tr_i, va_i in folds:
            model = _make_model()
            model.fit(x_tr.iloc[tr_i], y_fit[tr_i])
            oof[va_i] = model.predict_proba(x_tr.iloc[va_i])
            oof_mask[va_i] = True
            test_preds += model.predict_proba(x_te) / len(folds)
        return oof, oof_mask, test_preds

    oof_1d = np.zeros(len(x_tr), dtype=np.float64)
    test_1d = np.zeros(len(x_te), dtype=np.float64)
    for tr_i, va_i in folds:
        model = _make_model()
        model.fit(x_tr.iloc[tr_i], y_fit[tr_i])
        if task_type == "binary":
            va_p = model.predict_proba(x_tr.iloc[va_i])[:, 1]
            te_p = model.predict_proba(x_te)[:, 1]
        else:
            va_raw = model.predict(x_tr.iloc[va_i])
            te_raw = model.predict(x_te)
            va_p = np.expm1(np.maximum(va_raw, 0.0)) if log_target else va_raw
            te_p = np.expm1(np.maximum(te_raw, 0.0)) if log_target else te_raw
        oof_1d[va_i] = va_p
        oof_mask[va_i] = True
        test_1d += te_p / len(folds)
    return oof_1d, oof_mask, test_1d


def _score_predictions(preds: np.ndarray, y_true: np.ndarray, task_type: str, metric: str) -> float:
    if task_type == "multiclass":
        return evaluate_metric(metric, y_true, np.argmax(preds, axis=1))
    return evaluate_metric(metric, y_true, preds)


def _select_oof_blend(
    family_names: list[str],
    oofs: list[np.ndarray],
    oof_mask: np.ndarray,
    y_tr: np.ndarray,
    task_type: str,
    metric: str,
    higher_is_better: bool,
) -> tuple[dict[str, float], float]:
    """Select ensemble weights strictly on training-only OOF CV (never touches ``y_test``)."""
    n_f = len(family_names)
    weight_candidates: list[tuple[float, ...]] = []
    if n_f == 1:
        weight_candidates.append((1.0,))
    elif n_f == 2:
        for w0 in (1.0, 0.75, 0.5, 0.25, 0.0):
            weight_candidates.append((w0, 1.0 - w0))
    else:
        grid = (0.0, 0.25, 0.5, 0.75, 1.0)
        for w0 in grid:
            for w1 in grid:
                w2 = round(1.0 - w0 - w1, 6)
                if w2 >= -1e-9 and w2 <= 1.0 + 1e-9:
                    weight_candidates.append((w0, w1, max(0.0, w2)))
        weight_candidates.append(tuple(1.0 / n_f for _ in range(n_f)))

    best_score = -math.inf if higher_is_better else math.inf
    best_weights = weight_candidates[0]
    y_val = y_tr[oof_mask]
    for weights in weight_candidates:
        blended = sum(w * o[oof_mask] for w, o in zip(weights, oofs, strict=True) if w > 0.0)
        score = _score_predictions(blended, y_val, task_type, metric)
        improved = score > best_score if higher_is_better else score < best_score
        if improved:
            best_score = score
            best_weights = weights

    weight_map = {name: round(float(w), 4) for name, w in zip(family_names, best_weights, strict=True)}
    return weight_map, float(best_score)


def _resolve_entry_path(manifest_dir: Path, raw_path: str) -> Path:
    p = Path(raw_path)
    return p if p.is_absolute() else (manifest_dir / p).resolve()


def compute_baselines_for_entry(entry: dict[str, Any], manifest_dir: Path) -> dict[str, Any]:
    """Compute default 5-fold LightGBM ``measured_base`` and leak-free CV-selected ``measured_ceiling``."""
    train_df = pd.read_csv(_resolve_entry_path(manifest_dir, entry["train_path"]))
    test_df = pd.read_csv(_resolve_entry_path(manifest_dir, entry["test_features_path"]))
    y_te = np.load(_resolve_entry_path(manifest_dir, entry["y_test_path"]))

    target_col = entry["target_col"]
    task_type = entry["task_type"]
    metric = entry.get("metric_name") or entry["metric"]
    num_classes = entry["num_classes"]
    higher_is_better = bool(entry["higher_is_better"])
    feature_cols = [c for c in train_df.columns if c != target_col]
    y_tr = train_df[target_col].to_numpy()

    # 1. Default 5-fold LightGBM baseline (timed, scored once on y_test).
    t0 = time.perf_counter()
    x_tr_base, x_te_base = _encode_features(train_df, test_df, feature_cols, rich_features=False)
    base_scheme, base_folds = _make_split_honest_folds(
        train_df, y_tr, task_type, entry.get("time_col"), entry.get("group_col"), honest=False, n_splits=5
    )
    base_res = _fit_cv_family(
        "lgbm", x_tr_base, y_tr, x_te_base, base_folds, task_type, metric, num_classes, tuned=False
    )
    assert base_res is not None
    lgbm_seconds = time.perf_counter() - t0
    measured_base = _score_predictions(base_res[2], y_te, task_type, metric)

    # 2. Leak-free multi-family ceiling: fit & select blend strictly on split-honest training CV, score ONCE on y_test.
    x_tr_rich, x_te_rich = _encode_features(train_df, test_df, feature_cols, rich_features=True)
    ceil_scheme, rich_folds = _make_split_honest_folds(
        train_df, y_tr, task_type, entry.get("time_col"), entry.get("group_col"), honest=True, n_splits=5
    )

    family_names: list[str] = []
    family_oofs: list[np.ndarray] = []
    family_tests: list[np.ndarray] = []
    shared_oof_mask: np.ndarray | None = None

    for family, tuned in (("lgbm", True), ("xgb", True), ("catboost", True)):
        res = _fit_cv_family(
            family, x_tr_rich, y_tr, x_te_rich, rich_folds, task_type, metric, num_classes, tuned=tuned
        )
        if res is None:
            continue
        oof_p, mask_p, te_p = res
        family_names.append(family)
        family_oofs.append(oof_p)
        family_tests.append(te_p)
        shared_oof_mask = mask_p if shared_oof_mask is None else (shared_oof_mask & mask_p)

    assert shared_oof_mask is not None and bool(shared_oof_mask.any())
    selected_blend, ceiling_oof_cv = _select_oof_blend(
        family_names, family_oofs, shared_oof_mask, y_tr, task_type, metric, higher_is_better
    )
    frozen_test_pred = sum(
        selected_blend[name] * te_p
        for name, te_p in zip(family_names, family_tests, strict=True)
        if selected_blend[name] > 0.0
    )
    measured_ceiling = _score_predictions(frozen_test_pred, y_te, task_type, metric)

    # Separate honest measurements from reward-shaping anchors, handling ties/inversions cleanly.
    sign = 1.0 if higher_is_better else -1.0
    measured_dummy = float(entry.get("measured_dummy", entry["s_dummy"]))
    s_dummy = measured_dummy
    s_base = float(measured_base)
    base_inverted = False
    anchors_adjusted = False

    eps_base = max(1e-4, 0.01 * abs(s_dummy))
    if sign * s_base <= sign * s_dummy + 1e-9:
        base_inverted = True
        anchors_adjusted = True
        s_base = s_dummy + sign * eps_base
        if metric in ("roc_auc", "pr_auc", "macro_f1"):
            s_base = min(0.995, s_base)
        if metric in ("log_loss", "rmse", "rmsle"):
            s_base = max(1e-5, s_base)

    min_headroom = max(0.015 * abs(s_base - s_dummy), 0.005 if higher_is_better else 0.01 * max(abs(s_base), 1e-3))
    if sign * measured_ceiling <= sign * s_base + min_headroom:
        anchors_adjusted = True
        s_ceiling = s_base + sign * min_headroom
    else:
        s_ceiling = float(measured_ceiling) + sign * 0.15 * abs(measured_ceiling - s_base)

    if metric in ("roc_auc", "pr_auc", "macro_f1"):
        s_ceiling = min(0.999, s_ceiling)
    if metric in ("log_loss", "rmse", "rmsle"):
        s_ceiling = max(1e-6, s_ceiling)

    strictly_ordered = (sign * s_dummy) < (sign * s_base) < (sign * s_ceiling)
    scoreable = bool(
        math.isfinite(s_dummy) and math.isfinite(s_base) and math.isfinite(s_ceiling) and strictly_ordered
    )

    updated = dict(entry)
    updated["measured_dummy"] = float(measured_dummy)
    updated["measured_base"] = float(measured_base)
    updated["measured_ceiling"] = float(measured_ceiling)
    updated["ceiling_oof_cv"] = float(ceiling_oof_cv)
    updated["ceiling_selected_blend"] = selected_blend
    updated["baseline_cv_scheme"] = base_scheme
    updated["ceiling_cv_scheme"] = ceil_scheme
    updated["anchors_adjusted"] = anchors_adjusted
    updated["base_inverted_vs_dummy"] = base_inverted
    updated["s_dummy"] = float(s_dummy)
    updated["s_base"] = float(s_base)
    updated["s_ceiling"] = float(s_ceiling)
    updated["scoreable"] = scoreable
    updated["lgbm_5fold_seconds"] = round(float(lgbm_seconds), 3)
    return updated


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare 20 real-world TabArena/BeyondArena ML eval tasks.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for eval tasks.")
    parser.add_argument(
        "--revision",
        default=None,
        help="Optional explicit TabArena/BeyondArena HF git commit SHA (defaults to current main SHA, pinned in manifest).",
    )
    parser.add_argument(
        "--compute-baselines",
        action="store_true",
        help="Compute 5-fold LightGBM s_base and leak-free CV-selected ensemble s_ceiling after downloading.",
    )
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help="Skip downloading and compute/update s_base and s_ceiling on an existing manifest.json.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of tasks (0 = all 20).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir: Path = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    source_revision: str | None = None

    if args.baselines_only:
        if not manifest_path.exists():
            raise SystemExit(f"Manifest not found at {manifest_path}; run without --baselines-only first.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        source_revision = manifest.get("source_revision")
        entries = manifest["tasks"]
    else:
        source_revision, prefixes = _resolve_beyond_arena_revision_and_prefixes(args.revision)
        specs = CURATED_TASKS[: args.limit] if args.limit > 0 else CURATED_TASKS
        entries = []
        for idx, spec in enumerate(specs, start=1):
            if spec.dataset_name not in prefixes:
                raise RuntimeError(
                    f"Dataset {spec.dataset_name!r} not found in {BEYOND_ARENA_REPO}@{source_revision}."
                )
            entry = _prepare_single_task(spec, prefixes[spec.dataset_name], source_revision, output_dir)
            print(
                f"[{idx:02d}/{len(specs)}] {entry['task_id']:28s} split={entry['suite_split']:16s} "
                f"rows={entry['n_train']}+{entry['n_test']:4d} cols={entry['n_features']:3d} "
                f"metric={entry['metric_name']:8s} dummy={entry['measured_dummy']:.4f}"
            )
            entries.append(entry)

    if args.compute_baselines or args.baselines_only:
        updated_entries = []
        for idx, entry in enumerate(entries, start=1):
            upd = compute_baselines_for_entry(entry, output_dir)
            assert upd["scoreable"], f"Anchors not strictly ordered for {upd['task_id']}: {upd}"
            print(
                f"[base {idx:02d}/{len(entries)}] {upd['task_id']:28s} metric={upd['metric_name']:8s} "
                f"dummy={upd['measured_dummy']:.4f} base={upd['measured_base']:.4f} "
                f"ceil_meas={upd['measured_ceiling']:.4f} (oof={upd['ceiling_oof_cv']:.4f}, {upd['ceiling_cv_scheme']}) "
                f"lgbm_5f={upd['lgbm_5fold_seconds']:.2f}s"
            )
            updated_entries.append(upd)
        entries = updated_entries

    all_scoreable = bool(entries) and all(bool(e.get("scoreable")) for e in entries)
    manifest = {
        "suite": "real_world_tabarena_beyondarena",
        "source_repo": BEYOND_ARENA_REPO,
        "source_revision": source_revision,
        "seed": SEED,
        "scoreable": all_scoreable,
        "num_tasks": len(entries),
        "num_non_iid": sum(1 for e in entries if e["suite_split"].startswith("non_iid")),
        "num_iid": sum(1 for e in entries if e["suite_split"] == "iid"),
        "tasks": entries,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"\nWrote manifest (scoreable={all_scoreable}, rev={source_revision}) with {len(entries)} tasks to {manifest_path}"
    )


if __name__ == "__main__":
    main()
