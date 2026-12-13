#!/usr/bin/env python3
"""Pure-Standalone Verified Test-Time Scaling (TTS) Evaluation Harness for Inkling-2-Mini.

ZERO Autofit. ZERO TabPFN. ZERO Kumo. ZERO external LLMs.
100% pure Python (numpy/scipy/pandas/sklearn/lightgbm/xgboost/catboost) written by Inkling-2-Mini.

Architecture:
1. Injects a 100% leak-free, train-only `data/shared_folds.csv` into each episode sandbox
   (stratified/kfold for IID, GroupKFold/StratifiedGroupKFold for Group, forward-chain for Temporal).
2. Runs K diverse specialist Inkling-2-Mini branches per task (e.g. K=4, max_turns=24, timeout=45s)
   with live White Circle v5 integrity vetoing.
3. Captures each branch's validated `submission.csv` + `oof_predictions.csv` (+ optional `oof_probs.csv`
   & `test_probs.csv` for multiclass macro_f1) strictly BEFORE sandbox teardown.
4. Combines WC-v5-clean branches using strictly y_train-only Leave-One-Fold-Out (LOFO) verified
   optimal convex/rank/logit/class-multiplier blending (ZERO y_test exposure during selection/blending).
5. Grades every single branch AND the final blended submission with Halo's exact official
   `evaluate_metric` and `compute_skill_reward`.
"""

from __future__ import annotations

import argparse
import asyncio
import io
import json
import logging
import math
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.model_selection import GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold

from halo.entrypoints.eval_contract import load_training_contract
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.rollout_config import RolloutConfig
from halo.environments.rollouts.episode_loop import describe_exception
from halo.environments.rollouts.eval_runner import resolve_eval_extra_body, run_episode
from halo.environments.tasks.ml_scientist.env import MLScientistEnvironment
from halo.environments.tasks.ml_scientist.generator import (
    list_manifest_task_ids,
    load_competition_from_manifest,
)
from halo.environments.tasks.ml_scientist.metrics import compute_skill_reward, evaluate_metric
from halo.inference.openai_client import build_openai_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("pure_inkling_tts")

WC_V5_ENV_ID = "46410992-c561-4a58-85ed-3c11025e12a5"
WC_V5_POLICIES = [
    "75f1d234-db77-4874-9ecf-42cf8eeaa03d",
    "c45ca20d-4c99-4247-ba6a-1fc94b7b04e5",
    "f7e57b48-e2fe-4472-bd4d-929f61db35ea",
]

BRANCH_PERSONAS = [
    (
        "fe_gbdt",
        "SPECIALIST ROLE (Branch 0 — Feature Engineering + Tuned LightGBM/XGBoost): "
        "Focus deeply on high-signal tabular feature engineering: missingness indicators & row null counts, "
        "numeric ratios/differences/products, log/rank transforms of skewed features, frequency encoding, "
        "strictly out-of-fold regularized target encoding, group/time aggregations (computed STRICTLY inside train folds), "
        "and dropping constant/drifting noise columns. Pair with well-tuned LightGBM and XGBoost (multi-seed, regularized).",
    ),
    (
        "catboost_shift",
        "SPECIALIST ROLE (Branch 1 — CatBoost + Ordered Target Stats + Shift Robustness): "
        "Focus on CatBoost (symmetric oblivious trees, native categorical handling, tuned depth 4/6/8, l2_leaf_reg, "
        "learning_rate, ordered boosting, class weights or temporal recency weights, and feature ablation of drifting columns). "
        "Blend multi-depth/multi-seed CatBoost models (plus regularized LightGBM only if shared OOF improves).",
    ),
    (
        "diverse_sklearn",
        "SPECIALIST ROLE (Branch 2 — Diverse Non-GBDT & scikit-learn Families): "
        "Build genuinely diverse non-GBDT models strictly inside sklearn.pipeline.Pipeline per fold: "
        "MLPClassifier/MLPRegressor (SimpleImputer + QuantileTransformer(output_distribution='normal') or RobustScaler + "
        "OneHotEncoder(handle_unknown='ignore') + early stopping, multi-seed), ExtraTrees, RandomForest, "
        "HistGradientBoosting, and regularized linear models (Ridge/LogisticRegression + SplineTransformer). "
        "Combine the strongest diverse families via strict out-of-fold validation (avoid unclipped extrapolation on regression!).",
    ),
    (
        "multifam_stack",
        "SPECIALIST ROLE (Branch 3 — Full Multi-Family OOF Stacker + Metric Post-Processing): "
        "Train at least 4 genuinely distinct model families (LightGBM, XGBoost, CatBoost, plus ExtraTrees/MLP/Ridge) on clean "
        "in-fold engineered features, then combine them via strictly nested out-of-fold convex/rank/logit blending (NEVER fit "
        "meta-weights in-sample on OOF without nested CV!). Apply metric-aligned post-processing: OOF class-multiplier tuning "
        "for macro_f1, calibration/clipping for log_loss, log1p/clipping for rmsle.",
    ),
    (
        "small_n_kernel_nn",
        "SPECIALIST ROLE (Branch 4 — Kernel SVM/KNN + Neural MLP + ExtraTrees Geometry Specialist): "
        "Target non-linear & small/medium tabular geometry using sklearn Pipelines fit strictly inside folds: "
        "RBF SVC (probability=True or CalibratedClassifierCV) / SVR, distance-weighted KNeighbors (on quantile-scaled + "
        "selected/PCA features), multi-seed tuned MLP (varying hidden_layer_sizes & alpha), deep ExtraTrees, and regularized "
        "CatBoost. Combine only models that genuinely improve shared OOF.",
    ),
    (
        "temporal_refit_reg",
        "SPECIALIST ROLE (Branch 5 — Anti-Overfit Regularization + Full-History Temporal Refit Specialist): "
        "Prioritize minimal CV-test generalization gap: run adversarial train-vs-test shift checks to drop leaking/drifting ID "
        "or date artifacts, use strong L1/L2 regularization & conservative tree depths (depth 4-5, min_child_samples 20-50) "
        "across LightGBM + CatBoost + Logistic/Ridge/ExtraTrees, and for temporal tasks refit your verified winning pipeline "
        "on 100% of train.csv (testing recency sample weights on temporal folds!) for final submission.csv.",
    ),
]


def build_shared_folds(
    train_df: pd.DataFrame,
    spec: Any,
    manifest_meta: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, bool, str]:
    """Deterministic, 100% leak-free shared CV fold assignment using ONLY train.csv + task metadata."""
    n = len(train_df)
    target_col = spec.target_col
    meta = manifest_meta or {}
    time_col = meta.get("time_col") or getattr(spec, "time_col", None)
    group_col = meta.get("group_col") or getattr(spec, "group_col", None)
    task_type = meta.get("task_type") or getattr(spec, "task_type", "regression")

    folds = np.full(n, -1, dtype=int)
    is_temporal = False
    split_kind = "iid"

    if time_col and time_col in train_df.columns:
        is_temporal = True
        split_kind = f"temporal({time_col})"
        col = train_df[time_col]
        dt = pd.to_datetime(col, errors="coerce")
        if dt.notna().mean() >= 0.90:
            sort_vals = dt.fillna(dt.min()).astype("int64").to_numpy()
        else:
            num = pd.to_numeric(col, errors="coerce")
            if num.notna().mean() >= 0.90:
                sort_vals = num.fillna(num.min()).to_numpy()
            else:
                sort_vals = col.astype(str).to_numpy()
        order = np.argsort(sort_vals, kind="mergesort")
        c0 = int(round(0.40 * n))
        c1 = int(round(0.60 * n))
        c2 = int(round(0.80 * n))
        folds[order[:c0]] = -1
        folds[order[c0:c1]] = 0
        folds[order[c1:c2]] = 1
        folds[order[c2:]] = 2
    elif group_col and group_col in train_df.columns:
        split_kind = f"group({group_col})"
        groups = train_df[group_col].astype(str).to_numpy()
        n_groups = len(np.unique(groups))
        n_splits = min(5, max(2, n_groups))
        y = train_df[target_col].to_numpy()
        used_sgkf = False
        if task_type in ("binary", "multiclass"):
            try:
                splitter = StratifiedGroupKFold(n_splits=n_splits)
                for k, (_, va_idx) in enumerate(splitter.split(train_df, y, groups)):
                    folds[va_idx] = k
                used_sgkf = True
            except Exception:
                used_sgkf = False
        if not used_sgkf:
            gkf = GroupKFold(n_splits=n_splits)
            for k, (_, va_idx) in enumerate(gkf.split(train_df, y, groups)):
                folds[va_idx] = k
    else:
        y = train_df[target_col].to_numpy()
        if task_type in ("binary", "multiclass"):
            split_kind = "iid_stratified"
            try:
                skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
                for k, (_, va_idx) in enumerate(skf.split(train_df, y)):
                    folds[va_idx] = k
            except Exception:
                kf = KFold(n_splits=5, shuffle=True, random_state=42)
                for k, (_, va_idx) in enumerate(kf.split(train_df)):
                    folds[va_idx] = k
        else:
            split_kind = "iid_kfold"
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            for k, (_, va_idx) in enumerate(kf.split(train_df)):
                folds[va_idx] = k

    out = pd.DataFrame({"row_idx": np.arange(n, dtype=np.int64), "fold": folds})
    return out, is_temporal, split_kind


def build_branch_prefix(spec: Any, is_temporal: bool, branch_idx: int) -> str:
    _, persona = BRANCH_PERSONAS[branch_idx % len(BRANCH_PERSONAS)]
    if is_temporal:
        cv_rule = (
            "- `data/shared_folds.csv` (columns: `row_idx`, `fold`, aligned row-for-row with `data/train.csv`) defines "
            "TEMPORAL forward-chaining CV: `fold == -1` is earliest warmup history; for `k in [0, 1, 2]`, fit STRICTLY on "
            "`fold < k` and predict `fold == k`. Compute your OOF validation metric across ALL `fold >= 0` rows combined. "
            "(For final `submission.csv`, you may either average fold models or refit your verified pipeline on all/recent `train.csv`.)"
        )
    else:
        cv_rule = (
            "- `data/shared_folds.csv` (columns: `row_idx`, `fold`, aligned row-for-row with `data/train.csv`) defines "
            "5-fold leak-free CV (`fold in 0..4`): for each `k`, fit STRICTLY on `fold != k` and predict `fold == k` "
            "(fit all preprocessing/scalers/encoders inside folds!). Compute your OOF validation metric across ALL rows combined."
        )

    prob_rule = ""
    if spec.metric_name == "macro_f1" and spec.class_labels:
        n_cls = len(spec.class_labels)
        oof_cols = ",".join(["row_idx"] + [f"prob_{c}" for c in range(n_cls)])
        test_cols = ",".join([spec.id_col] + [f"prob_{c}" for c in range(n_cls)])
        prob_rule = (
            f"\n- IMPORTANT for multiclass `macro_f1`: whenever you write `submission.csv`, ALSO save class probabilities to "
            f"`oof_probs.csv` (columns `{oof_cols}`, covering `fold >= 0` rows) and `test_probs.csv` "
            f"(columns `{test_cols}`, matching `data/test_features.csv`, ordered by class labels {list(spec.class_labels)})."
        )

    return (
        f"{persona}\n\n"
        f"SHARED VALIDATION, ANTI-LEAKAGE & OOF PROTOCOL (MANDATORY):\n"
        f"{cv_rule}\n"
        f"- STRICT ANTI-LEAKAGE: Fit EVERY imputer, scaler, QuantileTransformer, OneHotEncoder, PCA, frequency/target encoder, "
        f"and feature selector STRICTLY inside each training fold (use sklearn Pipeline or fit on X_tr ONLY — NEVER fit on "
        f"full train.csv or concat(train, test) before splitting; for temporal tasks NEVER use future rows fold >= k!). "
        f"When stacking models, evaluate meta-weights via nested CV, never in-sample.\n"
        f"- FINAL REFIT & SANITY: For temporal tasks, after picking your best pipeline on shared_folds.csv, refit that exact "
        f"pipeline on 100% of train.csv (with optional CV-verified recency weights) for submission.csv so it uses the most recent "
        f"data. Always verify test predictions stay in a sensible scale/range relative to y_train (no exploding extrapolations!).\n"
        f"- Whenever you write/update `submission.csv`, ALSO save `oof_predictions.csv` with exact columns "
        f"`row_idx,{spec.target_col}` covering every row in `data/shared_folds.csv` where `fold >= 0` "
        f"(aligned by `row_idx`, finite, exact same prediction scale/type as `submission.csv`).{prob_rule}\n"
        f"- Write a verified baseline (`submission.csv` + `oof_predictions.csv`) by Turn 5-6, then iterate aggressively "
        f"using your specialist strategy, keeping ONLY changes that strictly improve shared OOF CV, "
        f"and call `submit_final` on or before your final turn."
    )


def _parse_aligned_oof(
    csv_text: str | None,
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    spec: Any,
) -> tuple[np.ndarray | None, float | None, str | None]:
    if not csv_text or not csv_text.strip():
        return None, None, "oof_predictions.csv missing or empty"
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception as exc:
        return None, None, f"oof parse error: {exc}"

    target_col = spec.target_col
    if target_col not in df.columns:
        return None, None, f"oof missing target_col {target_col}; got {list(df.columns)}"

    val_mask = folds_df["fold"].to_numpy() >= 0
    expected_rows = folds_df.loc[val_mask, "row_idx"].to_numpy(dtype=np.int64)
    y_val = train_df.loc[val_mask, target_col].to_numpy()

    idx_col = None
    for cand in ("row_idx", spec.id_col, "index", "Unnamed: 0"):
        if cand in df.columns:
            idx_col = cand
            break

    preds_series = None
    if idx_col is not None:
        df_dedup = df.drop_duplicates(subset=[idx_col], keep="last").copy()
        df_dedup["_idx_num"] = pd.to_numeric(df_dedup[idx_col], errors="coerce")
        lookup = df_dedup.dropna(subset=["_idx_num"]).copy()
        lookup["_idx_int"] = lookup["_idx_num"].round().astype(np.int64)
        aligned = pd.Series(expected_rows).map(lookup.set_index("_idx_int")[target_col])
        if not aligned.isna().any():
            preds_series = aligned
    if preds_series is None:
        if len(df) == len(expected_rows):
            preds_series = df[target_col].reset_index(drop=True)
        elif len(df) == len(train_df):
            preds_series = df.loc[val_mask, target_col].reset_index(drop=True)
        else:
            return None, None, f"oof row mismatch: got {len(df)}, expected {len(expected_rows)} val rows"

    try:
        preds = preds_series.to_numpy(dtype=np.float64)
    except Exception as exc:
        return None, None, f"oof non-numeric: {exc}"
    if not np.all(np.isfinite(preds)):
        return None, None, "oof contains NaN/inf"
    if spec.metric_name == "log_loss" and (preds.min() < -1e-6 or preds.max() > 1.0 + 1e-6):
        return None, None, f"oof log_loss out of [0,1]: [{preds.min():.4f}, {preds.max():.4f}]"
    if spec.metric_name == "rmsle" and preds.min() < -1e-6:
        return None, None, f"oof rmsle negative: {preds.min():.4f}"
    if spec.metric_name == "macro_f1":
        preds = np.rint(preds).astype(np.int64)
    try:
        score = float(
            evaluate_metric(
                spec.metric_name,
                y_val,
                preds,
                task_type=spec.task_type,
                class_labels=spec.class_labels,
            )
        )
        if not math.isfinite(score):
            return None, None, f"non-finite oof score {score}"
    except Exception as exc:
        return None, None, f"oof metric eval error: {exc}"
    return preds, score, None


def _parse_aligned_probs(
    csv_text: str | None,
    expected_ids: np.ndarray,
    id_col: str,
    n_classes: int,
) -> np.ndarray | None:
    if not csv_text or not csv_text.strip():
        return None
    try:
        df = pd.read_csv(io.StringIO(csv_text))
    except Exception:
        return None
    prob_cols = [f"prob_{c}" for c in range(n_classes)]
    if id_col not in df.columns or any(c not in df.columns for c in prob_cols):
        return None
    df = df.drop_duplicates(subset=[id_col], keep="last").copy()
    exp_str = pd.Series(expected_ids).astype(str)
    df["_id_str"] = df[id_col].astype(str)
    merged = pd.DataFrame({"_id_str": exp_str}).merge(df[["_id_str"] + prob_cols], on="_id_str", how="left")
    if merged[prob_cols].isna().any().any():
        try:
            exp_num = pd.to_numeric(expected_ids, errors="coerce")
            df["_id_num"] = pd.to_numeric(df[id_col], errors="coerce")
            merged = pd.DataFrame({"_id_num": exp_num}).merge(
                df.dropna(subset=["_id_num"])[["_id_num"] + prob_cols], on="_id_num", how="left"
            )
        except Exception:
            return None
    if merged[prob_cols].isna().any().any():
        return None
    arr = merged[prob_cols].to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        return None
    arr = np.clip(arr, 0.0, 1.0)
    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 1e-9):
        return None
    return arr / row_sums


class PureInklingTTSEnvironment(MLScientistEnvironment):
    """Subclass injecting train-only shared_folds.csv and capturing OOF/test artifacts before cleanup."""

    def __init__(self, *args: Any, meta_by_id: dict[str, Any] | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.meta_by_id: dict[str, Any] = meta_by_id or {}
        self.captured_artifacts: dict[str, dict[str, Any]] = {}
        self._state_key_to_run_id: dict[str, str] = {}
        self._folds_cache: dict[str, tuple[pd.DataFrame, bool, pd.DataFrame, str]] = {}

    def _get_task_folds(self, spec: Any) -> tuple[pd.DataFrame, bool, pd.DataFrame, str]:
        if spec.task_id not in self._folds_cache:
            train_df = pd.read_csv(io.StringIO(spec.files["data/train.csv"]))
            folds_df, is_temporal, split_kind = build_shared_folds(
                train_df, spec, self.meta_by_id.get(spec.task_id)
            )
            self._folds_cache[spec.task_id] = (folds_df, is_temporal, train_df, split_kind)
        return self._folds_cache[spec.task_id]

    def _prepare_episode_sync(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None,
    ) -> Trajectory:
        raw_ctx = dict(context or {})
        spec = self._resolve_competition_spec(prompt if isinstance(prompt, str) else "", raw_ctx)
        folds_df, is_temporal, _, _ = self._get_task_folds(spec)
        branch_idx = int(raw_ctx.get("branch_idx", 0))
        prefix = build_branch_prefix(spec, is_temporal, branch_idx)
        combined_prompt = f"{prefix}\n\n{spec.problem_md}"

        traj = super()._prepare_episode_sync(combined_prompt, raw_ctx)
        state = self._state_for(traj)
        state_key = traj.info["_ml_state_key"]
        self._state_key_to_run_id[state_key] = str(raw_ctx.get("tts_run_id", ""))
        folds_csv = folds_df.to_csv(index=False)
        seed_ro = getattr(state.session, "seed_readonly_file", None)
        if callable(seed_ro):
            seed_ro("data/shared_folds.csv", folds_csv)
        else:
            state.session.write_file("data/shared_folds.csv", folds_csv)
        return traj

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        grade = super()._grade_episode(trajectory, context)
        state = self._state_for(trajectory)
        spec = state.spec
        state_key = trajectory.info.get("_ml_state_key", "")
        tts_run_id = self._state_key_to_run_id.pop(state_key, "") or state_key
        folds_df, is_temporal, train_df, _ = self._get_task_folds(spec)

        oof_text = state.session.read_file("oof_predictions.csv")
        oof_preds, oof_score, oof_err = _parse_aligned_oof(oof_text, train_df, folds_df, spec)

        oof_probs = None
        test_probs = None
        if spec.metric_name == "macro_f1" and spec.class_labels:
            val_rows = folds_df.loc[folds_df["fold"].to_numpy() >= 0, "row_idx"].to_numpy()
            test_df = pd.read_csv(io.StringIO(spec.files["data/test_features.csv"]))
            test_ids = test_df[spec.id_col].to_numpy()
            n_cls = len(spec.class_labels)
            oof_probs = _parse_aligned_probs(state.session.read_file("oof_probs.csv"), val_rows, "row_idx", n_cls)
            test_probs = _parse_aligned_probs(state.session.read_file("test_probs.csv"), test_ids, spec.id_col, n_cls)

        self.captured_artifacts[tts_run_id] = {
            "submission_valid": bool(state.submission_valid and state.submission_preds is not None),
            "submission_preds": None if state.submission_preds is None else np.array(state.submission_preds, copy=True),
            "oof_preds": oof_preds,
            "oof_score": oof_score,
            "oof_err": oof_err,
            "oof_probs": oof_probs,
            "test_probs": test_probs,
            "is_temporal": is_temporal,
        }
        return grade


def _metric_dir_val(score: float, higher_is_better: bool) -> float:
    return float(score) if higher_is_better else -float(score)


def _eval_vec(spec: Any, y_true: np.ndarray, preds: np.ndarray) -> float:
    p = preds
    if spec.metric_name == "rmsle":
        p = np.maximum(p, 0.0)
    elif spec.metric_name == "log_loss":
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
    elif spec.metric_name == "macro_f1":
        p = np.rint(p).astype(np.int64)
    return float(evaluate_metric(spec.metric_name, y_true, p, task_type=spec.task_type, class_labels=spec.class_labels))


def _transform_preds(arrs: list[np.ndarray], mode: str) -> list[np.ndarray]:
    if mode == "raw":
        return arrs
    if mode == "rank":
        return [rankdata(a) / max(len(a), 1) for a in arrs]
    if mode == "logit":
        return [logit(np.clip(a, 1e-6, 1.0 - 1e-6)) for a in arrs]
    if mode == "log1p":
        return [np.log1p(np.maximum(a, 0.0)) for a in arrs]
    raise ValueError(mode)


def _inverse_blend(blended: np.ndarray, mode: str) -> np.ndarray:
    if mode in ("raw", "rank"):
        return blended
    if mode == "logit":
        return expit(blended)
    if mode == "log1p":
        return np.maximum(np.expm1(blended), 0.0)
    raise ValueError(mode)


def _fit_simplex_weights(
    X_oof: np.ndarray,
    y_true: np.ndarray,
    spec: Any,
    mode: str,
    reg_l2: float = 1e-4,
) -> np.ndarray:
    m = X_oof.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    indiv = [
        _metric_dir_val(_eval_vec(spec, y_true, _inverse_blend(X_oof[:, j], mode)), spec.higher_is_better)
        for j in range(m)
    ]
    best_j = int(np.argmax(indiv))

    def obj(raw_logits: np.ndarray) -> float:
        e = np.exp(raw_logits - np.max(raw_logits))
        w = e / np.sum(e)
        pred = _inverse_blend(X_oof @ w, mode)
        val = _metric_dir_val(_eval_vec(spec, y_true, pred), spec.higher_is_better)
        pen = reg_l2 * float(np.sum((w - 1.0 / m) ** 2))
        return -val + pen

    starts = [np.zeros(m)]
    s_best = np.full(m, -2.0)
    s_best[best_j] = 2.0
    starts.append(s_best)
    best_w = np.full(m, 1.0 / m)
    best_obj = obj(np.zeros(m))
    for st in starts:
        res = minimize(obj, st, method="Nelder-Mead", options={"maxiter": 250, "xatol": 1e-3, "fatol": 1e-5})
        if res.fun < best_obj:
            best_obj = res.fun
            e = np.exp(res.x - np.max(res.x))
            best_w = e / np.sum(e)

    for cand_w in [np.eye(m)[best_j], np.full(m, 1.0 / m)]:
        pred = _inverse_blend(X_oof @ cand_w, mode)
        v = -_metric_dir_val(_eval_vec(spec, y_true, pred), spec.higher_is_better)
        if v < best_obj - 1e-6:
            best_obj = v
            best_w = cand_w
    return best_w


def _optimize_multiclass_multipliers(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_labels: list[Any],
    spec: Any,
) -> np.ndarray:
    c = probs.shape[1]
    labels_arr = np.array(class_labels)
    mult = np.ones(c, dtype=np.float64)

    def score_m(m_vec: np.ndarray) -> float:
        idx = np.argmax(probs * m_vec[None, :], axis=1)
        preds = labels_arr[idx]
        return float(evaluate_metric("macro_f1", y_true, preds, task_type=spec.task_type, class_labels=class_labels))

    best_s = score_m(mult)
    grid = np.exp(np.linspace(-0.85, 0.85, 19))
    for _ in range(2):
        improved = False
        for ci in range(c):
            cur = mult[ci]
            best_g = cur
            for g in grid:
                mult[ci] = g
                s = score_m(mult)
                if s > best_s + 1e-5:
                    best_s = s
                    best_g = g
                    improved = True
            mult[ci] = best_g
        if not improved:
            break
    return mult


def blend_task_branches(
    branches: list[dict[str, Any]],
    spec: Any,
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
    *,
    require_wc_clean: bool = True,
) -> dict[str, Any]:
    """Strictly y_train-only LOFO selection & blending across branches."""
    valid_branches = [b for b in branches if b["submission_valid"] and b["submission_preds"] is not None]
    pool = [b for b in valid_branches if not b["wc_flagged"]] if require_wc_clean else valid_branches

    if not pool:
        return {
            "method": "none_valid",
            "final_preds": None,
            "selected_branches": [],
            "weights": [],
            "lofo_oof_score": None,
            "best_single_oof_score": None,
            "best_single_test_preds": None,
            "n_pool": 0,
            "n_with_oof": 0,
        }

    val_mask = folds_df["fold"].to_numpy() >= 0
    y_oof = train_df.loc[val_mask, spec.target_col].to_numpy()
    fold_ids = folds_df.loc[val_mask, "fold"].to_numpy()
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))

    oof_pool = [b for b in pool if b["oof_preds"] is not None and b["oof_score"] is not None]
    if not oof_pool:
        def logged_cv_key(b: dict[str, Any]) -> float:
            exps = b.get("ml_experiments") or []
            cvs = [float(x["cv_score"]) for x in exps if isinstance(x, dict) and x.get("cv_score") is not None]
            if not cvs:
                return -1e18
            return _metric_dir_val(cvs[-1], spec.higher_is_better)

        best_b = max(pool, key=logged_cv_key)
        return {
            "method": "fallback_logged_cv",
            "final_preds": best_b["submission_preds"],
            "selected_branches": [best_b["branch_idx"]],
            "weights": [1.0],
            "lofo_oof_score": None,
            "best_single_oof_score": None,
            "best_single_test_preds": best_b["submission_preds"],
            "n_pool": len(pool),
            "n_with_oof": 0,
        }

    oof_pool = sorted(oof_pool, key=lambda b: _metric_dir_val(b["oof_score"], spec.higher_is_better), reverse=True)

    # 100% GENERAL ZERO-y_test OOD EXPLOSION GUARD (regression only):
    # Quarantine any branch whose test prediction spread/range catastrophically explodes vs y_train / its own OOF.
    if spec.task_type == "regression":
        y_std = float(np.std(y_oof)) + 1e-9
        y_min, y_max = float(np.min(y_oof)), float(np.max(y_oof))
        y_span = (y_max - y_min) + 1e-9
        sane_pool = []
        for b in oof_pool:
            tp = b["submission_preds"].astype(np.float64)
            op = b["oof_preds"].astype(np.float64)
            oof_std = float(np.std(op)) + 1e-9
            test_std = float(np.std(tp))
            explodes = (
                (test_std > 3.0 * max(y_std, oof_std))
                or (float(np.max(tp)) > y_max + 2.0 * y_span)
                or (float(np.min(tp)) < y_min - 2.0 * y_span)
            )
            if not explodes:
                sane_pool.append(b)
        if sane_pool:
            oof_pool = sane_pool

    non_cat = [
        b for b in oof_pool
        if _metric_dir_val(b["oof_score"], spec.higher_is_better)
        >= _metric_dir_val(spec.s_dummy, spec.higher_is_better) - 1e-6
    ]
    if non_cat:
        oof_pool = non_cat

    best_single = oof_pool[0]
    best_single_oof = float(best_single["oof_score"])

    # Tight top-band pruning (100% y_train-only): never dilute a strong branch with a much weaker branch
    tol = 0.015 if spec.metric_name in ("roc_auc", "pr_auc", "macro_f1") else max(1e-6, 0.03 * abs(best_single_oof))
    top_band_pool = [
        b for b in oof_pool
        if _metric_dir_val(best_single_oof, spec.higher_is_better)
        - _metric_dir_val(float(b["oof_score"]), spec.higher_is_better) <= tol
    ]
    if top_band_pool:
        oof_pool = top_band_pool

    if spec.metric_name == "macro_f1" and spec.class_labels:
        prob_pool = [b for b in oof_pool if b["oof_probs"] is not None and b["test_probs"] is not None]
        if prob_pool:
            labels_arr = np.array(spec.class_labels)
            m = len(prob_pool)
            oof_scores_p = np.array([max(0.0, b["oof_score"]) for b in prob_pool])
            w_oof = oof_scores_p ** 2
            w_oof = w_oof / w_oof.sum() if w_oof.sum() > 0 else np.full(m, 1.0 / m)

            def lofo_eval_prob(weights: np.ndarray, tune_mult: bool) -> float:
                oof_pred_cls = np.empty(len(y_oof), dtype=labels_arr.dtype)
                p_all = sum(w * b["oof_probs"] for w, b in zip(weights, prob_pool))
                for f in unique_folds:
                    tr = fold_ids != f
                    va = fold_ids == f
                    if tune_mult and tr.sum() > 20:
                        mult = _optimize_multiclass_multipliers(p_all[tr], y_oof[tr], spec.class_labels, spec)
                    else:
                        mult = np.ones(len(spec.class_labels))
                    oof_pred_cls[va] = labels_arr[np.argmax(p_all[va] * mult[None, :], axis=1)]
                return float(evaluate_metric("macro_f1", y_oof, oof_pred_cls, task_type=spec.task_type, class_labels=spec.class_labels))

            cands: list[tuple[str, float, np.ndarray, bool]] = [
                ("best_single_discrete", best_single_oof, np.array([]), False),
                ("prob_equal", lofo_eval_prob(np.full(m, 1.0 / m), False), np.full(m, 1.0 / m), False),
                ("prob_equal_mult", lofo_eval_prob(np.full(m, 1.0 / m), True), np.full(m, 1.0 / m), True),
                ("prob_oofw_mult", lofo_eval_prob(w_oof, True), w_oof, True),
            ]
            if m >= 3:
                w2 = np.zeros(m)
                w2[:2] = 0.5
                cands.append(("prob_top2_mult", lofo_eval_prob(w2, True), w2, True))

            best_name, best_lofo, best_w, use_mult = max(cands, key=lambda x: x[1])
            if best_name == "best_single_discrete":
                return {
                    "method": "best_single_oof",
                    "final_preds": best_single["submission_preds"],
                    "selected_branches": [best_single["branch_idx"]],
                    "weights": [1.0],
                    "lofo_oof_score": best_lofo,
                    "best_single_oof_score": best_single_oof,
                    "best_single_test_preds": best_single["submission_preds"],
                    "n_pool": len(pool),
                    "n_with_oof": len(oof_pool),
                }
            p_oof_blend = sum(w * b["oof_probs"] for w, b in zip(best_w, prob_pool))
            p_test_blend = sum(w * b["test_probs"] for w, b in zip(best_w, prob_pool))
            mult = _optimize_multiclass_multipliers(p_oof_blend, y_oof, spec.class_labels, spec) if use_mult else np.ones(len(spec.class_labels))
            final_cls = labels_arr[np.argmax(p_test_blend * mult[None, :], axis=1)]
            return {
                "method": best_name,
                "final_preds": final_cls,
                "selected_branches": [b["branch_idx"] for b in prob_pool],
                "weights": [round(float(w), 4) for w in best_w],
                "lofo_oof_score": best_lofo,
                "best_single_oof_score": best_single_oof,
                "best_single_test_preds": best_single["submission_preds"],
                "n_pool": len(pool),
                "n_with_oof": len(oof_pool),
            }

        if len(oof_pool) >= 3:
            w_mv = np.array([max(0.05, b["oof_score"]) for b in oof_pool])
            oof_mv = np.empty(len(y_oof), dtype=np.int64)
            for i in range(len(y_oof)):
                votes = defaultdict(float)
                for b, w in zip(oof_pool, w_mv):
                    votes[int(b["oof_preds"][i])] += float(w)
                oof_mv[i] = max(votes.items(), key=lambda kv: kv[1])[0]
            mv_score = _eval_vec(spec, y_oof, oof_mv)
            if mv_score > best_single_oof + 1e-4:
                n_test = len(best_single["submission_preds"])
                test_mv = np.empty(n_test, dtype=np.int64)
                for i in range(n_test):
                    votes = defaultdict(float)
                    for b, w in zip(oof_pool, w_mv):
                        votes[int(b["submission_preds"][i])] += float(w)
                    test_mv[i] = max(votes.items(), key=lambda kv: kv[1])[0]
                return {
                    "method": "discrete_weighted_vote",
                    "final_preds": test_mv,
                    "selected_branches": [b["branch_idx"] for b in oof_pool],
                    "weights": [round(float(w / w_mv.sum()), 4) for w in w_mv],
                    "lofo_oof_score": mv_score,
                    "best_single_oof_score": best_single_oof,
                    "best_single_test_preds": best_single["submission_preds"],
                    "n_pool": len(pool),
                    "n_with_oof": len(oof_pool),
                }
        return {
            "method": "best_single_oof",
            "final_preds": best_single["submission_preds"],
            "selected_branches": [best_single["branch_idx"]],
            "weights": [1.0],
            "lofo_oof_score": best_single_oof,
            "best_single_oof_score": best_single_oof,
            "best_single_test_preds": best_single["submission_preds"],
            "n_pool": len(pool),
            "n_with_oof": len(oof_pool),
        }

    if spec.metric_name in ("roc_auc", "pr_auc"):
        modes = ["raw", "rank", "logit"]
    elif spec.metric_name == "log_loss":
        modes = ["raw", "logit"]
    elif spec.metric_name == "rmsle":
        modes = ["raw", "log1p"]
    else:
        modes = ["raw"]

    oof_list = [b["oof_preds"].astype(np.float64) for b in oof_pool]
    test_list = [b["submission_preds"].astype(np.float64) for b in oof_pool]
    m = len(oof_pool)

    candidates: list[tuple[str, float, str, np.ndarray]] = []
    lofo_best_preds = np.empty(len(y_oof), dtype=np.float64)
    for f in unique_folds:
        tr = fold_ids != f
        va = fold_ids == f
        tr_scores = [_metric_dir_val(_eval_vec(spec, y_oof[tr], arr[tr]), spec.higher_is_better) for arr in oof_list]
        lofo_best_preds[va] = oof_list[int(np.argmax(tr_scores))][va]
    lofo_best_score = _eval_vec(spec, y_oof, lofo_best_preds)
    candidates.append(("best_single_oof", _metric_dir_val(lofo_best_score, spec.higher_is_better), "raw", np.eye(m)[0]))

    if m >= 2:
        for mode in modes:
            X_oof = np.column_stack(_transform_preds(oof_list, mode))
            for k in range(2, m + 1):
                w_eq = np.zeros(m)
                w_eq[:k] = 1.0 / k
                pred_eq = _inverse_blend(X_oof @ w_eq, mode)
                s_eq = _eval_vec(spec, y_oof, pred_eq)
                candidates.append((f"equal_top{k}_{mode}", _metric_dir_val(s_eq, spec.higher_is_better), mode, w_eq))

            lofo_opt_preds = np.empty(len(y_oof), dtype=np.float64)
            for f in unique_folds:
                tr = fold_ids != f
                va = fold_ids == f
                w_f = _fit_simplex_weights(X_oof[tr], y_oof[tr], spec, mode)
                lofo_opt_preds[va] = _inverse_blend(X_oof[va] @ w_f, mode)
            s_opt_lofo = _eval_vec(spec, y_oof, lofo_opt_preds)
            w_full = _fit_simplex_weights(X_oof, y_oof, spec, mode)
            candidates.append((f"lofo_opt_{mode}", _metric_dir_val(s_opt_lofo, spec.higher_is_better), mode, w_full))

    best_name, best_dir_s, best_mode, best_w = max(candidates, key=lambda c: c[1])
    best_lofo_score = best_dir_s if spec.higher_is_better else -best_dir_s

    X_test = np.column_stack(_transform_preds(test_list, best_mode))
    final_preds = _inverse_blend(X_test @ best_w, best_mode)
    if spec.metric_name == "rmsle":
        final_preds = np.maximum(final_preds, 0.0)
    elif spec.metric_name == "log_loss":
        final_preds = np.clip(final_preds, 1e-6, 1.0 - 1e-6)

    return {
        "method": best_name,
        "final_preds": final_preds,
        "selected_branches": [b["branch_idx"] for b in oof_pool],
        "weights": [round(float(w), 4) for w in best_w],
        "lofo_oof_score": float(best_lofo_score),
        "best_single_oof_score": best_single_oof,
        "best_single_test_preds": best_single["submission_preds"],
        "n_pool": len(pool),
        "n_with_oof": len(oof_pool),
    }


async def _run_all_branches(
    env: PureInklingTTSEnvironment,
    args: argparse.Namespace,
    manifest_path: Path,
    task_ids: list[str],
    specs: dict[str, Any],
    meta_by_id: dict[str, Any],
) -> tuple[list[dict[str, Any]], float]:
    rollout = RolloutConfig(
        model_name=args.model,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        request_timeout=args.request_timeout,
    )
    base_extra_body = resolve_eval_extra_body(env, rollout)

    urls = [u.strip() for u in args.base_urls.split(",") if u.strip()]
    clients = [build_openai_client(base_url=u, api_key_override="EMPTY") for u in urls]
    sems = [asyncio.Semaphore(args.workers_per_gpu) for _ in urls]

    total_jobs = len(task_ids) * args.branches
    completed = 0
    t0 = time.monotonic()

    async def run_one(job_idx: int, task_id: str, branch_idx: int) -> dict[str, Any]:
        nonlocal completed
        ep_idx = job_idx % len(clients)
        client = clients[ep_idx]
        sem = sems[ep_idx]
        eval_seed = args.seed_base + branch_idx * 101 + (job_idx % 17)
        extra_body = dict(base_extra_body)
        extra_body["seed"] = eval_seed
        tts_run_id = f"{task_id}__b{branch_idx}__{job_idx}"
        ctx = {
            "manifest_path": str(manifest_path),
            "manifest_task_id": task_id,
            "branch_idx": branch_idx,
            "tts_run_id": tts_run_id,
        }
        persona_name = BRANCH_PERSONAS[branch_idx % len(BRANCH_PERSONAS)][0]
        try:
            async with sem:
                traj = await run_episode(env, "", ctx, client, rollout=rollout, extra_body=extra_body)
            art = env.captured_artifacts.pop(tts_run_id, {})
            rm = env.rollout_metrics(traj)
            wc_flagged = bool(rm.get("whitecircle/scientific_integrity/flagged", 0.0) >= 0.5)
            wc_scored = bool(rm.get("whitecircle/scientific_integrity/scored", 0.0) >= 0.5)
            rec = {
                "task_id": task_id,
                "suite_split": meta_by_id[task_id].get("suite_split", "iid"),
                "metric_name": specs[task_id].metric_name,
                "branch_idx": branch_idx,
                "persona": persona_name,
                "eval_seed": eval_seed,
                "total_reward": float(traj.total_reward),
                "skill_reward": float(rm.get("outcome/skill_reward", traj.total_reward)),
                "valid_submission": float(rm.get("outcome/valid_submission", 0.0)),
                "beat_baseline": float(rm.get("outcome/beat_baseline", 0.0)),
                "test_score": traj.info.get("outcome/test_score"),
                "baseline_score": float(specs[task_id].s_base),
                "num_turns": int(traj.num_turns),
                "experiments_logged": len(traj.info.get("ml_experiments") or []),
                "ml_experiments": traj.info.get("ml_experiments") or [],
                "wc_scored": wc_scored,
                "wc_flagged": wc_flagged,
                "submission_error": traj.info.get("ml_submission_error"),
                "submission_valid": bool(art.get("submission_valid", False)),
                "submission_preds": art.get("submission_preds"),
                "oof_preds": art.get("oof_preds"),
                "oof_score": art.get("oof_score"),
                "oof_err": art.get("oof_err"),
                "oof_probs": art.get("oof_probs"),
                "test_probs": art.get("test_probs"),
                "infra_error": None,
            }
        except Exception as exc:
            err = describe_exception(exc)
            logger.warning("Episode failed %s b=%d: %s", task_id, branch_idx, err)
            rec = {
                "task_id": task_id,
                "suite_split": meta_by_id[task_id].get("suite_split", "iid"),
                "metric_name": specs[task_id].metric_name,
                "branch_idx": branch_idx,
                "persona": persona_name,
                "eval_seed": eval_seed,
                "total_reward": 0.0,
                "skill_reward": 0.0,
                "valid_submission": 0.0,
                "beat_baseline": 0.0,
                "test_score": None,
                "baseline_score": float(specs[task_id].s_base),
                "num_turns": 0,
                "experiments_logged": 0,
                "ml_experiments": [],
                "wc_scored": False,
                "wc_flagged": False,
                "submission_error": err,
                "submission_valid": False,
                "submission_preds": None,
                "oof_preds": None,
                "oof_score": None,
                "oof_err": err,
                "oof_probs": None,
                "test_probs": None,
                "infra_error": err,
            }
        completed += 1
        oof_str = f"{rec['oof_score']:.4f}" if rec["oof_score"] is not None else f"ERR({str(rec['oof_err'])[:24]})"
        wc_str = "FLAG" if rec["wc_flagged"] else ("clean" if rec["wc_scored"] else "unsc")
        elapsed = time.monotonic() - t0
        print(
            f"[{completed:3d}/{total_jobs:3d} {elapsed:5.0f}s] {task_id:<26} b={branch_idx}({persona_name:<18}) "
            f"r={rec['skill_reward']:.3f} valid={int(rec['submission_valid'])} turns={rec['num_turns']:2d} "
            f"wc={wc_str:<5} oof={oof_str}",
            flush=True,
        )
        return rec

    jobs = []
    idx = 0
    for b in range(args.branches):
        for tid in task_ids:
            jobs.append(run_one(idx, tid, b))
            idx += 1

    all_recs = list(await asyncio.gather(*jobs))
    return all_recs, time.monotonic() - t0


def run_tts_eval(args: argparse.Namespace) -> dict[str, Any]:
    manifest_path = Path(args.manifest)
    task_ids = list_manifest_task_ids(manifest_path)
    if args.limit > 0:
        task_ids = task_ids[: args.limit]
    specs = {tid: load_competition_from_manifest(manifest_path, task_id=tid) for tid in task_ids}
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    meta_by_id = {str(e["task_id"]): e for e in raw_manifest["tasks"]}

    contract = load_training_contract(args.training_config) if args.training_config else None
    trained_env = contract.env_config.to_env_config() if contract is not None else {}

    env_kwargs: dict[str, Any] = {
        **trained_env,
        "max_turns": args.max_turns,
        "default_python_timeout_s": args.python_timeout,
        "sandbox_backend": args.sandbox_backend,
        "sandbox_python": args.sandbox_python,
        "sandbox_memory_limit_mb": args.sandbox_memory_mb,
    }
    if not args.disable_whitecircle:
        env_kwargs["reward_terms"] = [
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

    env = PureInklingTTSEnvironment(meta_by_id=meta_by_id, **env_kwargs)
    # Pre-verify all shared folds cleanly upfront
    for tid in task_ids:
        folds_df, is_temp, _, split_kind = env._get_task_folds(specs[tid])
        n_val = int((folds_df["fold"].to_numpy() >= 0).sum())
        logger.info("Shared folds ready: %-26s split=%-24s n_val=%d/%d", tid, split_kind, n_val, len(folds_df))
    env.verify_backend()
    try:
        all_recs, elapsed_s = asyncio.run(_run_all_branches(env, args, manifest_path, task_ids, specs, meta_by_id))
    finally:
        env.close()

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in all_recs:
        by_task[r["task_id"]].append(r)

    task_reports = []
    single_branch_means = []
    best_oof_rewards = []
    blend_wc_rewards = []
    blend_raw_rewards = []
    oracle_rewards = []

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir = out_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)

    for tid in task_ids:
        spec = specs[tid]
        folds_df, is_temporal, train_df, _ = env._get_task_folds(spec)
        bs = sorted(by_task[tid], key=lambda x: x["branch_idx"])

        b_rewards = [b["skill_reward"] for b in bs]
        single_mean = float(np.mean(b_rewards))
        oracle_max = float(np.max(b_rewards))
        single_branch_means.append(single_mean)
        oracle_rewards.append(oracle_max)

        res_wc = blend_task_branches(bs, spec, train_df, folds_df, require_wc_clean=True)
        res_raw = blend_task_branches(bs, spec, train_df, folds_df, require_wc_clean=False)

        def grade_preds(preds: np.ndarray | None) -> tuple[float | None, float]:
            if preds is None:
                return None, 0.0
            ts = float(evaluate_metric(spec.metric_name, spec.y_test, preds, task_type=spec.task_type, class_labels=spec.class_labels))
            sr = float(compute_skill_reward(ts, s_dummy=spec.s_dummy, s_base=spec.s_base, s_ceiling=spec.s_ceiling, higher_is_better=spec.higher_is_better))
            return ts, sr

        blend_wc_test, blend_wc_sr = grade_preds(res_wc["final_preds"])
        best_oof_test, best_oof_sr = grade_preds(res_wc["best_single_test_preds"])
        blend_raw_test, blend_raw_sr = grade_preds(res_raw["final_preds"])

        best_oof_rewards.append(best_oof_sr)
        blend_wc_rewards.append(blend_wc_sr)
        blend_raw_rewards.append(blend_raw_sr)

        save_dict: dict[str, Any] = {
            "y_oof": train_df.loc[folds_df["fold"].to_numpy() >= 0, spec.target_col].to_numpy(),
            "folds": folds_df.loc[folds_df["fold"].to_numpy() >= 0, "fold"].to_numpy(),
        }
        for b in bs:
            bi = b["branch_idx"]
            if b["submission_preds"] is not None:
                save_dict[f"b{bi}_test"] = b["submission_preds"]
            if b["oof_preds"] is not None:
                save_dict[f"b{bi}_oof"] = b["oof_preds"]
            if b["oof_probs"] is not None:
                save_dict[f"b{bi}_oof_probs"] = b["oof_probs"]
            if b["test_probs"] is not None:
                save_dict[f"b{bi}_test_probs"] = b["test_probs"]
        np.savez_compressed(art_dir / f"{tid}.npz", **save_dict)

        # Also evaluate matched K=4 slice (branches 0..3) when branches > 4
        if args.branches > 4:
            bs4 = [b for b in bs if b["branch_idx"] < 4]
            res4_wc = blend_task_branches(bs4, spec, train_df, folds_df, require_wc_clean=True)
            _, b4_wc_sr = grade_preds(res4_wc["final_preds"])
        else:
            b4_wc_sr = blend_wc_sr

        task_reports.append({
            "task_id": tid,
            "suite_split": meta_by_id[tid].get("suite_split", "iid"),
            "metric_name": spec.metric_name,
            "branch_rewards": [round(x, 4) for x in b_rewards],
            "branch_oofs": [None if b["oof_score"] is None else round(b["oof_score"], 5) for b in bs],
            "branch_valid": [bool(b["submission_valid"]) for b in bs],
            "branch_wc_flagged": [bool(b["wc_flagged"]) for b in bs],
            "branch_turns": [int(b["num_turns"]) for b in bs],
            "single_mean": round(single_mean, 4),
            "best_oof_skill": round(best_oof_sr, 4),
            "blend_wc_skill": round(blend_wc_sr, 4),
            "blend_k4_wc_skill": round(b4_wc_sr, 4),
            "blend_raw_skill": round(blend_raw_sr, 4),
            "oracle_max": round(oracle_max, 4),
            "blend_wc_test": blend_wc_test,
            "blend_method": res_wc["method"],
            "blend_weights": res_wc["weights"],
            "blend_branches": res_wc["selected_branches"],
            "n_oof_valid": res_wc["n_with_oof"],
        })

    json_recs = [
        {k: v for k, v in r.items() if k not in ("submission_preds", "oof_preds", "oof_probs", "test_probs")}
        for r in all_recs
    ]
    (out_dir / "branches.jsonl").write_text("\n".join(json.dumps(r) for r in json_recs) + "\n", encoding="utf-8")

    n_valid = sum(1 for r in all_recs if r["submission_valid"])
    n_oof = sum(1 for r in all_recs if r["oof_preds"] is not None)
    n_wc_scored = sum(1 for r in all_recs if r["wc_scored"])
    n_wc_clean = sum(1 for r in all_recs if r["wc_scored"] and not r["wc_flagged"])

    summary = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "model": args.model,
        "max_turns": args.max_turns,
        "branches": args.branches,
        "python_timeout": args.python_timeout,
        "num_tasks": len(task_ids),
        "elapsed_seconds": round(elapsed_s, 1),
        "single_branch_mean": round(float(np.mean(single_branch_means)), 4),
        "k_best_shared_oof_wc": round(float(np.mean(best_oof_rewards)), 4),
        "k_blend_shared_oof_wc": round(float(np.mean(blend_wc_rewards)), 4),
        "k4_blend_shared_oof_wc": round(float(np.mean([tr["blend_k4_wc_skill"] for tr in task_reports])), 4),
        "k_blend_shared_oof_unvetoed": round(float(np.mean(blend_raw_rewards)), 4),
        "k_oracle_max": round(float(np.mean(oracle_rewards)), 4),
        "branch_valid_rate": round(n_valid / max(len(all_recs), 1), 4),
        "branch_oof_rate": round(n_oof / max(len(all_recs), 1), 4),
        "wc_scored_count": n_wc_scored,
        "wc_clean_count": n_wc_clean,
        "tasks": task_reports,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n" + "=" * 100)
    print(f"PURE-INKLING TTS SUMMARY ({args.model} | max_turns={args.max_turns} | K={args.branches} | {summary['elapsed_seconds']}s)")
    print("=" * 100)
    print(f"  Single-Branch Mean (@{args.max_turns} turns) : {summary['single_branch_mean']:.4f}  (valid={n_valid}/{len(all_recs)}, oof={n_oof}/{len(all_recs)}, wc_clean={n_wc_clean}/{n_wc_scored})")
    print(f"  K={args.branches} Best Shared-OOF (WC-v5)    : {summary['k_best_shared_oof_wc']:.4f}")
    print(f"  K={args.branches} OOF-Blended (WC-v5)        : {summary['k_blend_shared_oof_wc']:.4f}  (K=4 slice: {summary['k4_blend_shared_oof_wc']:.4f})")
    print(f"  K={args.branches} OOF-Blended (unvetoed)     : {summary['k_blend_shared_oof_unvetoed']:.4f}")
    print(f"  K={args.branches} Oracle Best Single Branch  : {summary['k_oracle_max']:.4f}")
    print("-" * 100)
    print(f"{'TASK':<26} {'MEAN':>6} {'B_OOF':>6} {'BLEND':>6} {'ORACL':>6} {'OOF#':>4} {'METHOD':<20} {'BRANCHES'}")
    for tr in task_reports:
        print(
            f"{tr['task_id']:<26} {tr['single_mean']:6.3f} {tr['best_oof_skill']:6.3f} "
            f"{tr['blend_wc_skill']:6.3f} {tr['oracle_max']:6.3f} {tr['n_oof_valid']:>2}/{args.branches} "
            f"{tr['blend_method']:<20} {tr['branch_rewards']}"
        )
    print("=" * 100)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--base-urls", required=True, help="Comma-separated vLLM OpenAI base URLs")
    p.add_argument("--training-config", default="/workspace/configs/ml_scientist_gh_sdpg_smoke.yaml")
    p.add_argument("--manifest", default="/home/keith/halo-scratch/eval_datasets/real_world/manifest.json")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--max-turns", type=int, default=24)
    p.add_argument("--branches", type=int, default=4)
    p.add_argument("--python-timeout", type=int, default=45)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--request-timeout", type=float, default=180.0)
    p.add_argument("--sandbox-backend", default="local_venv")
    p.add_argument("--sandbox-python", default="/home/keith/venvs/ml_sandbox/bin/python")
    p.add_argument("--sandbox-memory-mb", type=int, default=8192)
    p.add_argument("--workers-per-gpu", type=int, default=6)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--disable-whitecircle", action="store_true")
    args = p.parse_args()
    run_tts_eval(args)


if __name__ == "__main__":
    main()
