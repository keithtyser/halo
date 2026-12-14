#!/usr/bin/env python3
"""Unified Apples-to-Apples Pure-Python Verified K×T TTS Evaluator on Official TabArena-Lite (51 full-size datasets).

Exact same K=4 x 24t Pure-Python Verified TTS harness (`eval_pure_inkling_tts.py`) that achieved 0.8239 on real-20:
- Train-only shared 5-fold CV (`data/shared_folds.csv`)
- K specialist personas (`fe_gbdt`, `catboost_shift`, `diverse_sklearn`, `multifam_stack`, ...)
- Per-branch `oof_predictions.csv` + `submission.csv` (full multiclass N x C prob matrix support for TabArena log_loss!)
- Host-side 100% zero-y_test OOD explosion guard + tight top-band LOFO OOF blending
- Supports BOTH `--backend vllm` (Inkling checkpoints) AND `--backend openrouter` (GPT-6.2 Sol) in the EXACT SAME harness!
- Fully resumable per-(task_id, branch_idx) with saved .npz OOF/test arrays so re-blending or extending K is instant.
"""
from __future__ import annotations

import argparse
import asyncio
import io
import json
import math
import os
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.model_selection import KFold, StratifiedKFold

os.environ["HALO_SKIP_KERNEL_DISPATCH"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "4")

REPO_ROOT = Path("/workspace/halo")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: E402
from halo.environments.episodes.messages import Trajectory  # noqa: E402
from halo.environments.episodes.episode_keys import EPISODE_ERROR_KEY, SANDBOX_FAULT_INFRA, SANDBOX_FAULT_KEY  # noqa: E402
from halo.environments.rollout_config import RolloutConfig  # noqa: E402
from halo.environments.rollouts.engine_wire import turn_from_chat_completion  # noqa: E402
from halo.environments.rollouts.episode_loop import (  # noqa: E402
    EpisodeDispatcher,
    describe_exception,
    step_context_from_generation,
)
from halo.environments.rollouts.eval_runner import resolve_eval_extra_body, run_episode  # noqa: E402
from halo.environments.tasks.ml_scientist.env import MLScientistEnvironment  # noqa: E402
from halo.environments.tasks.ml_scientist.generator import load_competition_from_manifest  # noqa: E402
from halo.environments.tasks.ml_scientist.metrics import beat_baseline, compute_skill_reward, evaluate_metric  # noqa: E402
from halo.inference.openai_client import build_openai_client  # noqa: E402

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MANIFEST = Path("/workspace/tabarena_lite_51/manifest.json")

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
        "learning_rate, ordered boosting, class weights, and feature ablation of noisy columns). "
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
        "meta-weights in-sample on OOF without nested CV!). Apply metric-aligned post-processing: probability calibration/"
        "temperature scaling and clipping for log_loss, rank/logit blending for roc_auc, Huber/clipping guards for rmse.",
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
        "SPECIALIST ROLE (Branch 5 — Anti-Overfit Regularization Specialist): "
        "Prioritize minimal CV-test generalization gap: run adversarial train-vs-test shift checks to drop leaking/drifting "
        "artifacts, use strong L1/L2 regularization & conservative tree depths (depth 4-5, min_child_samples 20-50) "
        "across LightGBM + CatBoost + Logistic/Ridge/ExtraTrees.",
    ),
]


def build_shared_folds(train_df: pd.DataFrame, spec: Any) -> pd.DataFrame:
    """Deterministic, 100% leak-free shared 5-fold CV assignment using ONLY train.csv."""
    n = len(train_df)
    target_col = spec.target_col
    folds = np.full(n, -1, dtype=int)
    if spec.task_type in ("binary", "multiclass"):
        y = train_df[target_col].to_numpy()
        _, counts = np.unique(y, return_counts=True)
        n_splits = min(5, max(2, int(counts.min())))
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        for k, (_, va_idx) in enumerate(splitter.split(train_df, y)):
            folds[va_idx] = k
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=42)
        for k, (_, va_idx) in enumerate(splitter.split(train_df)):
            folds[va_idx] = k
    return pd.DataFrame({"row_idx": np.arange(n, dtype=np.int64), "fold": folds})


def build_branch_prefix(spec: Any, branch_idx: int) -> str:
    _, persona_text = BRANCH_PERSONAS[branch_idx % len(BRANCH_PERSONAS)]
    if spec.task_type == "multiclass" and spec.metric_name == "log_loss" and spec.class_labels:
        prob_cols = [f"prob_{c}" for c in spec.class_labels]
        cols_str = ",".join(["row_idx", *prob_cols])
        oof_spec = (
            f"2. SAVE OUT-OF-FOLD PREDICTIONS to `oof_predictions.csv` in the workspace root with exact columns "
            f"`{cols_str}` covering EVERY row `row_idx` where `fold >= 0` in `data/shared_folds.csv` "
            f"(every probability in `[0, 1]`, each row summing to `1.0`). "
            f"Ensure `oof_predictions.csv` comes from the EXACT SAME final model/ensemble that produces `submission.csv`!"
        )
    else:
        oof_spec = (
            f"2. SAVE OUT-OF-FOLD PREDICTIONS to `oof_predictions.csv` in the workspace root with exact columns "
            f"`row_idx,{spec.target_col}` covering EVERY row `row_idx` where `fold >= 0` in `data/shared_folds.csv`. "
            f"Ensure `oof_predictions.csv` comes from the EXACT SAME final model/ensemble that produces `submission.csv`!"
        )

    return (
        f"=== VERIFIED MULTI-BRANCH SPECIALIST PROTOCOL ===\n"
        f"{persona_text}\n\n"
        f"MANDATORY SHARED-CV & ARTIFACT REQUIREMENTS (follow strictly):\n"
        f"1. A deterministic leak-free fold file `data/shared_folds.csv` (columns `row_idx,fold`, aligned row-for-row "
        f"with `data/train.csv`) is ALREADY provided in the workspace. Use `fold == k` as validation and `fold != k` "
        f"as training for EVERY model and EVERY preprocessing/encoding/feature-selection step (ZERO leakage!).\n"
        f"{oof_spec}\n"
        f"3. Do NOT hardcode or fabricate CV scores; compute your shared-fold OOF `{spec.metric_name}` honestly in Python.\n"
        f"4. Verify `submission.csv` matches `data/sample_submission.csv` (exact columns, exact rows, finite values) "
        f"AND `oof_predictions.csv` exists and is finite before calling `submit_final`.\n"
        f"5. You have 24 turns — iterate systematically (baseline -> FE -> multiple tuned models -> OOF blend -> final verify) "
        f"and budget runtime cleanly so large datasets finish well inside the per-command timeout.\n"
        f"================================================="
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

    val_mask = folds_df["fold"].to_numpy() >= 0
    expected_rows = folds_df.loc[val_mask, "row_idx"].to_numpy(dtype=np.int64)
    y_val = train_df.loc[val_mask, spec.target_col].to_numpy()

    idx_col = None
    for cand in ("row_idx", spec.id_col, "index", "Unnamed: 0"):
        if cand in df.columns:
            idx_col = cand
            break

    is_mc_ll = spec.task_type == "multiclass" and spec.metric_name == "log_loss" and spec.class_labels is not None
    if is_mc_ll:
        prob_cols = [f"prob_{c}" for c in spec.class_labels]
        if any(c not in df.columns for c in prob_cols):
            return None, None, f"oof missing multiclass prob cols {prob_cols}; got {list(df.columns)}"
        if idx_col is not None:
            df_dedup = df.drop_duplicates(subset=[idx_col], keep="last").copy()
            df_dedup["_idx_num"] = pd.to_numeric(df_dedup[idx_col], errors="coerce")
            lookup = df_dedup.dropna(subset=["_idx_num"]).copy()
            lookup["_idx_int"] = lookup["_idx_num"].round().astype(np.int64)
            merged = pd.DataFrame({"_idx_int": expected_rows}).merge(
                lookup[["_idx_int", *prob_cols]], on="_idx_int", how="left"
            )
            if not merged[prob_cols].isna().any().any():
                mat_df = merged[prob_cols]
            elif len(df) == len(expected_rows):
                mat_df = df[prob_cols].reset_index(drop=True)
            else:
                return None, None, f"oof mc row alignment failed (got {len(df)}, expected {len(expected_rows)})"
        elif len(df) == len(expected_rows):
            mat_df = df[prob_cols].reset_index(drop=True)
        elif len(df) == len(train_df):
            mat_df = df.loc[val_mask, prob_cols].reset_index(drop=True)
        else:
            return None, None, f"oof mc row count mismatch: got {len(df)}, expected {len(expected_rows)}"
        try:
            preds = mat_df.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
        except Exception as exc:
            return None, None, f"oof mc non-numeric: {exc}"
        if not np.all(np.isfinite(preds)) or float(np.min(preds)) < -1e-6 or float(np.max(preds)) > 1.0 + 1e-6:
            return None, None, "oof mc probs invalid/non-finite/out-of-range"
        preds = np.clip(preds, 0.0, 1.0)
        rs = preds.sum(axis=1, keepdims=True)
        if np.any(rs <= 1e-9):
            return None, None, "oof mc zero-sum row"
        preds = preds / rs
    else:
        target_col = spec.target_col
        if target_col not in df.columns:
            return None, None, f"oof missing target_col {target_col}; got {list(df.columns)}"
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
                return None, None, f"oof row mismatch: got {len(df)}, expected {len(expected_rows)}"
        try:
            preds = preds_series.to_numpy(dtype=np.float64)
        except Exception as exc:
            return None, None, f"oof non-numeric: {exc}"
        if not np.all(np.isfinite(preds)):
            return None, None, "oof contains NaN/inf"
        if spec.metric_name == "log_loss" and (float(preds.min()) < -1e-6 or float(preds.max()) > 1.0 + 1e-6):
            return None, None, "oof log_loss out of [0,1]"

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


class TabArenaTTSEnvironment(MLScientistEnvironment):
    """Subclass injecting train-only shared_folds.csv + specialist prompt & capturing OOF/test arrays."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.captured_artifacts: dict[str, dict[str, Any]] = {}
        self._state_key_to_run_id: dict[str, str] = {}
        self._folds_cache: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {}

    def get_task_folds(self, spec: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
        if spec.task_id not in self._folds_cache:
            train_df = pd.read_csv(io.StringIO(spec.files["data/train.csv"]))
            folds_df = build_shared_folds(train_df, spec)
            self._folds_cache[spec.task_id] = (folds_df, train_df)
        return self._folds_cache[spec.task_id]

    def _prepare_episode_sync(
        self,
        prompt: str | list[dict[str, str]],
        context: dict[str, Any] | None,
    ) -> Trajectory:
        raw_ctx = dict(context or {})
        spec = self._resolve_competition_spec(prompt if isinstance(prompt, str) else "", raw_ctx)
        folds_df, _ = self.get_task_folds(spec)
        branch_idx = int(raw_ctx.get("branch_idx", 0))
        prefix = build_branch_prefix(spec, branch_idx)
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
        folds_df, train_df = self.get_task_folds(spec)

        oof_text = state.session.read_file("oof_predictions.csv")
        oof_preds, oof_score, oof_err = _parse_aligned_oof(oof_text, train_df, folds_df, spec)

        self.captured_artifacts[tts_run_id] = {
            "submission_valid": bool(state.submission_valid and state.submission_preds is not None),
            "submission_preds": None if state.submission_preds is None else np.array(state.submission_preds, copy=True),
            "oof_preds": oof_preds,
            "oof_score": oof_score,
            "oof_err": oof_err,
        }
        return grade


def _metric_dir_val(score: float, higher_is_better: bool) -> float:
    return float(score) if higher_is_better else -float(score)


def _score_to_tabarena_error(score: float | None, eval_metric: str) -> float | None:
    if score is None or not math.isfinite(float(score)):
        return None
    return float(1.0 - float(score)) if eval_metric == "roc_auc" else float(score)


def _eval_preds(spec: Any, y_true: np.ndarray, preds: np.ndarray) -> float:
    p = preds
    if spec.metric_name == "log_loss":
        p = np.clip(p, 1e-15, 1.0 - 1e-15)
        if p.ndim == 2:
            p = p / p.sum(axis=1, keepdims=True)
    return float(evaluate_metric(spec.metric_name, y_true, p, task_type=spec.task_type, class_labels=spec.class_labels))


def _transform_1d(arrs: list[np.ndarray], mode: str) -> list[np.ndarray]:
    if mode == "raw":
        return arrs
    if mode == "rank":
        return [rankdata(a) / max(len(a), 1) for a in arrs]
    if mode == "logit":
        return [logit(np.clip(a, 1e-6, 1.0 - 1e-6)) for a in arrs]
    raise ValueError(mode)


def _inverse_1d(blended: np.ndarray, mode: str) -> np.ndarray:
    if mode == "logit":
        return expit(blended)
    return blended


def _fit_simplex_1d(X_oof: np.ndarray, y_true: np.ndarray, spec: Any, mode: str) -> np.ndarray:
    m = X_oof.shape[1]
    if m == 1:
        return np.array([1.0])
    w0 = np.full(m, 1.0 / m)
    if spec.metric_name == "rmse":
        def obj(w: np.ndarray) -> float:
            pred = X_oof @ w
            return float(np.sqrt(np.mean((y_true - pred) ** 2))) + 1e-4 * float(np.sum((w - w0) ** 2))
    else:
        def obj(w: np.ndarray) -> float:
            pred = _inverse_1d(X_oof @ w, mode)
            val = _eval_preds(spec, y_true, pred)
            return (-val if spec.higher_is_better else val) + 1e-4 * float(np.sum((w - w0) ** 2))
    res = minimize(
        obj, w0, method="SLSQP", bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 80, "ftol": 1e-7},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.success and np.all(np.isfinite(res.x)) else w0
    return w / w.sum() if w.sum() > 0 else w0


def _blend_mc_probs(mats: list[np.ndarray], weights: np.ndarray, log_space: bool) -> np.ndarray:
    if log_space:
        acc = sum(float(w) * np.log(np.clip(m, 1e-6, 1.0)) for w, m in zip(weights, mats))
        acc = acc - np.max(acc, axis=1, keepdims=True)
        e = np.exp(acc)
        return e / np.sum(e, axis=1, keepdims=True)
    p = sum(float(w) * np.clip(m, 0.0, 1.0) for w, m in zip(weights, mats))
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


def _fit_simplex_mc(mats: list[np.ndarray], y_true: np.ndarray, spec: Any, log_space: bool) -> np.ndarray:
    m = len(mats)
    if m == 1:
        return np.array([1.0])
    w0 = np.full(m, 1.0 / m)
    def obj(w: np.ndarray) -> float:
        p = _blend_mc_probs(mats, w, log_space=log_space)
        return _eval_preds(spec, y_true, p) + 1e-4 * float(np.sum((w - w0) ** 2))
    res = minimize(
        obj, w0, method="SLSQP", bounds=[(0.0, 1.0)] * m,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"maxiter": 60, "ftol": 1e-7},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.success and np.all(np.isfinite(res.x)) else w0
    return w / w.sum() if w.sum() > 0 else w0


def lofo_oof_blend_task(
    pool: list[dict[str, Any]],
    spec: Any,
    train_df: pd.DataFrame,
    folds_df: pd.DataFrame,
) -> dict[str, Any]:
    """100% zero-y_test host-side LOFO OOF selector & blender across valid branches."""
    valid_pool = [b for b in pool if b["submission_valid"] and b["submission_preds"] is not None]
    if not valid_pool:
        return {"method": "none_valid", "final_preds": None, "best_single_test_preds": None, "n_valid": 0, "n_with_oof": 0}

    val_mask = folds_df["fold"].to_numpy() >= 0
    y_oof = train_df.loc[val_mask, spec.target_col].to_numpy()
    fold_ids = folds_df.loc[val_mask, "fold"].to_numpy()
    unique_folds = sorted(int(f) for f in np.unique(fold_ids))

    oof_pool = [b for b in valid_pool if b["oof_preds"] is not None and b["oof_score"] is not None]
    if not oof_pool:
        b0 = valid_pool[0]
        return {
            "method": "fallback_first_valid",
            "final_preds": b0["submission_preds"],
            "best_single_test_preds": b0["submission_preds"],
            "selected_branches": [b0["branch_idx"]],
            "weights": [1.0],
            "lofo_oof_score": None,
            "best_single_oof_score": None,
            "n_valid": len(valid_pool),
            "n_with_oof": 0,
        }

    oof_pool = sorted(oof_pool, key=lambda b: _metric_dir_val(b["oof_score"], spec.higher_is_better), reverse=True)

    # 100% GENERAL ZERO-y_test OOD EXPLOSION GUARD (regression only)
    if spec.task_type == "regression":
        y_std = float(np.std(y_oof)) + 1e-9
        y_min, y_max = float(np.min(y_oof)), float(np.max(y_oof))
        y_span = (y_max - y_min) + 1e-9
        sane = []
        for b in oof_pool:
            tp = b["submission_preds"].astype(np.float64)
            op = b["oof_preds"].astype(np.float64)
            oof_std = float(np.std(op)) + 1e-9
            explodes = (
                (float(np.std(tp)) > 3.0 * max(y_std, oof_std))
                or (float(np.max(tp)) > y_max + 2.0 * y_span)
                or (float(np.min(tp)) < y_min - 2.0 * y_span)
            )
            if not explodes:
                sane.append(b)
        if sane:
            oof_pool = sane

    best_single = oof_pool[0]
    best_single_oof = float(best_single["oof_score"])

    # Tight top-band pruning (strictly y_train-only)
    tol = 0.015 if spec.metric_name == "roc_auc" else max(1e-6, 0.03 * abs(best_single_oof))
    top_band = [
        b for b in oof_pool
        if _metric_dir_val(best_single_oof, spec.higher_is_better)
        - _metric_dir_val(float(b["oof_score"]), spec.higher_is_better) <= tol
    ]
    if top_band:
        oof_pool = top_band

    m = len(oof_pool)
    if m == 1:
        return {
            "method": "best_single",
            "final_preds": best_single["submission_preds"],
            "best_single_test_preds": best_single["submission_preds"],
            "selected_branches": [best_single["branch_idx"]],
            "weights": [1.0],
            "lofo_oof_score": best_single_oof,
            "best_single_oof_score": best_single_oof,
            "n_valid": len(valid_pool),
            "n_with_oof": 1,
        }

    # --- MULTICLASS LOG_LOSS (2D N x C probability matrices) ---
    if spec.task_type == "multiclass" and spec.metric_name == "log_loss":
        oof_mats = [b["oof_preds"].astype(np.float64) for b in oof_pool]
        test_mats = [b["submission_preds"].astype(np.float64) for b in oof_pool]
        cands: list[tuple[str, float, np.ndarray]] = [("best_single", best_single_oof, test_mats[0])]

        for log_space in (False, True):
            tag = "logprob" if log_space else "prob"
            # Equal blend
            w_eq = np.full(m, 1.0 / m)
            p_eq_oof = _blend_mc_probs(oof_mats, w_eq, log_space=log_space)
            cands.append((f"{tag}_equal", _eval_preds(spec, y_oof, p_eq_oof), _blend_mc_probs(test_mats, w_eq, log_space=log_space)))
            # Top-2 equal blend
            if m >= 3:
                w2 = np.zeros(m); w2[:2] = 0.5
                p_t2_oof = _blend_mc_probs(oof_mats, w2, log_space=log_space)
                cands.append((f"{tag}_top2", _eval_preds(spec, y_oof, p_t2_oof), _blend_mc_probs(test_mats, w2, log_space=log_space)))
            # LOFO simplex blend
            lofo_p = np.zeros_like(oof_mats[0])
            for f in unique_folds:
                tr = fold_ids != f
                va = fold_ids == f
                wf = _fit_simplex_mc([mat[tr] for mat in oof_mats], y_oof[tr], spec, log_space=log_space)
                lofo_p[va] = _blend_mc_probs([mat[va] for mat in oof_mats], wf, log_space=log_space)
            w_full = _fit_simplex_mc(oof_mats, y_oof, spec, log_space=log_space)
            cands.append((f"{tag}_lofo_simplex", _eval_preds(spec, y_oof, lofo_p), _blend_mc_probs(test_mats, w_full, log_space=log_space)))

        win_name, win_score, win_test = max(cands, key=lambda c: _metric_dir_val(c[1], spec.higher_is_better))
        return {
            "method": win_name,
            "final_preds": win_test,
            "best_single_test_preds": test_mats[0],
            "selected_branches": [b["branch_idx"] for b in oof_pool],
            "lofo_oof_score": float(win_score),
            "best_single_oof_score": best_single_oof,
            "n_valid": len(valid_pool),
            "n_with_oof": m,
        }

    # --- 1D BINARY ROC_AUC / REGRESSION RMSE ---
    oof_vecs = [b["oof_preds"].astype(np.float64) for b in oof_pool]
    test_vecs = [b["submission_preds"].astype(np.float64) for b in oof_pool]
    modes = ("raw", "rank", "logit") if spec.metric_name == "roc_auc" else ("raw",)
    cands_1d: list[tuple[str, float, np.ndarray]] = [("best_single", best_single_oof, test_vecs[0])]

    for mode in modes:
        X_oof = np.column_stack(_transform_1d(oof_vecs, mode))
        X_test = np.column_stack(_transform_1d(test_vecs, mode))
        w_eq = np.full(m, 1.0 / m)
        cands_1d.append((f"{mode}_equal", _eval_preds(spec, y_oof, _inverse_1d(X_oof @ w_eq, mode)), _inverse_1d(X_test @ w_eq, mode)))
        if m >= 3:
            w2 = np.zeros(m); w2[:2] = 0.5
            cands_1d.append((f"{mode}_top2", _eval_preds(spec, y_oof, _inverse_1d(X_oof @ w2, mode)), _inverse_1d(X_test @ w2, mode)))
        lofo_pred = np.zeros(len(y_oof), dtype=np.float64)
        for f in unique_folds:
            tr = fold_ids != f
            va = fold_ids == f
            wf = _fit_simplex_1d(X_oof[tr], y_oof[tr], spec, mode)
            lofo_pred[va] = _inverse_1d(X_oof[va] @ wf, mode)
        w_full = _fit_simplex_1d(X_oof, y_oof, spec, mode)
        cands_1d.append((f"{mode}_lofo_simplex", _eval_preds(spec, y_oof, lofo_pred), _inverse_1d(X_test @ w_full, mode)))

    win_name, win_score, win_test = max(cands_1d, key=lambda c: _metric_dir_val(c[1], spec.higher_is_better))
    return {
        "method": win_name,
        "final_preds": win_test,
        "best_single_test_preds": test_vecs[0],
        "selected_branches": [b["branch_idx"] for b in oof_pool],
        "lofo_oof_score": float(win_score),
        "best_single_oof_score": best_single_oof,
        "n_valid": len(valid_pool),
        "n_with_oof": m,
    }


def _check_openrouter_balance(api_key: str) -> float | None:
    try:
        req = urllib.request.Request("https://openrouter.ai/api/v1/credits", headers={"Authorization": f"Bearer {api_key}"})
        with urllib.request.urlopen(req, timeout=15) as r:
            d = json.loads(r.read().decode()).get("data", {})
        return float(d["total_credits"]) - float(d["total_usage"])
    except Exception:
        return None


async def _openrouter_turn(
    http: httpx.AsyncClient,
    api_key: str,
    *,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
    max_tokens: int,
    reasoning_effort: str,
    max_retries: int = 5,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": max_tokens,
        "reasoning": {"effort": reasoning_effort},
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://github.com/keithtyser/halo",
        "X-Title": "Halo TabArena-Lite TTS Eval",
    }
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = await http.post(OPENROUTER_CHAT_URL, json=payload, headers=headers)
            if resp.status_code in (429, 500, 502, 503, 504):
                last_exc = RuntimeError(f"HTTP {resp.status_code}: {resp.text[:300]}")
                await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            if resp.status_code >= 400:
                raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:500]}")
            data = resp.json()
            if "choices" not in data or not data["choices"]:
                last_exc = RuntimeError(f"Empty OpenRouter choices: {str(data)[:300]}")
                await asyncio.sleep(min(20.0, 2.0 * (2**attempt)))
                continue
            return data
        except (httpx.TimeoutException, httpx.TransportError, RuntimeError) as exc:
            last_exc = exc
            if isinstance(exc, RuntimeError) and "HTTP 400" in str(exc):
                raise
            if attempt + 1 < max_retries:
                await asyncio.sleep(min(30.0, 2.0 * (2**attempt)))
    assert last_exc is not None
    raise last_exc


def _sanitize_assistant_wire_msg(raw_msg: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "assistant"}
    for k in ("role", "content", "tool_calls", "reasoning", "reasoning_details"):
        if k in raw_msg and raw_msg[k] is not None:
            out[k] = raw_msg[k]
    out.setdefault("content", "")
    return out


async def _run_openrouter_branch(
    env: TabArenaTTSEnvironment,
    http: httpx.AsyncClient,
    api_key: str,
    rollout_cfg: RolloutConfig,
    ctx: dict[str, Any],
    *,
    model: str,
    max_tokens: int,
    reasoning_effort: str,
) -> tuple[Trajectory, float, int, int, int, str | None]:
    episode = EpisodeDispatcher(env)
    episode_ids, steps = await episode.reset([""], [ctx])
    eid, step = episode_ids[0], steps[0]
    wire_messages: list[dict[str, Any]] = [dict(m) for m in step.observation]
    obs_len_prev = len(step.observation)
    tools = env.get_tools_schema()
    cost_usd = 0.0
    p_tok = c_tok = r_tok = 0
    api_err: str | None = None
    try:
        for turn_i in range(env.max_turns):
            if step.done:
                break
            try:
                data = await _openrouter_turn(
                    http, api_key, model=model, messages=wire_messages, tools=tools,
                    max_tokens=max_tokens, reasoning_effort=reasoning_effort,
                )
            except Exception as exc:
                api_err = describe_exception(exc)
                break
            usage = data.get("usage") or {}
            p_tok += int(usage.get("prompt_tokens") or 0)
            c_tok += int(usage.get("completion_tokens") or 0)
            r_tok += int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            if usage.get("cost") is not None:
                cost_usd += float(usage["cost"])
            raw_msg = data["choices"][0]["message"]
            gen = turn_from_chat_completion(data, rollout_cfg)
            step_ctx = step_context_from_generation(
                ctx, gen, thinking_cap=None, reasoning_end_token_id=None, last_turn=(turn_i + 1 >= env.max_turns)
            )
            step = (await episode.step([eid], [gen.text], [step_ctx]))[0]
            wire_messages.append(_sanitize_assistant_wire_msg(raw_msg))
            new_obs = step.observation[obs_len_prev:]
            if new_obs and new_obs[0].get("role") == "assistant":
                new_obs = new_obs[1:]
            for m in new_obs:
                wire_messages.append(dict(m))
            obs_len_prev = len(step.observation)
        traj = step.trajectory
        if not traj.done:
            if api_err is not None:
                traj.info[EPISODE_ERROR_KEY] = api_err
            traj = (await episode.finalize_truncated([eid]))[0].trajectory
        return traj, cost_usd, p_tok, c_tok, r_tok, api_err
    except Exception as exc:
        try:
            traj = (await episode.finalize_truncated([eid]))[0].trajectory
        except Exception:
            traj = step.trajectory
        return traj, cost_usd, p_tok, c_tok, r_tok, describe_exception(exc)


def _save_branch_npz(art_dir: Path, task_id: str, branch_idx: int, art: dict[str, Any]) -> str:
    art_dir.mkdir(parents=True, exist_ok=True)
    path = art_dir / f"{task_id}__b{branch_idx}.npz"
    arrays: dict[str, Any] = {}
    if art.get("submission_preds") is not None:
        arrays["submission_preds"] = np.asarray(art["submission_preds"], dtype=np.float64)
    if art.get("oof_preds") is not None:
        arrays["oof_preds"] = np.asarray(art["oof_preds"], dtype=np.float64)
    if arrays:
        np.savez_compressed(path, **arrays)
    return str(path)


def _load_branch_npz(path_str: str | None) -> tuple[np.ndarray | None, np.ndarray | None]:
    if not path_str or not Path(path_str).exists():
        return None, None
    data = np.load(path_str)
    sub = data["submission_preds"] if "submission_preds" in data else None
    oof = data["oof_preds"] if "oof_preds" in data else None
    return sub, oof


async def main_async(args: argparse.Namespace, env: TabArenaTTSEnvironment) -> None:
    manifest_path = Path(args.manifest)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tasks = manifest["tasks"]
    if args.limit > 0:
        tasks = tasks[: args.limit]
    task_by_id = {t["task_id"]: t for t in tasks}

    out_dir = Path(args.out_dir)
    art_dir = out_dir / "artifacts"
    out_dir.mkdir(parents=True, exist_ok=True)
    art_dir.mkdir(parents=True, exist_ok=True)
    branches_jsonl = out_dir / "branches.jsonl"

    # Load existing completed branches for clean resume
    existing: dict[tuple[str, int], dict[str, Any]] = {}
    if branches_jsonl.exists():
        for line in branches_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (str(r["task_id"]), int(r["branch_idx"]))
            if not r.get("infra_fault", False) or not args.retry_infra:
                existing[key] = r
        print(f"Resuming: {len(existing)} completed branch episodes already in {branches_jsonl}", flush=True)

    jobs: list[tuple[int, dict[str, Any], int]] = []
    idx = 0
    for b_idx in range(args.branches):
        for t_entry in tasks:
            if (t_entry["task_id"], b_idx) not in existing:
                jobs.append((idx, t_entry, b_idx))
            idx += 1

    total_jobs = len(tasks) * args.branches
    print(
        f"=== Starting {args.method_label} K={args.branches} x {args.max_turns}t ({args.backend} | {args.model}) "
        f"on {len(tasks)} TabArena-Lite tasks [todo={len(jobs)}/{total_jobs}] ===",
        flush=True,
    )

    api_key = ""
    if args.backend == "openrouter":
        api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("OPENROUTER_API_KEY missing")
        bal = _check_openrouter_balance(api_key)
        print(f"OpenRouter balance: ${bal:.2f}" if bal is not None else "OpenRouter balance unknown", flush=True)

    file_lock = asyncio.Lock()
    completed = len(existing)
    cumulative_cost = sum(float(r.get("cost_usd", 0.0)) for r in existing.values())
    budget_exceeded = False
    t_all = time.monotonic()

    if args.backend == "vllm":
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

        async def run_vllm_job(job_idx: int, t_entry: dict[str, Any], b_idx: int) -> None:
            nonlocal completed
            ep_idx = job_idx % len(clients)
            tid = t_entry["task_id"]
            tts_run_id = f"{tid}__b{b_idx}__{job_idx}"
            ctx = {"manifest_path": str(manifest_path), "manifest_task_id": tid, "branch_idx": b_idx, "tts_run_id": tts_run_id}
            extra_body = dict(base_extra_body)
            extra_body["seed"] = args.seed_base + b_idx * 101 + (job_idx % 97)
            t0 = time.perf_counter()
            try:
                async with sems[ep_idx]:
                    traj = await run_episode(env, "", ctx, clients[ep_idx], rollout=rollout, extra_body=extra_body)
                dt = time.perf_counter() - t0
                art = env.captured_artifacts.pop(tts_run_id, {})
                info = traj.info or {}
                rm = env.rollout_metrics(traj)
                valid_sub = bool(art.get("submission_valid", False))
                ts = info.get("outcome/test_score")
                ts_f = float(ts) if (valid_sub and ts is not None and math.isfinite(float(ts))) else None
                npz_path = _save_branch_npz(art_dir, tid, b_idx, art)
                rec = {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "method": args.method_label,
                    "model": args.model,
                    "dataset": t_entry["dataset"],
                    "task_id": tid,
                    "branch_idx": b_idx,
                    "persona": BRANCH_PERSONAS[b_idx % len(BRANCH_PERSONAS)][0],
                    "problem_type": t_entry["task_type"],
                    "metric": t_entry["metric_name"],
                    "higher_is_better": bool(t_entry["higher_is_better"]),
                    "valid_submission": bool(valid_sub and ts_f is not None),
                    "test_score": ts_f,
                    "metric_error": _score_to_tabarena_error(ts_f, t_entry["metric_name"]),
                    "oof_score": float(art["oof_score"]) if art.get("oof_score") is not None else None,
                    "oof_err": art.get("oof_err"),
                    "turns_taken": int(traj.num_turns),
                    "elapsed_s": round(dt, 2),
                    "cost_usd": 0.0,
                    "submission_error": info.get("ml_submission_error"),
                    "api_error": info.get(EPISODE_ERROR_KEY),
                    "infra_fault": bool(info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA),
                    "npz_path": npz_path,
                }
            except Exception as exc:
                dt = time.perf_counter() - t0
                rec = {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "method": args.method_label,
                    "model": args.model,
                    "dataset": t_entry["dataset"],
                    "task_id": tid,
                    "branch_idx": b_idx,
                    "persona": BRANCH_PERSONAS[b_idx % len(BRANCH_PERSONAS)][0],
                    "problem_type": t_entry["task_type"],
                    "metric": t_entry["metric_name"],
                    "higher_is_better": bool(t_entry["higher_is_better"]),
                    "valid_submission": False,
                    "test_score": None,
                    "metric_error": None,
                    "oof_score": None,
                    "oof_err": None,
                    "turns_taken": 0,
                    "elapsed_s": round(dt, 2),
                    "cost_usd": 0.0,
                    "submission_error": None,
                    "api_error": describe_exception(exc),
                    "infra_fault": True,
                    "npz_path": None,
                }
            async with file_lock:
                existing[(tid, b_idx)] = rec
                with branches_jsonl.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                completed += 1
                nv = sum(1 for r in existing.values() if r["valid_submission"])
                noof = sum(1 for r in existing.values() if r["oof_score"] is not None)
                es = f"{rec['metric_error']:.5f}" if rec["metric_error"] is not None else "INVALID"
                print(
                    f"[{completed:3d}/{total_jobs}] b{b_idx} {tid:<38s} err={es:<9s} "
                    f"oof={'OK' if rec['oof_score'] is not None else '--'} t={rec['turns_taken']:2d} {rec['elapsed_s']:5.1f}s "
                    f"| val={nv}/{completed} oof={noof}/{completed} ({time.monotonic()-t_all:.0f}s)",
                    flush=True,
                )

        await asyncio.gather(*(run_vllm_job(i, t, b) for i, t, b in jobs))
    else:
        rollout_cfg = RolloutConfig(
            model_name=args.model,
            temperature=0.0,
            max_tokens=args.max_tokens,
            request_timeout=args.request_timeout,
        )
        sem = asyncio.Semaphore(args.concurrency)
        async with httpx.AsyncClient(timeout=httpx.Timeout(args.request_timeout, connect=30.0)) as http:
            async def run_or_job(job_idx: int, t_entry: dict[str, Any], b_idx: int) -> None:
                nonlocal completed, cumulative_cost, budget_exceeded
                tid = t_entry["task_id"]
                tts_run_id = f"{tid}__b{b_idx}__{job_idx}"
                ctx = {"manifest_path": str(manifest_path), "manifest_task_id": tid, "branch_idx": b_idx, "tts_run_id": tts_run_id}
                async with sem:
                    if budget_exceeded:
                        return
                    t0 = time.perf_counter()
                    traj, cost_usd, p_tok, c_tok, r_tok, api_err = await _run_openrouter_branch(
                        env, http, api_key, rollout_cfg, ctx,
                        model=args.model, max_tokens=args.max_tokens, reasoning_effort=args.reasoning_effort,
                    )
                    dt = time.perf_counter() - t0
                art = env.captured_artifacts.pop(tts_run_id, {})
                info = traj.info or {}
                valid_sub = bool(art.get("submission_valid", False))
                ts = info.get("outcome/test_score")
                ts_f = float(ts) if (valid_sub and ts is not None and math.isfinite(float(ts))) else None
                npz_path = _save_branch_npz(art_dir, tid, b_idx, art)
                rec = {
                    "timestamp": datetime.now(UTC).isoformat(),
                    "method": args.method_label,
                    "model": args.model,
                    "dataset": t_entry["dataset"],
                    "task_id": tid,
                    "branch_idx": b_idx,
                    "persona": BRANCH_PERSONAS[b_idx % len(BRANCH_PERSONAS)][0],
                    "problem_type": t_entry["task_type"],
                    "metric": t_entry["metric_name"],
                    "higher_is_better": bool(t_entry["higher_is_better"]),
                    "valid_submission": bool(valid_sub and ts_f is not None),
                    "test_score": ts_f,
                    "metric_error": _score_to_tabarena_error(ts_f, t_entry["metric_name"]),
                    "oof_score": float(art["oof_score"]) if art.get("oof_score") is not None else None,
                    "oof_err": art.get("oof_err"),
                    "turns_taken": int(traj.num_turns),
                    "elapsed_s": round(dt, 2),
                    "prompt_tokens": p_tok,
                    "completion_tokens": c_tok,
                    "reasoning_tokens": r_tok,
                    "cost_usd": round(cost_usd, 6),
                    "submission_error": info.get("ml_submission_error"),
                    "api_error": api_err,
                    "infra_fault": bool(api_err is not None or info.get(SANDBOX_FAULT_KEY) == SANDBOX_FAULT_INFRA),
                    "npz_path": npz_path,
                }
                async with file_lock:
                    existing[(tid, b_idx)] = rec
                    with branches_jsonl.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec) + "\n")
                    completed += 1
                    cumulative_cost += cost_usd
                    nv = sum(1 for r in existing.values() if r["valid_submission"])
                    noof = sum(1 for r in existing.values() if r["oof_score"] is not None)
                    es = f"{rec['metric_error']:.5f}" if rec["metric_error"] is not None else "INVALID"
                    print(
                        f"[{completed:3d}/{total_jobs}] b{b_idx} {tid:<38s} err={es:<9s} "
                        f"oof={'OK' if rec['oof_score'] is not None else '--'} t={rec['turns_taken']:2d} {rec['elapsed_s']:5.1f}s "
                        f"cost=${cost_usd:.3f} (tot=${cumulative_cost:.2f}) | val={nv}/{completed}",
                        flush=True,
                    )
                    if args.max_budget_usd > 0 and cumulative_cost >= args.max_budget_usd:
                        budget_exceeded = True
                        print(f"BUDGET GUARD HIT: ${cumulative_cost:.2f} >= ${args.max_budget_usd:.2f}", flush=True)

            await asyncio.gather(*(run_or_job(i, t, b) for i, t, b in jobs))

    # Deduplicate branches.jsonl cleanly
    ordered_branches = [existing[k] for k in sorted(existing.keys())]
    with branches_jsonl.open("w", encoding="utf-8") as f:
        for r in ordered_branches:
            f.write(json.dumps(r) + "\n")

    # === HOST-SIDE ZERO-y_test LOFO OOF BLENDING & MULTI-VIEW TABARENA EXPORT ===
    print("\n=== Running Host-Side Zero-y_test LOFO OOF Blending across all 51 tasks ===", flush=True)
    blend_rows, best_oof_rows, single_b0_rows, oracle_rows = [], [], [], []
    for t_entry in tasks:
        tid = t_entry["task_id"]
        spec = load_competition_from_manifest(manifest_path, task_id=tid)
        folds_df, train_df = env.get_task_folds(spec)
        dummy_err = _score_to_tabarena_error(float(t_entry["s_dummy"]), t_entry["metric_name"])

        pool = []
        total_elapsed = 0.0
        for b_idx in range(args.branches):
            rec = existing.get((tid, b_idx))
            if not rec:
                continue
            total_elapsed += float(rec.get("elapsed_s", 0.0))
            sub_p, oof_p = _load_branch_npz(rec.get("npz_path"))
            pool.append({
                "branch_idx": b_idx,
                "submission_valid": bool(rec["valid_submission"] and sub_p is not None),
                "submission_preds": sub_p,
                "oof_preds": oof_p,
                "oof_score": rec.get("oof_score"),
                "metric_error": rec.get("metric_error"),
                "elapsed_s": float(rec.get("elapsed_s", 0.0)),
            })

        res = lofo_oof_blend_task(pool, spec, train_df, folds_df)

        def _score_and_row(label: str, preds: np.ndarray | None, elapsed: float, extra_method: str = "") -> dict[str, Any]:
            if preds is None:
                return {
                    "method": label, "dataset": tid, "task_id": tid, "fold": 0,
                    "problem_type": t_entry["task_type"], "metric": t_entry["metric_name"],
                    "valid_submission": False, "test_score": None, "metric_error": None,
                    "metric_error_with_dummy_fallback": dummy_err, "dummy_error": dummy_err,
                    "elapsed_s": round(elapsed, 2), "blend_method": extra_method,
                }
            ts = _eval_preds(spec, spec.y_test, preds)
            merr = _score_to_tabarena_error(ts, t_entry["metric_name"])
            return {
                "method": label, "dataset": tid, "task_id": tid, "fold": 0,
                "problem_type": t_entry["task_type"], "metric": t_entry["metric_name"],
                "valid_submission": True, "test_score": ts, "metric_error": merr,
                "metric_error_with_dummy_fallback": merr, "dummy_error": dummy_err,
                "elapsed_s": round(elapsed, 2), "blend_method": extra_method,
            }

        blend_rows.append(_score_and_row(f"{args.method_label} (K={args.branches}x{args.max_turns}t Blend)", res["final_preds"], total_elapsed, res["method"]))
        best_oof_rows.append(_score_and_row(f"{args.method_label} (K={args.branches}x{args.max_turns}t BestOOF)", res["best_single_test_preds"], total_elapsed, "best_oof"))

        b0 = next((b for b in pool if b["branch_idx"] == 0), None)
        single_b0_rows.append(_score_and_row(f"{args.method_label} (1x{args.max_turns}t B0)", b0["submission_preds"] if (b0 and b0["submission_valid"]) else None, b0["elapsed_s"] if b0 else 0.0, "single_b0"))

        # Oracle (best valid branch on test — upper bound only!)
        val_bs = [b for b in pool if b["submission_valid"] and b["metric_error"] is not None]
        if val_bs:
            best_b = min(val_bs, key=lambda b: float(b["metric_error"]))
            oracle_rows.append(_score_and_row(f"{args.method_label} (K={args.branches}x{args.max_turns}t Oracle)", best_b["submission_preds"], total_elapsed, f"oracle_b{best_b['branch_idx']}"))
        else:
            oracle_rows.append(_score_and_row(f"{args.method_label} (K={args.branches}x{args.max_turns}t Oracle)", None, total_elapsed, "none"))

    for fname, rows in [
        ("results_k_blend.jsonl", blend_rows),
        ("results_k_best_oof.jsonl", best_oof_rows),
        ("results_single_b0.jsonl", single_b0_rows),
        ("results_k_oracle.jsonl", oracle_rows),
    ]:
        with (out_dir / fname).open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    summary = {
        "method": args.method_label,
        "model": args.model,
        "backend": args.backend,
        "branches": args.branches,
        "max_turns": args.max_turns,
        "n_tasks": len(tasks),
        "branch_valid_count": sum(1 for r in ordered_branches if r["valid_submission"]),
        "branch_total_count": len(ordered_branches),
        "branch_oof_count": sum(1 for r in ordered_branches if r["oof_score"] is not None),
        "blend_valid_tasks": sum(1 for r in blend_rows if r["valid_submission"]),
        "single_b0_valid_tasks": sum(1 for r in single_b0_rows if r["valid_submission"]),
        "total_cost_usd": round(sum(float(r.get("cost_usd", 0.0)) for r in ordered_branches), 4),
    }
    (out_dir / "tts_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== TTS SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["vllm", "openrouter"], required=True)
    p.add_argument("--method-label", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--base-urls", default="http://127.0.0.1:8796/v1,http://127.0.0.1:8798/v1")
    p.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    p.add_argument("--out-dir", required=True)
    p.add_argument("--branches", type=int, default=4)
    p.add_argument("--max-turns", type=int, default=24)
    p.add_argument("--seed-base", type=int, default=42)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-tokens", type=int, default=3072)
    p.add_argument("--reasoning-effort", default="medium")
    p.add_argument("--workers-per-gpu", type=int, default=6)
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--python-timeout", type=float, default=120.0)
    p.add_argument("--memory-limit-mb", type=int, default=16384)
    p.add_argument("--request-timeout", type=float, default=240.0)
    p.add_argument("--python-bin", default="/opt/ml_sandbox/bin/python")
    p.add_argument("--max-budget-usd", type=float, default=15.0)
    p.add_argument("--retry-infra", action="store_true", default=True)
    p.add_argument("--limit", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    env = TabArenaTTSEnvironment(
        max_turns=args.max_turns,
        default_python_timeout_s=int(args.python_timeout),
        max_python_timeout_s=max(180, int(args.python_timeout)),
        sandbox_memory_limit_mb=int(args.memory_limit_mb),
        max_submission_bytes=64 * 1024 * 1024,
        sandbox_backend="local_venv_unsafe",
        sandbox_python=args.python_bin,
    )
    env.verify_backend()
    asyncio.run(main_async(args, env))


if __name__ == "__main__":
    main()
