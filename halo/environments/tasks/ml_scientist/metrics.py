"""Pure NumPy/SciPy tabular ML evaluation metrics and normalized skill-reward mapping."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import rankdata

MetricFn = Callable[[np.ndarray, np.ndarray], float]


@dataclass(frozen=True)
class MetricSpec:
    """Metadata and callable for a competition evaluation metric."""

    name: str
    fn: MetricFn
    higher_is_better: bool
    task_type: str
    prediction_kind: str


def _validate_pair(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    if yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty")
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true has {yt.shape[0]} rows, y_pred has {yp.shape[0]} rows")
    if not np.all(np.isfinite(yt)):
        raise ValueError("y_true contains non-finite values")
    if not np.all(np.isfinite(yp)):
        raise ValueError("y_pred contains non-finite values")
    return yt, yp


def _require_finite_score(name: str, value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} produced a non-finite score ({value!r}); predictions likely overflowed")
    return float(value)


def roc_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact binary ROC AUC via average-rank Mann-Whitney U statistic (matches sklearn with ties)."""
    yt, yp = _validate_pair(y_true, y_pred)
    pos = yt > 0.5
    n_pos = int(np.sum(pos))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("roc_auc is undefined when y_true contains only a single class")
    ranks = rankdata(yp, method="average")
    pos_rank_sum = float(np.sum(ranks[pos]))
    score = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return _require_finite_score("roc_auc", float(score))


def pr_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Exact binary Average Precision / PR AUC with sklearn-equivalent tie grouping."""
    yt, yp = _validate_pair(y_true, y_pred)
    y_bin = (yt > 0.5).astype(np.float64)
    n_pos = float(np.sum(y_bin))
    if n_pos <= 0.0:
        raise ValueError("pr_auc is undefined when y_true contains no positive examples")
    desc_idx = np.argsort(-yp, kind="mergesort")
    yp_sorted = yp[desc_idx]
    y_sorted = y_bin[desc_idx]

    distinct_mask = np.diff(yp_sorted) != 0
    threshold_idxs = np.r_[np.flatnonzero(distinct_mask), y_sorted.size - 1]

    tps = np.cumsum(y_sorted)[threshold_idxs]
    fps = (threshold_idxs + 1).astype(np.float64) - tps
    precision = tps / (tps + fps)
    recall = tps / n_pos
    recall_deltas = np.diff(np.r_[0.0, recall])
    return _require_finite_score("pr_auc", float(np.sum(recall_deltas * precision)))


def log_loss(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-15) -> float:
    """Binary cross-entropy log loss with safe probability clipping."""
    yt, yp = _validate_pair(y_true, y_pred)
    y_bin = (yt > 0.5).astype(np.float64)
    probs = np.clip(yp, eps, 1.0 - eps)
    score = float(-np.mean(y_bin * np.log(probs) + (1.0 - y_bin) * np.log(1.0 - probs)))
    return _require_finite_score("log_loss", score)


def multiclass_log_loss(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    class_labels: Sequence[int] | None = None,
    eps: float = 1e-15,
) -> float:
    """Exact multiclass log loss (matches sklearn/AutoGluon/TabArena: row-renormalize + clip [1e-15, 1-1e-15])."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.size == 0 or yp.ndim != 2 or yp.shape[0] != yt.size:
        raise ValueError(f"multiclass_log_loss shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    if not np.all(np.isfinite(yt)) or not np.all(np.isfinite(yp)):
        raise ValueError("multiclass_log_loss received non-finite values")
    if float(np.min(yp)) < -1e-6:
        raise ValueError(f"multiclass_log_loss received negative probabilities: min={float(np.min(yp)):.4g}")
    probs = np.clip(yp, 0.0, None)
    row_sums = probs.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 1e-12):
        raise ValueError("multiclass_log_loss received zero-sum probability row")
    probs = probs / row_sums
    probs = np.clip(probs, eps, 1.0 - eps)
    # AutoGluon/sklearn clip then renormalize or extract true class prob after row-norm + clip:
    # TabArena _fast_log_loss clips true_class_prob to [1e-15, 1-1e-15] after pre-normalized probs.
    yt_int = np.rint(yt).astype(np.int64)
    if class_labels is not None:
        label_to_col = {int(lbl): idx for idx, lbl in enumerate(class_labels)}
        col_idx = np.array([label_to_col[int(v)] for v in yt_int], dtype=np.int64)
    else:
        col_idx = yt_int
    if int(np.min(col_idx)) < 0 or int(np.max(col_idx)) >= probs.shape[1]:
        raise ValueError(f"multiclass_log_loss class index out of bounds for C={probs.shape[1]}")
    true_p = probs[np.arange(yt.size), col_idx]
    score = float(-np.mean(np.log(true_p)))
    return _require_finite_score("log_loss", score)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Error."""
    yt, yp = _validate_pair(y_true, y_pred)
    diff = yt - yp
    with np.errstate(over="ignore", invalid="ignore"):
        sq = diff * diff
        score = float(np.sqrt(np.mean(sq)))
    return _require_finite_score("rmse", score)


def rmsle(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Root Mean Squared Logarithmic Error; rejects negative targets or predictions instead of silently clipping."""
    yt, yp = _validate_pair(y_true, y_pred)
    if float(np.min(yt)) < 0.0:
        raise ValueError(f"rmsle requires non-negative y_true (got min {float(np.min(yt)):.4g})")
    if float(np.min(yp)) < 0.0:
        raise ValueError(f"rmsle requires non-negative predictions (got min {float(np.min(yp)):.4g})")
    diff = np.log1p(yt) - np.log1p(yp)
    score = float(np.sqrt(np.mean(diff * diff)))
    return _require_finite_score("rmsle", score)


def macro_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    threshold: float = 0.5,
    task_type: str = "binary",
    class_labels: Sequence[int] | None = None,
) -> float:
    """Macro-averaged F1 score respecting explicit ``task_type`` (``binary`` or ``multiclass``) and ``class_labels``."""
    yt, yp = _validate_pair(y_true, y_pred)
    if task_type not in ("binary", "multiclass"):
        raise ValueError(f"macro_f1 task_type must be 'binary' or 'multiclass', got {task_type!r}")
    if not np.all(np.isclose(yt, np.rint(yt), atol=1e-9)):
        raise ValueError("macro_f1 requires integer class labels in y_true")
    y_true_int = np.rint(yt).astype(np.int64)

    if task_type == "binary":
        if float(np.min(yp)) < -1e-9 or float(np.max(yp)) > 1.0 + 1e-9:
            raise ValueError(
                f"binary macro_f1 predictions must be labels in {{0, 1}} or probabilities in [0, 1]; "
                f"got range [{float(np.min(yp)):.4g}, {float(np.max(yp)):.4g}]"
            )
        y_pred_int = (yp >= threshold).astype(np.int64)
        allowed = tuple(int(c) for c in class_labels) if class_labels is not None else (0, 1)
    else:
        if not np.all(np.isclose(yp, np.rint(yp), atol=1e-9)):
            raise ValueError("multiclass macro_f1 requires exact integer class predictions (no fractional values)")
        y_pred_int = np.rint(yp).astype(np.int64)
        if class_labels is not None:
            allowed = tuple(int(c) for c in class_labels)
            allowed_set = set(allowed)
            bad_preds = sorted(int(c) for c in np.unique(y_pred_int) if int(c) not in allowed_set)
            if bad_preds:
                raise ValueError(
                    f"multiclass macro_f1 received out-of-vocabulary class predictions {bad_preds}; "
                    f"allowed labels={list(allowed)}"
                )
        else:
            allowed = tuple(int(c) for c in np.unique(np.concatenate([y_true_int, y_pred_int])))

    classes = sorted(set(allowed) | {int(c) for c in np.unique(y_true_int)} | {int(c) for c in np.unique(y_pred_int)})
    f1_scores = []
    for cls in classes:
        tp = int(np.sum((y_true_int == cls) & (y_pred_int == cls)))
        fp = int(np.sum((y_true_int != cls) & (y_pred_int == cls)))
        fn = int(np.sum((y_true_int == cls) & (y_pred_int != cls)))
        denom = 2 * tp + fp + fn
        f1_scores.append(0.0 if denom == 0 else (2.0 * tp) / denom)
    return _require_finite_score("macro_f1", float(np.mean(f1_scores)) if f1_scores else 0.0)


METRIC_SPECS: dict[str, MetricSpec] = {
    "roc_auc": MetricSpec("roc_auc", roc_auc, True, "binary", "probability"),
    "pr_auc": MetricSpec("pr_auc", pr_auc, True, "binary", "probability"),
    "log_loss": MetricSpec("log_loss", log_loss, False, "binary", "probability"),
    "macro_f1": MetricSpec("macro_f1", macro_f1, True, "binary", "class_or_prob"),
    "rmse": MetricSpec("rmse", rmse, False, "regression", "continuous"),
    "rmsle": MetricSpec("rmsle", rmsle, False, "regression", "non_negative"),
}

HIGHER_IS_BETTER: dict[str, bool] = {name: spec.higher_is_better for name, spec in METRIC_SPECS.items()}


def get_metric_spec(metric_name: str) -> MetricSpec:
    """Resolve a metric name (case-insensitive) to its :class:`MetricSpec`."""
    key = metric_name.strip().lower()
    if key not in METRIC_SPECS:
        raise ValueError(f"Unknown metric {metric_name!r}; expected one of {sorted(METRIC_SPECS)}")
    return METRIC_SPECS[key]


def evaluate_metric(
    metric_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    task_type: str | None = None,
    class_labels: Sequence[int] | None = None,
) -> float:
    """Compute ``metric_name`` on ``(y_true, y_pred)`` with optional classification metadata."""
    spec = get_metric_spec(metric_name)
    if spec.name == "macro_f1":
        resolved_type = task_type or spec.task_type
        return macro_f1(y_true, y_pred, task_type=resolved_type, class_labels=class_labels)
    if spec.name == "log_loss" and (task_type == "multiclass" or np.asarray(y_pred).ndim == 2):
        return multiclass_log_loss(y_true, y_pred, class_labels=class_labels)
    return spec.fn(y_true, y_pred)


def beat_baseline(score: float | None, s_base: float, higher_is_better: bool) -> bool:
    """Whether ``score`` strictly improves upon the baseline anchor ``s_base``."""
    if score is None or not math.isfinite(score):
        return False
    return score > s_base if higher_is_better else score < s_base


def validate_reward_anchors(s_dummy: float, s_base: float, s_ceiling: float, higher_is_better: bool) -> None:
    """Ensure ``(s_dummy, s_base, s_ceiling)`` are finite and strictly ordered in metric orientation."""
    if not (math.isfinite(s_dummy) and math.isfinite(s_base) and math.isfinite(s_ceiling)):
        raise ValueError(f"Reference anchors must be finite, got ({s_dummy}, {s_base}, {s_ceiling})")
    sign = 1.0 if higher_is_better else -1.0
    u_dummy = sign * float(s_dummy)
    u_base = sign * float(s_base)
    u_ceil = sign * float(s_ceiling)
    if not (u_dummy < u_base < u_ceil):
        direction = "s_dummy < s_base < s_ceiling" if higher_is_better else "s_dummy > s_base > s_ceiling"
        raise ValueError(
            f"Unordered reward anchors (expected {direction} for higher_is_better={higher_is_better}): "
            f"s_dummy={s_dummy}, s_base={s_base}, s_ceiling={s_ceiling}"
        )


def compute_skill_reward(
    score: float | None,
    s_dummy: float,
    s_base: float,
    s_ceiling: float,
    higher_is_better: bool,
) -> float:
    """Map a raw metric score into a strictly non-negative normalized skill reward in ``[0.0, 1.0]``.

    Piecewise schedule:
    - ``0.0``: invalid or non-finite score.
    - ``0.05``: valid submission at or worse than ``s_dummy``.
    - ``[0.05, 0.35]``: linear interpolation from ``s_dummy`` to ``s_base``.
    - ``[0.35, 1.0]``: linear interpolation from ``s_base`` toward ``s_ceiling``, clamped at ``1.0``.
    """
    validate_reward_anchors(s_dummy, s_base, s_ceiling, higher_is_better)
    if score is None or not math.isfinite(score):
        return 0.0

    sign = 1.0 if higher_is_better else -1.0
    u = sign * float(score)
    u_dummy = sign * float(s_dummy)
    u_base = sign * float(s_base)
    u_ceil = sign * float(s_ceiling)

    if u <= u_dummy:
        return 0.05
    if u <= u_base:
        frac = (u - u_dummy) / (u_base - u_dummy)
        reward = 0.05 + 0.30 * frac
    else:
        frac = min(1.0, (u - u_base) / (u_ceil - u_base))
        reward = 0.35 + 0.65 * frac
    return float(min(1.0, max(0.0, reward)))
