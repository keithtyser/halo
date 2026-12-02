#!/usr/bin/env python
"""Zero-strawman 2026 tabular model benchmark on the 20 held-out real-world TabArena/BeyondArena tasks.

Evaluates LightGBM, XGBoost, CatBoost, a leak-free shift-honest 3-family GBDT ensemble, NVIDIA Kumo Tabular
(Small 28M, Medium 62M, Large 215M), and optionally TabPFN-3.5 on the exact manifest splits and metrics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import importlib.util  # noqa: E402


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_metrics = _load_module("ml_scientist_metrics_standalone", "halo/environments/tasks/ml_scientist/metrics.py")
beat_baseline = _metrics.beat_baseline
compute_skill_reward = _metrics.compute_skill_reward
evaluate_metric = _metrics.evaluate_metric

_prep = _load_module("prepare_tabarena_eval_standalone", "scripts/prepare_tabarena_eval.py")
_encode_features = _prep._encode_features
_fit_cv_family = _prep._fit_cv_family
_make_split_honest_folds = _prep._make_split_honest_folds
_resolve_entry_path = _prep._resolve_entry_path
_score_predictions = _prep._score_predictions
_select_oof_blend = _prep._select_oof_blend

DEFAULT_MANIFEST = Path("/home/keith/halo-scratch/eval_datasets/real_world/manifest.json")
DEFAULT_OUTPUT = Path("/home/keith/halo-scratch/evals/tabular_baselines_2026/summary.json")


def _prepare_kumo_frames(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    id_col: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Leak-free feature preparation for NVIDIA KumoTabular inferred strictly from train_df."""
    import sdm  # noqa: PLC0415

    cols = [c for c in feature_cols if c != id_col]
    x_tr = train_df[cols].copy()
    x_te = test_df[cols].copy()
    overrides: dict[str, str] = {}

    extra_tr: dict[str, pd.Series] = {}
    extra_te: dict[str, pd.Series] = {}
    for col in list(x_tr.columns):
        s_tr = x_tr[col]
        s_te = x_te[col]
        if pd.api.types.is_bool_dtype(s_tr):
            x_tr[col] = s_tr.astype(np.float32)
            x_te[col] = s_te.astype(np.float32)
            overrides[col] = "numerical"
        elif pd.api.types.is_numeric_dtype(s_tr):
            tr_num = pd.to_numeric(s_tr, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
            te_num = pd.to_numeric(s_te, errors="coerce").replace([np.inf, -np.inf], np.nan).astype(np.float32)
            x_tr[col] = tr_num
            x_te[col] = te_num
            overrides[col] = "numerical"
        else:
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
                overrides[col] = "numerical"
                overrides[f"{col}_year"] = "numerical"
                overrides[f"{col}_month"] = "numerical"
                overrides[f"{col}_dow"] = "numerical"
            else:
                # Keep all string/object features as native categorical columns for Kumo's AlignCategories pipeline.
                x_tr[col] = s_tr.fillna("__MISSING__").astype(str)
                x_te[col] = s_te.fillna("__MISSING__").astype(str)
                overrides[col] = "categorical"

    if extra_tr:
        x_tr = pd.concat([x_tr, pd.DataFrame(extra_tr, index=x_tr.index)], axis=1)
        x_te = pd.concat([x_te, pd.DataFrame(extra_te, index=x_te.index)], axis=1)

    stypes = sdm.infer_stypes(x_tr, overrides=overrides, text="drop", id="drop", unsupported="drop")
    kept = [c for c in x_tr.columns if c in stypes]
    return x_tr[kept], x_te[kept], stypes


def _eval_kumo_model(
    size: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_te: np.ndarray,
    entry: dict[str, Any],
    *,
    num_estimators: int,
    device: str,
    seed: int,
) -> tuple[float, float, dict[str, Any]]:
    """Evaluate NVIDIA KumoTabular (small/medium/large) on one task split without touching y_test during fit."""
    import sdm  # noqa: PLC0415
    import torch  # noqa: PLC0415

    target_col = entry["target_col"]
    task_type = entry["task_type"]
    metric = entry.get("metric_name") or entry["metric"]
    num_classes = entry["num_classes"]
    feature_cols = [c for c in train_df.columns if c != target_col]
    y_tr = train_df[target_col].to_numpy()
    log_target = task_type == "regression" and metric == "rmsle"

    t0 = time.perf_counter()
    x_tr, x_te, stypes = _prepare_kumo_frames(train_df, test_df, feature_cols, entry.get("id_col"))
    tt_x_tr = sdm.TableTensor.from_pandas(x_tr, stypes=stypes, device=device)
    tt_x_te = sdm.TableTensor.from_pandas(x_te, stypes=stypes, device=device)

    sdm_task = "classification" if task_type in ("binary", "multiclass") else "regression"
    if sdm_task == "classification":
        y_df = pd.DataFrame({target_col: y_tr.astype(int)})
        tt_y = sdm.TableTensor.from_pandas(y_df, stypes={target_col: "categorical"}, device=device)[target_col]
    else:
        y_fit = np.log1p(np.maximum(y_tr.astype(np.float64), 0.0)) if log_target else y_tr.astype(np.float64)
        y_df = pd.DataFrame({target_col: y_fit.astype(np.float32)})
        tt_y = sdm.TableTensor.from_pandas(y_df, stypes={target_col: "numerical"}, device=device)[target_col]

    model = sdm.models.KumoTabular(task=sdm_task, size=size, device=device).eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    with torch.no_grad():
        model.fit(tt_x_tr, tt_y, num_estimators=num_estimators, generator=gen)
        out = model.predict(tt_x_te)
    pdf = out.to_pandas()
    dt = time.perf_counter() - t0

    if task_type == "binary":
        pos_col = "1" if "1" in pdf.columns else str(sorted(pdf.columns)[-1])
        preds = np.clip(pdf[pos_col].to_numpy(dtype=np.float64), 1e-15, 1.0 - 1e-15)
        score = evaluate_metric(metric, y_te, preds)
    elif task_type == "multiclass":
        assert num_classes is not None
        probs = np.zeros((len(pdf), num_classes), dtype=np.float64)
        for cls_idx in range(num_classes):
            key = str(cls_idx)
            if key in pdf.columns:
                probs[:, cls_idx] = pdf[key].to_numpy(dtype=np.float64)
        score = evaluate_metric(metric, y_te, np.argmax(probs, axis=1), task_type="multiclass", class_labels=list(range(num_classes)))
    else:
        # KumoTabular returns 999 uniform quantiles (q001..q999); their mean is the Bayes-optimal L2 expectation.
        mean_pred = pdf.to_numpy(dtype=np.float64).mean(axis=1)
        preds = np.expm1(np.maximum(mean_pred, 0.0)) if log_target else mean_pred
        score = evaluate_metric(metric, y_te, preds)

    del model, tt_x_tr, tt_x_te, tt_y, out
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return float(score), float(dt), {"kept_features": len(stypes), "total_features": len(feature_cols)}


def _eval_tabpfn_model(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    y_te: np.ndarray,
    entry: dict[str, Any],
    *,
    device: str,
    seed: int,
) -> tuple[float, float, dict[str, Any]]:
    """Evaluate Prior Labs TabPFN-3.5 (requires TABPFN_TOKEN license acceptance)."""
    import torch  # noqa: PLC0415
    from tabpfn import TabPFNClassifier, TabPFNRegressor  # noqa: PLC0415

    target_col = entry["target_col"]
    task_type = entry["task_type"]
    metric = entry.get("metric_name") or entry["metric"]
    num_classes = entry["num_classes"]
    id_col = entry.get("id_col")
    feature_cols = [c for c in train_df.columns if c != target_col and c != id_col]
    x_tr = train_df[feature_cols].copy()
    x_te = test_df[feature_cols].copy()
    y_tr = train_df[target_col].to_numpy()
    log_target = task_type == "regression" and metric == "rmsle"

    t0 = time.perf_counter()
    if task_type in ("binary", "multiclass"):
        clf = TabPFNClassifier(device=device, random_state=seed, ignore_pretraining_limits=True, inference_precision=torch.float32)
        clf.fit(x_tr, y_tr.astype(int))
        probs = clf.predict_proba(x_te)
        dt = time.perf_counter() - t0
        if task_type == "binary":
            pos_idx = int(np.where(clf.classes_ == 1)[0][0]) if 1 in clf.classes_ else -1
            score = evaluate_metric(metric, y_te, np.clip(probs[:, pos_idx], 1e-15, 1.0 - 1e-15))
        else:
            assert num_classes is not None
            full_probs = np.zeros((len(x_te), num_classes), dtype=np.float64)
            for j, cls in enumerate(clf.classes_):
                if 0 <= int(cls) < num_classes:
                    full_probs[:, int(cls)] = probs[:, j]
            score = evaluate_metric(metric, y_te, np.argmax(full_probs, axis=1), task_type="multiclass", class_labels=list(range(num_classes)))
    else:
        y_fit = np.log1p(np.maximum(y_tr.astype(np.float64), 0.0)) if log_target else y_tr.astype(np.float64)
        reg = TabPFNRegressor(device=device, random_state=seed, ignore_pretraining_limits=True, inference_precision=torch.float32)
        reg.fit(x_tr, y_fit)
        raw = reg.predict(x_te)
        dt = time.perf_counter() - t0
        preds = np.expm1(np.maximum(raw, 0.0)) if log_target else raw
        score = evaluate_metric(metric, y_te, preds)

    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return float(score), float(dt), {"features": len(feature_cols)}


def _aggregate_model(
    model_name: str,
    task_records: list[dict[str, Any]],
    tasks_by_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compute exact scoreboard metrics aligned with scripts/eval_ml_scientist.py."""
    by_bucket: dict[str, list[dict[str, Any]]] = {"overall": []}
    metric_deltas: dict[str, list[float]] = {}
    for rec in task_records:
        t = tasks_by_id[rec["task_id"]]
        metric = t.get("metric_name") or t["metric"]
        higher = bool(t["higher_is_better"])
        score = float(rec["test_score"])
        rew = compute_skill_reward(score, float(t["s_dummy"]), float(t["s_base"]), float(t["s_ceiling"]), higher)
        won_base = bool(beat_baseline(score, float(t["measured_base"]), higher))
        won_ens = bool(beat_baseline(score, float(t["measured_ceiling"]), higher))
        span = abs(float(t["s_ceiling"]) - float(t["s_base"]))
        signed_gain_raw = (score - float(t["measured_base"])) if higher else (float(t["measured_base"]) - score)
        norm_gain = signed_gain_raw / max(span, 1e-12)
        enriched = {
            **rec,
            "suite_split": t["suite_split"],
            "metric": metric,
            "skill_reward": float(rew),
            "beat_lgbm_default": won_base,
            "beat_tuned_ensemble": won_ens,
            "normalized_skill_gain": float(norm_gain),
            "signed_delta_vs_lgbm": float(signed_gain_raw),
        }
        by_bucket["overall"].append(enriched)
        by_bucket.setdefault(f"real_{t['suite_split']}", []).append(enriched)
        metric_deltas.setdefault(metric, []).append(float(signed_gain_raw))

    def _summ(rows: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "num_tasks": len(rows),
            "win_rate_vs_lgbm": float(np.mean([r["beat_lgbm_default"] for r in rows])),
            "win_rate_vs_tuned_ensemble": float(np.mean([r["beat_tuned_ensemble"] for r in rows])),
            "mean_skill_reward": float(np.mean([r["skill_reward"] for r in rows])),
            "mean_normalized_skill_gain": float(np.mean([r["normalized_skill_gain"] for r in rows])),
            "mean_seconds": float(np.mean([r["seconds"] for r in rows])),
        }

    return {
        "model": model_name,
        "overall": _summ(by_bucket["overall"]),
        "by_bucket": {k: _summ(v) for k, v in by_bucket.items() if k != "overall"},
        "signed_delta_vs_lgbm_by_metric": {m: float(np.mean(vs)) for m, vs in sorted(metric_deltas.items())},
        "tasks": by_bucket["overall"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark 2026 tabular models on the 20 held-out real TabArena tasks.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--kumo-estimators", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-kumo", action="store_true")
    parser.add_argument("--include-tabpfn", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_dir = args.manifest.parent
    tasks: list[dict[str, Any]] = manifest["tasks"]
    tasks_by_id = {t["task_id"]: t for t in tasks}

    per_model_records: dict[str, list[dict[str, Any]]] = {
        "lgbm_default_5fold": [],
        "lgbm_tuned_5fold": [],
        "xgb_tuned_5fold": [],
        "catboost_tuned_5fold": [],
        "tuned_3family_ensemble": [],
    }
    if not args.skip_kumo:
        for _sz, label in (("small", "kumo_tabular_small_28m"), ("medium", "kumo_tabular_medium_62m"), ("large", "kumo_tabular_large_215m")):
            per_model_records[label] = []
    if args.include_tabpfn:
        if not os.environ.get("TABPFN_TOKEN"):
            raise SystemExit("TABPFN_TOKEN must be set when using --include-tabpfn.")
        per_model_records["tabpfn_3_5"] = []

    print(f"Benchmarking {len(per_model_records)} models across {len(tasks)} real-world TabArena/BeyondArena tasks...")
    for idx, entry in enumerate(tasks):
        tid = entry["task_id"]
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

        # 1. Default 5-fold LightGBM (exact baseline anchor verification)
        t0 = time.perf_counter()
        x_tr_base, x_te_base = _encode_features(train_df, test_df, feature_cols, rich_features=False)
        _, base_folds = _make_split_honest_folds(
            train_df, y_tr, task_type, entry.get("time_col"), entry.get("group_col"), honest=False, n_splits=5
        )
        base_res = _fit_cv_family(
            "lgbm", x_tr_base, y_tr, x_te_base, base_folds, task_type, metric, num_classes, tuned=False
        )
        assert base_res is not None
        dt_base = time.perf_counter() - t0
        sc_base = _score_predictions(base_res[2], y_te, task_type, metric)
        per_model_records["lgbm_default_5fold"].append({"task_id": tid, "test_score": float(sc_base), "seconds": dt_base})

        # 2. Shift-honest tuned GBDTs (LightGBM, XGBoost, CatBoost) + leak-free OOF 3-family ensemble
        x_tr_rich, x_te_rich = _encode_features(train_df, test_df, feature_cols, rich_features=True)
        _, rich_folds = _make_split_honest_folds(
            train_df, y_tr, task_type, entry.get("time_col"), entry.get("group_col"), honest=True, n_splits=5
        )
        fam_names: list[str] = []
        fam_oofs: list[np.ndarray] = []
        fam_tests: list[np.ndarray] = []
        shared_mask: np.ndarray | None = None
        ens_sec = 0.0
        for fam, model_key in (
            ("lgbm", "lgbm_tuned_5fold"),
            ("xgb", "xgb_tuned_5fold"),
            ("catboost", "catboost_tuned_5fold"),
        ):
            tf = time.perf_counter()
            res = _fit_cv_family(fam, x_tr_rich, y_tr, x_te_rich, rich_folds, task_type, metric, num_classes, tuned=True)
            assert res is not None
            dt_f = time.perf_counter() - tf
            ens_sec += dt_f
            oof_p, mask_p, te_p = res
            sc_f = _score_predictions(te_p, y_te, task_type, metric)
            per_model_records[model_key].append({"task_id": tid, "test_score": float(sc_f), "seconds": dt_f})
            fam_names.append(fam)
            fam_oofs.append(oof_p)
            fam_tests.append(te_p)
            shared_mask = mask_p if shared_mask is None else (shared_mask & mask_p)

        assert shared_mask is not None
        blend_w, _ = _select_oof_blend(fam_names, fam_oofs, shared_mask, y_tr, task_type, metric, higher_is_better)
        ens_pred = sum(blend_w[n] * tp for n, tp in zip(fam_names, fam_tests, strict=True) if blend_w[n] > 0.0)
        sc_ens = _score_predictions(ens_pred, y_te, task_type, metric)
        per_model_records["tuned_3family_ensemble"].append(
            {"task_id": tid, "test_score": float(sc_ens), "seconds": ens_sec, "blend_weights": blend_w}
        )

        # 3. NVIDIA Kumo Tabular (Small 28M, Medium 62M, Large 215M)
        kumo_str = ""
        if not args.skip_kumo:
            k_parts = []
            for sz, label in (
                ("small", "kumo_tabular_small_28m"),
                ("medium", "kumo_tabular_medium_62m"),
                ("large", "kumo_tabular_large_215m"),
            ):
                sc_k, dt_k, meta_k = _eval_kumo_model(
                    sz, train_df, test_df, y_te, entry, num_estimators=args.kumo_estimators, device=args.device, seed=args.seed
                )
                per_model_records[label].append({"task_id": tid, "test_score": sc_k, "seconds": dt_k, **meta_k})
                k_parts.append(f"{sz[0].upper()}={sc_k:.4f}({dt_k:.1f}s)")
            kumo_str = " | Kumo[" + " ".join(k_parts) + "]"

        # 4. Prior Labs TabPFN-3.5 (optional)
        tp_str = ""
        if args.include_tabpfn:
            sc_tp, dt_tp, meta_tp = _eval_tabpfn_model(train_df, test_df, y_te, entry, device=args.device, seed=args.seed)
            per_model_records["tabpfn_3_5"].append({"task_id": tid, "test_score": sc_tp, "seconds": dt_tp, **meta_tp})
            tp_str = f" | TabPFN3.5={sc_tp:.4f}({dt_tp:.1f}s)"

        print(
            f"[{idx+1:2d}/{len(tasks)}] {tid:28s} ({metric:8s}) | "
            f"LGB={sc_base:.4f} XGB={per_model_records['xgb_tuned_5fold'][-1]['test_score']:.4f} "
            f"CB={per_model_records['catboost_tuned_5fold'][-1]['test_score']:.4f} "
            f"ENS={sc_ens:.4f}{kumo_str}{tp_str}",
            flush=True,
        )

    # Compute per-task mean ranks across all benchmarked models (1 = best)
    model_names = list(per_model_records.keys())
    ranks_by_model: dict[str, list[float]] = {m: [] for m in model_names}
    for entry in tasks:
        tid = entry["task_id"]
        higher = bool(entry["higher_is_better"])
        vals = []
        for m in model_names:
            rec = next(r for r in per_model_records[m] if r["task_id"] == tid)
            vals.append(-rec["test_score"] if higher else rec["test_score"])
        order = np.argsort(vals)
        # Average rank for exact ties
        sorted_vals = np.asarray(vals)[order]
        raw_ranks = np.zeros(len(vals), dtype=np.float64)
        i = 0
        while i < len(vals):
            j = i
            while j + 1 < len(vals) and math.isclose(sorted_vals[j + 1], sorted_vals[i], rel_tol=1e-9, abs_tol=1e-12):
                j += 1
            avg_r = 0.5 * (i + j) + 1.0
            for k in range(i, j + 1):
                raw_ranks[order[k]] = avg_r
            i = j + 1
        for m, rk in zip(model_names, raw_ranks, strict=True):
            ranks_by_model[m].append(float(rk))

    models_summary: dict[str, Any] = {}
    for m in model_names:
        agg = _aggregate_model(m, per_model_records[m], tasks_by_id)
        agg["overall"]["mean_rank"] = float(np.mean(ranks_by_model[m]))
        models_summary[m] = agg

    report = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "manifest_path": str(args.manifest),
        "source_revision": manifest.get("source_revision"),
        "num_tasks": len(tasks),
        "kumo_estimators": args.kumo_estimators,
        "seed": args.seed,
        "models": models_summary,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== 2026 REAL-WORLD TABARENA/BEYONDARENA LEADERBOARD (20 HELD-OUT TASKS) ===")
    header = f"{'Model':26s} | {'Win vs LGB':>10s} | {'Win vs Ens':>10s} | {'Skill Rew':>9s} | {'Norm Gain':>9s} | {'Mean Rank':>9s} | {'Avg Sec':>7s}"
    print(header)
    print("-" * len(header))
    for m, d in sorted(models_summary.items(), key=lambda kv: kv[1]["overall"]["mean_rank"]):
        ov = d["overall"]
        print(
            f"{m:26s} | {ov['win_rate_vs_lgbm']:9.1%} | {ov['win_rate_vs_tuned_ensemble']:9.1%} | "
            f"{ov['mean_skill_reward']:9.4f} | {ov['mean_normalized_skill_gain']:+9.4f} | "
            f"{ov['mean_rank']:9.2f} | {ov['mean_seconds']:6.2f}s"
        )
    print(f"\nSaved full leaderboard report to {args.output}")


if __name__ == "__main__":
    main()
