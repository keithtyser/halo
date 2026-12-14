#!/usr/bin/env python3
"""Compile complete official TabArena-Lite (51 full-size datasets) report JSON for charts, HF Space, and submission."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import rankdata
from sklearn.metrics import log_loss as sk_log_loss
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from tabarena.contexts import TabArenaContext


def eval_err(pt: str, metric: str, y_true: np.ndarray, preds: np.ndarray) -> float:
    if metric == "roc_auc":
        return float(1.0 - roc_auc_score(y_true, preds))
    if metric == "rmse":
        return float(np.sqrt(np.mean((y_true - preds) ** 2)))
    p = np.clip(preds, 1e-15, 1.0 - 1e-15)
    p = p / p.sum(axis=1, keepdims=True)
    return float(sk_log_loss(y_true.astype(int), p, labels=list(range(p.shape[1]))))


def build_folds(y_tr: np.ndarray, pt: str) -> np.ndarray:
    n = len(y_tr)
    folds = np.full(n, -1, dtype=int)
    if pt in ("binary", "multiclass"):
        _, counts = np.unique(y_tr, return_counts=True)
        ns = min(5, max(2, int(counts.min())))
        for k, (_, va) in enumerate(StratifiedKFold(n_splits=ns, shuffle=True, random_state=42).split(np.zeros((n, 1)), y_tr)):
            folds[va] = k
    else:
        for k, (_, va) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(np.zeros((n, 1)))):
            folds[va] = k
    return folds


def _blend_mc(mats: list[np.ndarray], w: np.ndarray, log_space: bool) -> np.ndarray:
    if log_space:
        acc = sum(float(wi) * np.log(np.clip(mi, 1e-6, 1.0)) for wi, mi in zip(w, mats))
        acc -= np.max(acc, axis=1, keepdims=True)
        e = np.exp(acc)
        return e / e.sum(axis=1, keepdims=True)
    p = sum(float(wi) * np.clip(mi, 0.0, 1.0) for wi, mi in zip(w, mats))
    return p / np.clip(p.sum(axis=1, keepdims=True), 1e-12, None)


def _fit_w_1d(X: np.ndarray, y: np.ndarray, pt: str, metric: str, mode: str) -> np.ndarray:
    m = X.shape[1]
    w0 = np.full(m, 1.0 / m)
    if m == 1:
        return np.array([1.0])
    def obj(w: np.ndarray) -> float:
        p = expit(X @ w) if mode == "logit" else (X @ w)
        return eval_err(pt, metric, y, p) + 1e-4 * float(np.sum((w - w0) ** 2))
    res = minimize(obj, w0, method="SLSQP", bounds=[(0.0, 1.0)] * m, constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}], options={"maxiter": 60})
    w = np.clip(res.x, 0.0, 1.0) if res.success and np.all(np.isfinite(res.x)) else w0
    return w / w.sum() if w.sum() > 0 else w0


def _fit_w_mc(mats: list[np.ndarray], y: np.ndarray, log_space: bool) -> np.ndarray:
    m = len(mats)
    w0 = np.full(m, 1.0 / m)
    if m == 1:
        return np.array([1.0])
    def obj(w: np.ndarray) -> float:
        return eval_err("multiclass", "log_loss", y, _blend_mc(mats, w, log_space)) + 1e-4 * float(np.sum((w - w0) ** 2))
    res = minimize(obj, w0, method="SLSQP", bounds=[(0.0, 1.0)] * m, constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}], options={"maxiter": 50})
    w = np.clip(res.x, 0.0, 1.0) if res.success and np.all(np.isfinite(res.x)) else w0
    return w / w.sum() if w.sum() > 0 else w0


def lofo_blend(pool: list[dict[str, Any]], pt: str, metric: str, y_tr: np.ndarray, folds: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (blend_preds, best_oof_preds) strictly using y_tr only (zero y_test)."""
    valid = [b for b in pool if b["valid"] and b["sub"] is not None]
    if not valid:
        return None, None
    oof_pool = [b for b in valid if b["oof"] is not None and b["oof_err"] is not None]
    if not oof_pool:
        return valid[0]["sub"], valid[0]["sub"]
    oof_pool = sorted(oof_pool, key=lambda b: b["oof_err"])

    # Zero-y_test regression OOD explosion guard
    if pt == "regression":
        y_std = float(np.std(y_tr)) + 1e-9
        y_min, y_max = float(np.min(y_tr)), float(np.max(y_tr))
        y_span = (y_max - y_min) + 1e-9
        sane = [b for b in oof_pool if not (
            float(np.std(b["sub"])) > 3.0 * max(y_std, float(np.std(b["oof"])) + 1e-9)
            or float(np.max(b["sub"])) > y_max + 2.0 * y_span
            or float(np.min(b["sub"])) < y_min - 2.0 * y_span
        )]
        if sane:
            oof_pool = sane

    best_single = oof_pool[0]
    best_err = best_single["oof_err"]
    tol = 0.015 if metric == "roc_auc" else max(1e-6, 0.03 * abs(best_err))
    tb = [b for b in oof_pool if b["oof_err"] - best_err <= tol]
    if tb:
        oof_pool = tb

    m = len(oof_pool)
    if m == 1:
        return best_single["sub"], best_single["sub"]

    ufolds = sorted(int(f) for f in np.unique(folds))
    if pt == "multiclass":
        o_mats = [b["oof"].astype(np.float64) for b in oof_pool]
        t_mats = [b["sub"].astype(np.float64) for b in oof_pool]
        cands = [(best_err, t_mats[0])]
        for ls in (False, True):
            w_eq = np.full(m, 1.0 / m)
            cands.append((eval_err(pt, metric, y_tr, _blend_mc(o_mats, w_eq, ls)), _blend_mc(t_mats, w_eq, ls)))
            if m >= 3:
                w2 = np.zeros(m); w2[:2] = 0.5
                cands.append((eval_err(pt, metric, y_tr, _blend_mc(o_mats, w2, ls)), _blend_mc(t_mats, w2, ls)))
            lp = np.zeros_like(o_mats[0])
            for f in ufolds:
                tr, va = folds != f, folds == f
                wf = _fit_w_mc([x[tr] for x in o_mats], y_tr[tr], ls)
                lp[va] = _blend_mc([x[va] for x in o_mats], wf, ls)
            w_full = _fit_w_mc(o_mats, y_tr, ls)
            cands.append((eval_err(pt, metric, y_tr, lp), _blend_mc(t_mats, w_full, ls)))
        return min(cands, key=lambda x: x[0])[1], t_mats[0]

    o_vecs = [b["oof"].astype(np.float64) for b in oof_pool]
    t_vecs = [b["sub"].astype(np.float64) for b in oof_pool]
    cands1 = [(best_err, t_vecs[0])]
    modes = ("raw", "rank", "logit") if metric == "roc_auc" else ("raw",)
    for mode in modes:
        def tf(vs: list[np.ndarray]) -> list[np.ndarray]:
            if mode == "rank":
                return [rankdata(v) / max(len(v), 1) for v in vs]
            if mode == "logit":
                return [logit(np.clip(v, 1e-6, 1.0 - 1e-6)) for v in vs]
            return vs
        Xo = np.column_stack(tf(o_vecs))
        Xt = np.column_stack(tf(t_vecs))
        def inv(a: np.ndarray) -> np.ndarray:
            return expit(a) if mode == "logit" else a
        w_eq = np.full(m, 1.0 / m)
        cands1.append((eval_err(pt, metric, y_tr, inv(Xo @ w_eq)), inv(Xt @ w_eq)))
        if m >= 3:
            w2 = np.zeros(m); w2[:2] = 0.5
            cands1.append((eval_err(pt, metric, y_tr, inv(Xo @ w2)), inv(Xt @ w2)))
        lp = np.zeros(len(y_tr))
        for f in ufolds:
            tr, va = folds != f, folds == f
            wf = _fit_w_1d(Xo[tr], y_tr[tr], pt, metric, mode)
            lp[va] = inv(Xo[va] @ wf)
        w_full = _fit_w_1d(Xo, y_tr, pt, metric, mode)
        cands1.append((eval_err(pt, metric, y_tr, lp), inv(Xt @ w_full)))
    return min(cands1, key=lambda x: x[0])[1], t_vecs[0]


def load_run_branches(run_dir: Path) -> dict[tuple[str, int], dict[str, Any]]:
    recs: dict[tuple[str, int], dict[str, Any]] = {}
    p = run_dir / "branches.jsonl"
    if not p.exists():
        return recs
    for l in p.read_text(encoding="utf-8").splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        recs[(str(r["task_id"]), int(r["branch_idx"]))] = r
    return recs


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/evals/tabarena_final_report.json")
    manifest = json.loads(Path("/workspace/tabarena_lite_51/manifest.json").read_text(encoding="utf-8"))
    tasks = manifest["tasks"]

    k4_runs = {
        "Base": Path("/workspace/evals/tabarena_lite_base_k4_t24"),
        "MLR-Elite": Path("/workspace/evals/tabarena_lite_mlrelite_k4_t24"),
        "GPT-6.2 Sol": Path("/workspace/evals/tabarena_lite_gpt62sol_k4_t24"),
    }
    b0_extra_runs = {
        "Phase-2 SFT": Path("/workspace/evals/tabarena_lite_phase2_b0_t24"),
        "R2-128 RL": Path("/workspace/evals/tabarena_lite_r2_128_b0_t24"),
    }

    # Preload y_tr, folds, y_test for all 51 tasks
    task_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, float]] = {}
    for t in tasks:
        tid = t["task_id"]
        y_te = np.load(t["y_test_path"])
        y_tr = pd.read_csv(t["file_paths"]["data/train.csv"])[t["target_col"]].to_numpy()
        folds = build_folds(y_tr, t["task_type"])
        dummy_err = float(1.0 - t["s_dummy"]) if t["metric_name"] == "roc_auc" else float(t["s_dummy"])
        task_cache[tid] = (y_tr, folds, y_te, dummy_err)

    # Evaluate K=1,2,3,4 for each flagship model + optional b0 for Phase-2 / R2-128
    eval_rows: list[dict[str, Any]] = []
    stats: dict[str, dict[str, Any]] = {}
    per_ds_ours: dict[str, dict[str, float]] = {t["task_id"]: {} for t in tasks}

    for name, rdir in k4_runs.items():
        recs = load_run_branches(rdir)
        branch_valid_tot = sum(1 for r in recs.values() if r["valid_submission"])
        branch_n_tot = len(recs)
        total_cost = sum(float(r.get("cost_usd", 0.0)) for r in recs.values())
        stats[name] = {
            "branch_valid": branch_valid_tot,
            "branch_total": branch_n_tot,
            "branch_valid_pct": round(100.0 * branch_valid_tot / max(branch_n_tot, 1), 1),
            "cost_usd": round(total_cost, 2),
        }
        for k in (1, 2, 3, 4):
            valid_tasks = 0
            m_label = f"{name} (1x24t b0)" if k == 1 else f"{name} (K={k}x24t Blend)"
            for t in tasks:
                tid = t["task_id"]
                pt, metric = t["task_type"], t["metric_name"]
                y_tr, folds, y_te, dummy_err = task_cache[tid]
                pool = []
                elapsed = 0.0
                for bi in range(k):
                    rb = recs.get((tid, bi))
                    if not rb:
                        continue
                    elapsed += float(rb.get("elapsed_s", 0.0))
                    sub = oof = None
                    npzp = rb.get("npz_path")
                    if npzp and Path(npzp).exists():
                        arrs = np.load(npzp)
                        sub = arrs["submission_preds"] if "submission_preds" in arrs else None
                        oof = arrs["oof_preds"] if "oof_preds" in arrs else None
                    oof_err = None
                    if rb.get("oof_score") is not None:
                        oof_err = float(1.0 - rb["oof_score"]) if metric == "roc_auc" else float(rb["oof_score"])
                    pool.append({"valid": bool(rb["valid_submission"]), "sub": sub, "oof": oof, "oof_err": oof_err, "err": rb.get("metric_error")})
                if k == 1:
                    b0 = pool[0] if pool else None
                    if b0 and b0["valid"] and b0["err"] is not None:
                        e = float(b0["err"]); valid_tasks += 1
                    else:
                        e = dummy_err
                else:
                    pred_b, _ = lofo_blend(pool, pt, metric, y_tr, folds)
                    if pred_b is not None:
                        e = eval_err(pt, metric, y_te, pred_b); valid_tasks += 1
                    else:
                        e = dummy_err
                eval_rows.append({
                    "dataset": tid, "fold": 0, "method": m_label, "metric_error": e,
                    "time_train_s": max(1.0, elapsed), "time_infer_s": 0.1 * k,
                    "metric": metric, "problem_type": pt, "method_type": "baseline",
                })
                if k == 4:
                    per_ds_ours[tid][f"{name}_k4"] = e
            stats[name][f"K={k}_valid_tasks"] = valid_tasks
            stats[name][f"K={k}_valid_pct"] = round(100.0 * valid_tasks / 51.0, 1)

    included_extra: list[str] = []
    for name, rdir in b0_extra_runs.items():
        recs = load_run_branches(rdir)
        b0_recs = {tid: r for (tid, bi), r in recs.items() if bi == 0}
        if len(b0_recs) == 51:
            included_extra.append(name)
            vt = 0
            m_label = f"{name} (1x24t b0)"
            for t in tasks:
                tid = t["task_id"]
                pt, metric = t["task_type"], t["metric_name"]
                _, _, _, dummy_err = task_cache[tid]
                rb = b0_recs[tid]
                if rb["valid_submission"] and rb["metric_error"] is not None:
                    e = float(rb["metric_error"]); vt += 1
                else:
                    e = dummy_err
                eval_rows.append({
                    "dataset": tid, "fold": 0, "method": m_label, "metric_error": e,
                    "time_train_s": max(1.0, float(rb.get("elapsed_s", 500.0))), "time_infer_s": 0.1,
                    "metric": metric, "problem_type": pt, "method_type": "baseline",
                })
            stats[name] = {"K=1_valid_tasks": vt, "K=1_valid_pct": round(100.0 * vt / 51.0, 1)}

    df_off = pd.read_pickle("/workspace/tabarena_lite_51/tabarena_official_lite_results.pkl")
    df_new = pd.DataFrame(eval_rows)

    # Primary official leaderboard: include K=1 and K=4 of our flagship runs (+ extra b0 if complete) against all 129 official models
    primary_methods = [
        "Base (1x24t b0)", "MLR-Elite (1x24t b0)", "GPT-6.2 Sol (1x24t b0)",
        "Base (K=4x24t Blend)", "MLR-Elite (K=4x24t Blend)", "GPT-6.2 Sol (K=4x24t Blend)",
    ] + [f"{n} (1x24t b0)" for n in included_extra]

    ctx = TabArenaContext()
    df_primary = pd.concat([df_off, df_new[df_new["method"].isin(primary_methods)]], ignore_index=True)
    lb_primary = ctx.compare(output_dir=None, ta_results=df_primary, subset=["lite"], plot=False).reset_index()
    lb_primary["pos"] = np.arange(1, len(lb_primary) + 1)

    # Also compute K-scaling table with ALL K=1..4 included so scaling curve is on one common Elo scale
    df_all_k = pd.concat([df_off, df_new], ignore_index=True)
    lb_all_k = ctx.compare(output_dir=None, ta_results=df_all_k, subset=["lite"], plot=False).reset_index()
    lb_all_k["pos"] = np.arange(1, len(lb_all_k) + 1)

    def get_row(df: pd.DataFrame, m: str) -> dict[str, Any]:
        sub = df[df["method"] == m]
        if sub.empty:
            return {}
        r = sub.iloc[0]
        return {
            "pos": int(r["pos"]),
            "method": str(r["method"]),
            "elo": round(float(r["elo"]), 1),
            "elo+": round(float(r["elo+"]), 1),
            "elo-": round(float(r["elo-"]), 1),
            "rank": round(float(r["rank"]), 2),
            "winrate": round(float(r["winrate"]), 4),
            "improvability": round(float(r["improvability"]), 4),
        }

    k_scaling: dict[str, dict[str, Any]] = {}
    for name in ("Base", "MLR-Elite", "GPT-6.2 Sol"):
        k_scaling[name] = {}
        for k in (1, 2, 3, 4):
            lbl = f"{name} (1x24t b0)" if k == 1 else f"{name} (K={k}x24t Blend)"
            k_scaling[name][f"K={k}"] = get_row(lb_all_k, lbl)

    landmarks_set = set(primary_methods) | {
        "CAUSILO-1.5 (default)", "TabPFN-4-Thinking (xhigh)", "TA-KUMO-TABULAR (default)",
        "TA-LIMIX-2 (default)", "TabPFN-3.5 (default)", "AutoGluon 1.6 (extreme, 4h)",
        "AutoGluon 1.5 (extreme, 4h)", "AutoGluon 1.4 (best, 4h)",
        "REALMLP_GPU (tuned + ensemble)", "TABM_GPU (tuned + ensemble)",
        "GBM (tuned + ensemble)", "CAT (tuned + ensemble)", "XGB (tuned + ensemble)",
        "GBM (default)", "CAT (default)", "XGB (default)", "RF (default)", "LR (default)",
    }

    lb_all_export = []
    for _, r in lb_primary.iterrows():
        m = str(r["method"])
        lb_all_export.append({
            "pos": int(r["pos"]),
            "method": m,
            "elo": round(float(r["elo"]), 1),
            "elo_plus": round(float(r["elo+"]), 1),
            "elo_minus": round(float(r["elo-"]), 1),
            "rank": round(float(r["rank"]), 2),
            "winrate": round(float(r["winrate"]), 4),
            "improvability": round(float(r["improvability"]), 4),
            "is_landmark": m in landmarks_set,
        })

    # Per-dataset table across all 51 datasets
    piv_off = df_off.pivot_table(index="dataset", columns="method", values="metric_error", aggfunc="mean")
    per_ds_51 = []
    for t in tasks:
        tid = t["task_id"]
        def _ov(col: str) -> float | None:
            if tid in piv_off.index and col in piv_off.columns:
                v = piv_off.loc[tid, col]
                return None if pd.isna(v) else float(v)
            return None
        per_ds_51.append({
            "dataset": tid,
            "problem_type": t["task_type"],
            "metric": t["metric_name"],
            "n_train": int(t["n_train"]),
            "n_test": int(t["n_test"]),
            "n_features": int(t["n_features"]),
            "base_k4": per_ds_ours[tid].get("Base_k4"),
            "mlr_k4": per_ds_ours[tid].get("MLR-Elite_k4"),
            "gpt_k4": per_ds_ours[tid].get("GPT-6.2 Sol_k4"),
            "gbm_def": _ov("GBM (default)"),
            "cat_te": _ov("CAT (tuned + ensemble)"),
            "ag16_4h": _ov("AutoGluon 1.6 (extreme, 4h)"),
            "causilo": _ov("CAUSILO-1.5 (default)"),
        })

    # Build chart_elo_rows
    chart_spec = [
        ("CAUSILO-1.5 (default)", "CAUSILO-1.5 (default, GPU TFM)", "tfm", None),
        ("TabPFN-4-Thinking (xhigh)", "TabPFN-4-Thinking (xhigh, API)", "tfm", None),
        ("TA-KUMO-TABULAR (default)", "Kumo-Tabular (default, GPU TFM)", "tfm", None),
        ("GPT-6.2 Sol (K=4x24t Blend)", "GPT-6.2 Sol (K=4x24t Pure-Python TTS)", "gpt62", f"{stats['GPT-6.2 Sol']['K=4_valid_tasks']}/51"),
        ("AutoGluon 1.6 (extreme, 4h)", "AutoGluon 1.6 (extreme, 4h)", "automl", None),
        ("GPT-6.2 Sol (1x24t b0)", "GPT-6.2 Sol (1x24t single branch)", "gpt62", f"{stats['GPT-6.2 Sol']['K=1_valid_tasks']}/51"),
        ("AutoGluon 1.5 (extreme, 4h)", "AutoGluon 1.5 (extreme, 4h)", "automl", None),
        ("AutoGluon 1.4 (best, 4h)", "AutoGluon 1.4 (best, 4h)", "automl", None),
        ("REALMLP_GPU (tuned + ensemble)", "RealMLP (tuned + ensemble)", "tfm", None),
        ("GBM (tuned + ensemble)", "LightGBM (tuned + ensemble)", "gbdt", None),
        ("CAT (tuned + ensemble)", "CatBoost (tuned + ensemble)", "gbdt", None),
        ("MLR-Elite (K=4x24t Blend)", "Inkling-2-Mini MLR-Elite (K=4x24t TTS)", "mlr_elite", f"{stats['MLR-Elite']['K=4_valid_tasks']}/51"),
        ("XGB (tuned + ensemble)", "XGBoost (tuned + ensemble)", "gbdt", None),
        ("Base (K=4x24t Blend)", "Inkling-2-Mini Base (K=4x24t TTS)", "base", f"{stats['Base']['K=4_valid_tasks']}/51"),
        ("MLR-Elite (1x24t b0)", "Inkling-2-Mini MLR-Elite (1x24t)", "mlr_elite", f"{stats['MLR-Elite']['K=1_valid_tasks']}/51"),
        ("Base (1x24t b0)", "Inkling-2-Mini Base (1x24t)", "base", f"{stats['Base']['K=1_valid_tasks']}/51"),
        ("GBM (default)", "LightGBM (default)", "gbdt", None),
        ("RF (default)", "RandomForest (default)", "gbdt", None),
    ]
    for ex_name in included_extra:
        chart_spec.append((f"{ex_name} (1x24t b0)", f"Inkling-2-Mini {ex_name} (1x24t)", "inkling_mid", f"{stats[ex_name]['K=1_valid_tasks']}/51"))

    chart_elo_rows = []
    for key, disp, kind, vstr in chart_spec:
        r = get_row(lb_primary, key)
        if r:
            r["display"] = disp
            r["kind"] = kind
            r["valid_str"] = vstr
            chart_elo_rows.append(r)

    ag16 = get_row(lb_primary, "AutoGluon 1.6 (extreme, 4h)")
    ag14 = get_row(lb_primary, "AutoGluon 1.4 (best, 4h)")
    gbm_te = get_row(lb_primary, "GBM (tuned + ensemble)")
    cat_te = get_row(lb_primary, "CAT (tuned + ensemble)")
    xgb_te = get_row(lb_primary, "XGB (tuned + ensemble)")
    gbm_def = get_row(lb_primary, "GBM (default)")
    mlr_b0 = get_row(lb_primary, "MLR-Elite (1x24t b0)")
    base_b0 = get_row(lb_primary, "Base (1x24t b0)")
    mlr_k4 = get_row(lb_primary, "MLR-Elite (K=4x24t Blend)")
    base_k4 = get_row(lb_primary, "Base (K=4x24t Blend)")
    gpt_b0 = get_row(lb_primary, "GPT-6.2 Sol (1x24t b0)")
    gpt_k4 = get_row(lb_primary, "GPT-6.2 Sol (K=4x24t Blend)")

    report = {
        "n_tasks": 51,
        "included_extra_b0": included_extra,
        "headlines": {
            "n_total_models": int(len(lb_primary)),
            "base_b0_elo": base_b0["elo"], "base_b0_pos": base_b0["pos"], "base_b0_valid_pct": stats["Base"]["K=1_valid_pct"],
            "mlr_b0_elo": mlr_b0["elo"], "mlr_b0_pos": mlr_b0["pos"], "mlr_b0_valid_pct": stats["MLR-Elite"]["K=1_valid_pct"],
            "base_k4_elo": base_k4["elo"], "base_k4_pos": base_k4["pos"], "base_k4_valid_pct": stats["Base"]["K=4_valid_pct"],
            "mlr_k4_elo": mlr_k4["elo"], "mlr_k4_pos": mlr_k4["pos"], "mlr_k4_valid_pct": stats["MLR-Elite"]["K=4_valid_pct"],
            "gpt_b0_elo": gpt_b0["elo"], "gpt_b0_pos": gpt_b0["pos"], "gpt_b0_valid_pct": stats["GPT-6.2 Sol"]["K=1_valid_pct"],
            "gpt_k4_elo": gpt_k4["elo"], "gpt_k4_pos": gpt_k4["pos"], "gpt_k4_valid_pct": stats["GPT-6.2 Sol"]["K=4_valid_pct"],
            "gpt_total_cost_usd": stats["GPT-6.2 Sol"]["cost_usd"],
            "ag16_elo": ag16["elo"], "ag16_pos": ag16["pos"],
            "ag14_elo": ag14["elo"], "ag14_pos": ag14["pos"],
            "lgb_te_elo": gbm_te["elo"], "cat_te_elo": cat_te["elo"], "xgb_te_elo": xgb_te["elo"],
        },
        "stats": stats,
        "k_scaling": k_scaling,
        "scaling_refs": [
            ("AutoGluon 1.6 (4h)", ag16["elo"], "#818cf8"),
            ("AutoGluon 1.4 (4h)", ag14["elo"], "#6366f1"),
            ("LightGBM (tuned+ens)", gbm_te["elo"], "#94a3b8"),
            ("XGBoost (tuned+ens)", xgb_te["elo"], "#64748b"),
            ("LightGBM (default)", gbm_def["elo"], "#475569"),
        ],
        "reliability_bars": [
            {"label": "Base\n(Untrained)", "branch_valid_pct": stats["Base"]["branch_valid_pct"], "k4_valid_pct": stats["Base"]["K=4_valid_pct"]},
            {"label": "MLR-Elite\n(Ours, 3.4B)", "branch_valid_pct": stats["MLR-Elite"]["branch_valid_pct"], "k4_valid_pct": stats["MLR-Elite"]["K=4_valid_pct"]},
            {"label": "GPT-6.2 Sol\n(Frontier)", "branch_valid_pct": stats["GPT-6.2 Sol"]["branch_valid_pct"], "k4_valid_pct": stats["GPT-6.2 Sol"]["K=4_valid_pct"]},
        ],
        "chart_elo_rows": chart_elo_rows,
        "leaderboard_all": lb_all_export,
        "per_dataset_51": per_ds_51,
    }
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("\n=== FINAL OFFICIAL 51/51 TABARENA-LITE HEADLINES ===")
    for k, v in report["headlines"].items():
        print(f"  {k}: {v}")
    print("\n=== K=1..4 OFFICIAL ELO SCALING ===")
    for name, ks in k_scaling.items():
        line = "  ".join(f"{k}={v['elo']:.1f} (#{v['pos']})" for k, v in ks.items())
        print(f"  {name:<12s}: {line}")
    print(f"\nSaved complete report to {out_path}")


if __name__ == "__main__":
    main()
