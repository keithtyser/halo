#!/usr/bin/env python3
"""Official TabArena-Lite (51 datasets, fold=0) scorer against all 129 precomputed TabArena models."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from tabarena.contexts import TabArenaContext


def load_eval_jsonl(path: Path, method_override: str | None = None, dummy_fallback: bool = True) -> pd.DataFrame:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        err = r["metric_error_with_dummy_fallback"] if dummy_fallback else r["metric_error"]
        if err is None:
            continue
        rows.append({
            "dataset": str(r["dataset"]),
            "fold": int(r.get("fold", 0)),
            "method": method_override or str(r["method"]),
            "metric_error": float(err),
            "time_train_s": float(r.get("elapsed_s", 10.0)),
            "time_infer_s": 0.1,
            "metric": str(r["metric"]),
            "problem_type": str(r["problem_type"]),
            "valid_submission": bool(r.get("valid_submission", False)),
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.groupby(["dataset", "fold", "method", "metric", "problem_type"], as_index=False).agg(
            metric_error=("metric_error", "mean"),
            time_train_s=("time_train_s", "mean"),
            time_infer_s=("time_infer_s", "mean"),
            valid_rate=("valid_submission", "mean"),
        )
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", nargs="+", required=True, help="Paths to results.jsonl files (or label=path)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--official-pkl", default="/workspace/tabarena_lite_51/tabarena_official_lite_results.pkl")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dfs = []
    method_names = []
    valid_summary: dict[str, dict[str, Any]] = {}
    for item in args.inputs:
        if "=" in item:
            lbl, pstr = item.split("=", 1)
        else:
            lbl, pstr = None, item
        df_m = load_eval_jsonl(Path(pstr), method_override=lbl, dummy_fallback=True)
        if df_m.empty:
            continue
        mname = str(df_m["method"].iloc[0])
        method_names.append(mname)
        valid_summary[mname] = {
            "n_tasks": int(len(df_m)),
            "n_valid": int(round(df_m["valid_rate"].sum())),
            "valid_rate": round(float(df_m["valid_rate"].mean()), 4),
        }
        dfs.append(df_m.drop(columns=["valid_rate"]))

    df_new = pd.concat(dfs, ignore_index=True)
    ctx = TabArenaContext()
    df_official = pd.read_pickle(args.official_pkl)

    print(f"Scoring {len(method_names)} methods against {df_official['method'].nunique()} official TabArena-Lite models...", flush=True)
    lb = ctx.compare(
        output_dir=out_dir / "tabarena_official",
        new_results=df_new,
        ta_results=df_official,
        subset=["lite"],
        plot=False,
    )
    lb_df = lb.reset_index() if isinstance(lb, pd.DataFrame) else lb.to_frame().reset_index()
    lb_df.to_csv(out_dir / "leaderboard_full_all_models.csv", index=False)

    method_col = lb_df.columns[0]
    lb_df["rank_pos"] = np.arange(1, len(lb_df) + 1)
    keep_mask = lb_df[method_col].isin(method_names)
    for lm in [
        "Causilo",
        "TabPFN-4-Thinking",
        "Kumo-Tabular (default)",
        "LimiX-2",
        "TabPFN-3.5 (default)",
        "TabICL v2",
        "AutoGluon 1.6 (extreme",
        "AutoGluon 1.4 (best",
        "RealMLP (tuned",
        "TabM (tuned",
        "CatBoost (tuned + ensemble)",
        "LightGBM (tuned + ensemble)",
        "XGBoost (tuned + ensemble)",
        "CatBoost (default)",
        "LightGBM (default)",
        "XGBoost (default)",
        "RandomForest (default)",
        "LinearModel (default)",
    ]:
        keep_mask |= lb_df[method_col].astype(str).str.contains(lm, regex=False, na=False)

    sub_lb = lb_df[keep_mask].copy()
    print("\n=== TABARENA-LITE OFFICIAL LEADERBOARD (OURS + KEY LANDMARKS, STRICT ALL-51 DUMMY-FALLBACK) ===")
    show_cols = [c for c in ["rank_pos", method_col, "elo", "elo+", "elo-", "rank", "harmonic_rank", "improvability", "winrate", "imputed"] if c in sub_lb.columns]
    print(sub_lb[show_cols].to_string(index=False))

    df_comb = pd.concat(
        [
            df_official[["dataset", "fold", "method", "metric_error", "problem_type"]],
            df_new[["dataset", "fold", "method", "metric_error", "problem_type"]],
        ],
        ignore_index=True,
    )
    piv = df_comb.pivot_table(index="dataset", columns="method", values="metric_error", aggfunc="mean")
    h2h: dict[str, dict[str, Any]] = {}
    ref_cols = [
        c for c in piv.columns
        if c in method_names
        or any(
            k in str(c)
            for k in [
                "LightGBM (default)",
                "CatBoost (default)",
                "XGBoost (default)",
                "LightGBM (tuned + ensemble)",
                "CatBoost (tuned + ensemble)",
                "XGBoost (tuned + ensemble)",
                "RealMLP (tuned + ensemble)",
                "TabPFN-3.5 (default)",
                "Kumo-Tabular (default)",
                "Causilo 1.5",
                "AutoGluon 1.4 (best",
            ]
        )
    ]
    for m in method_names:
        if m not in piv.columns:
            continue
        h2h[m] = {}
        for r in ref_cols:
            if r == m or r not in piv.columns:
                continue
            both = piv[[m, r]].dropna()
            if len(both) == 0:
                continue
            wins = int((both[m] < both[r] - 1e-12).sum())
            ties = int((np.abs(both[m] - both[r]) <= 1e-12).sum())
            wr = (wins + 0.5 * ties) / len(both)
            h2h[m][r] = {"wins": wins, "ties": ties, "n": int(len(both)), "winrate": round(float(wr), 4)}

    report = {
        "n_total_models_on_board": int(len(lb_df)),
        "valid_summary": valid_summary,
        "our_methods_leaderboard": lb_df[lb_df[method_col].isin(method_names)].to_dict(orient="records"),
        "head_to_head": h2h,
    }
    (out_dir / "tabarena_score_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\n=== HEAD-TO-HEAD WIN RATES (lower metric_error wins) ===")
    for m, comps in h2h.items():
        print(f"\n  {m} (valid={valid_summary[m]['n_valid']}/{valid_summary[m]['n_tasks']}):")
        for r, st in sorted(comps.items(), key=lambda kv: kv[1]["winrate"], reverse=True):
            print(f"    vs {r:<38s}: {st['winrate']*100:5.1f}% ({st['wins']}W/{st['ties']}T/{st['n']-st['wins']-st['ties']}L)")
    print(f"\nSaved full report to {out_dir / 'tabarena_score_report.json'}")


if __name__ == "__main__":
    main()
