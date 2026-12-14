#!/usr/bin/env python3
"""Generate publication-grade CVD-safe TabArena-Lite visuals (integrating Fable 5.2 Max & Astra 6.3 xhigh audits)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from chart_patches import BG, C_BASE, C_GPT, C_OURS, C_PUB, GRID, INK, INK2, _style, chart06, chart07, chart08, r0, social_card


def make_chart05_dot_ci(rep: dict, out_path: Path) -> None:
    """Full landmark TabArena-Lite dot+CI chart (CVD-safe 4-hue palette, no bar-truncation distortion)."""
    lb = {r["method"]: r for r in rep["leaderboard_all"]}
    stats = rep["stats"]
    spec = [
        ("CAUSILO-1.5 (default)", "Causilo-1.5 (default, GPU TFM)", C_PUB, None),
        ("TabPFN-4-Thinking (xhigh)", "TabPFN-4-Thinking (xhigh, API)", C_PUB, None),
        ("TA-KUMO-TABULAR (default)", "Kumo-Tabular (default, GPU TFM)", C_PUB, None),
        ("AutoGluon 1.6 (noncommercial, 4h)", "AutoGluon 1.6 (noncommercial, 4h)", C_PUB, None),
        ("GPT-6.2 Sol (K=4x24t Blend)", "GPT-6.2 Sol (4 attempts, pure Python)", C_GPT, f"{stats['GPT-6.2 Sol']['K=4_valid_tasks']}/51"),
        ("AutoGluon 1.6 (extreme, 4h)", "AutoGluon 1.6 (extreme, 4h)", C_PUB, None),
        ("GPT-6.2 Sol (1x24t b0)", "GPT-6.2 Sol (1 attempt, pure Python)", C_GPT, f"{stats['GPT-6.2 Sol']['K=1_valid_tasks']}/51"),
        ("AutoGluon 1.5 (extreme, 4h)", "AutoGluon 1.5 (extreme, 4h)", C_PUB, None),
        ("AutoGluon 1.4 (best, 4h)", "AutoGluon 1.4 (best, 4h)", C_PUB, None),
        ("REALMLP_GPU (tuned + ensemble)", "RealMLP (tuned + ensemble)", C_PUB, None),
        ("MLR-Elite (K=4x24t Blend)", "Inkling-2-Mini MLR-Elite (4 attempts)", C_OURS, f"{stats['MLR-Elite']['K=4_valid_tasks']}/51"),
        ("GBM (tuned + ensemble)", "LightGBM (tuned + ensemble)", C_PUB, None),
        ("CAT (tuned + ensemble)", "CatBoost (tuned + ensemble)", C_PUB, None),
        ("Base (K=4x24t Blend)", "Inkling-2-Mini Base (4 attempts)", C_BASE, f"{stats['Base']['K=4_valid_tasks']}/51"),
        ("XGB (tuned + ensemble)", "XGBoost (tuned + ensemble)", C_PUB, None),
        ("MLR-Elite (1x24t b0)", "Inkling-2-Mini MLR-Elite (1 attempt)", C_OURS, f"{stats['MLR-Elite']['K=1_valid_tasks']}/51"),
        ("Base (1x24t b0)", "Inkling-2-Mini Base (1 attempt)", C_BASE, f"{stats['Base']['K=1_valid_tasks']}/51"),
        ("GBM (default)", "LightGBM (default)", C_PUB, None),
        ("RF (default)", "RandomForest (default, Elo anchor)", C_PUB, None),
    ]
    for ex_name in rep.get("included_extra_b0") or []:
        k = f"{ex_name} (1x24t b0)"
        if k in lb:
            spec.append((k, f"Inkling-2-Mini {ex_name} (1 attempt)", "#5eead4", f"{stats[ex_name]['K=1_valid_tasks']}/51"))

    rows = []
    for k, disp, col, vstr in spec:
        if k in lb:
            rows.append((lb[k], disp, col, vstr))
    rows.sort(key=lambda t: float(t[0]["elo"]))

    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(12.2, max(7.4, 0.43 * len(rows))), dpi=220)
    _style(fig, [ax])

    for yi, (r, disp, col, vstr) in zip(y, rows):
        elo = float(r["elo"])
        lo = float(r["elo_minus"])
        hi = float(r["elo_plus"])
        ax.plot([elo - lo, elo + hi], [yi, yi], color=col, lw=2.3, alpha=0.60, solid_capstyle="round", zorder=3)
        ax.scatter([elo], [yi], s=140, color=col, edgecolors=BG, linewidths=1.8, zorder=4)
        valid_note = f"  [{vstr}]" if vstr else ""
        txt = f"{r0(elo)}{valid_note}"
        fw = "bold" if col != C_PUB else "normal"
        tc = INK if fw == "bold" else INK2
        ax.text(elo + hi + 18, yi, txt, va="center", ha="left", fontsize=9.8, fontweight=fw, color=tc)

    ax.set_yticks(y)
    ax.set_yticklabels([d for _, d, _, _ in rows], fontsize=10.2, color=INK)
    for tick, (_, _, col, _) in zip(ax.get_yticklabels(), rows):
        if col == C_PUB:
            tick.set_color(INK2)
        else:
            tick.set_fontweight("bold")
            tick.set_color("#ffffff")

    ax.set_xlim(880, 2480)
    ax.set_xticks([1000, 1250, 1500, 1750, 2000, 2250])
    ax.set_xlabel("TabArena-Lite Elo (51 datasets, fold 0, RandomForest default = 1000, 95% bootstrap CI)", fontsize=10.5, color=INK2, labelpad=8)
    ax.grid(axis="x", color=GRID, linestyle="-", linewidth=1.0, zorder=0)
    legend_handles = [
        Patch(facecolor=C_OURS, label="Inkling-2-Mini after post-training (MLR-Elite, 3.4B active)"),
        Patch(facecolor=C_BASE, label="Inkling-2-Mini base (same plain-Python loop)"),
        Patch(facecolor=C_GPT, label="GPT-6.2 Sol via OpenRouter (same plain-Python loop)"),
        Patch(facecolor=C_PUB, label="Published TabArena results"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#16213a", edgecolor="#243352", labelcolor=INK, fontsize=8.8)

    fig.text(0.025, 0.962, "Inkling-2-Mini before and after post-training, among 129 published TabArena-Lite results",
             fontsize=13.5, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.025, 0.927, "Agents write plain Python with no tabular foundation model and no AutoML wrapper. [n/51] counts valid tasks; failed tasks score as dummy.",
             fontsize=9.4, color=INK2, ha="left", va="top")
    fig.subplots_adjust(left=0.285, right=0.975, top=0.885, bottom=0.085)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


def make_charts(report_path: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads(report_path.read_text(encoding="utf-8"))

    # Verify strict data invariants before plotting
    assert rep["n_tasks"] == 51
    assert len(rep["per_dataset_51"]) == 51

    make_chart05_dot_ci(rep, out_dir / "05_tabarena_lite_official_elo.png")
    social_card(rep, out_dir / "05s_social_card.png")
    chart06(rep, out_dir / "06_tabarena_lite_scaling_and_reliability.png")
    chart07(rep, out_dir / "07_per_dataset_k4.png")
    chart08(
        {
            "Clean, above elite threshold: replayed": 412,
            "Clean below threshold (262) / API err (1)": 263,
            "No accepted submission": 247,
            "Flagged and vetoed by White Circle v5": 102,
        },
        out_dir / "08_rollout_fate.png",
    )
    print("WROTE_ALL_5_TABARENA_AND_WC_CHARTS_OK")


if __name__ == "__main__":
    make_charts(Path(sys.argv[1]), Path(sys.argv[2]))
