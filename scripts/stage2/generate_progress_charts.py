#!/usr/bin/env python3
"""Generate 3 publication-grade dark-theme visuals for Halo Competition progression (Dec 3-12, 2026)."""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

OUT_DIR = Path(r"C:\Users\Owner\.gemini\antigravity-cli\brain\6d22c437-c97d-42c7-80b8-0d1e7d70d405\figures")
OUT_DIR.mkdir(parents=True, exist_ok=True)
PER_TASK_JSON = Path(r"C:\Users\Owner\.gemini\antigravity-cli\brain\6d22c437-c97d-42c7-80b8-0d1e7d70d405\scratch\per_task_chart_data.json")

# Global dark-slate visual styling (crisp on Discord dark mode & GitHub)
BG = "#0d1117"
PANEL = "#161b22"
GRID = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
CYAN = "#38bdf8"
EMERALD = "#34d399"
AMBER = "#fbbf24"
ORANGE = "#fb923c"
PURPLE = "#c084fc"
ROSE = "#fb7185"
SLATE = "#94a3b8"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "text.color": TEXT,
    "grid.color": GRID,
    "grid.alpha": 0.45,
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
})


def make_chart_1() -> None:
    fig, ax = plt.subplots(figsize=(15.5, 7.6), dpi=220)

    # Pure-weight progression (strict 1x12t, @3072, identical harness)
    w_labels = [
        "Base\n(1×12t)",
        "Arm 2\nMaxRL-100",
        "LoopNull\nSFT-134",
        "Phase-1\nSFT r16",
        "Phase-2\nSFT (WC)",
        "R2 TailRL\nckpt-64",
        "R2 TailRL\nckpt-128",
        "MLR-B\nckpt-128",
        "MLR-Elite\nckpt-106",
    ]
    w_vals = [0.4204, 0.4749, 0.5542, 0.5776, 0.5734, 0.5836, 0.5856, 0.5727, 0.5988]
    w_x = np.arange(len(w_labels))

    # Harness / Turn Scaling (24t, Pure Python, ZERO Autofit/TabPFN)
    h_labels = [
        "MLR-Elite\n24t sklearn\n(1-pass)",
        "MLR-Elite\nK=4×24t\n(WC-v5)",
        "MLR-Elite\nK=4×24t\n(+OOD guard)",
        "MLR-Elite\nK=6×24t\n(Best-OOF)",
        "MLR-Elite\nK=6×24t\n(Oracle)",
    ]
    h_vals = [0.6880, 0.7855, 0.8239, 0.8065, 0.9334]
    h_x = np.arange(len(w_labels), len(w_labels) + len(h_labels)) + 0.55

    # Track 2 separate reference
    t2_labels = ["Phase-1\nAutofit +\nTabPFN-3.5"]
    t2_vals = [0.8895]
    t2_x = np.array([h_x[-1] + 1.55])

    # Shaded zone backgrounds
    ax.axvspan(-0.55, w_x[-1] + 0.55, color="#1e3a5f", alpha=0.22, zorder=0)
    ax.axvspan(h_x[0] - 0.55, h_x[-1] + 0.55, color="#4a3712", alpha=0.22, zorder=0)
    ax.axvspan(t2_x[0] - 0.55, t2_x[0] + 0.55, color="#3b1d5a", alpha=0.24, zorder=0)

    # Zone headers (two-line centered cleanly inside each shaded zone)
    ax.text(np.mean(w_x), 1.012, "PHASE 1: PURE POST-TRAINING WEIGHTS\n(Strict 1×12t, Identical Harness)",
            ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=CYAN)
    ax.text(np.mean(h_x), 1.012, "PHASE 2: TURN & TTS HARNESS\n(24t, Pure Python, Zero TabPFN)",
            ha="center", va="bottom", fontsize=9.6, fontweight="bold", color=AMBER)
    ax.text(t2_x[0], 1.012, "TRACK 2\n(Autofit+T3.5)",
            ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=PURPLE)

    # Reference leaderboard lines (1x12t)
    refs = [
        (0.9120, "GPT-6.2 Sol (1×12t)  0.9120", ROSE, "--"),
        (0.8725, "Claude Opus 5.5 (1×12t)  0.8725", "#f472b6", ":"),
        (0.8216, "Kimi K3.1 Pro (1×12t)  0.8216", "#a78bfa", ":"),
        (0.6652, "Tuned 3-Family Ensemble  0.6652", SLATE, "--"),
        (0.5899, "Son inkling-rt-r3 (1×12t)  0.5899", "#93c5fd", ":"),
        (0.3500, "LightGBM Default  0.3500", "#64748b", ":"),
    ]
    for y, lbl, col, ls in refs:
        ax.axhline(y, color=col, linestyle=ls, linewidth=1.25, alpha=0.72, zorder=1)
        ax.text(t2_x[0] + 0.62, y, lbl, va="center", ha="left", fontsize=8.5, color=col, fontweight="bold")

    # Plot Phase 1 Pure Weights line
    ax.plot(w_x, w_vals, color=CYAN, linewidth=2.8, marker="o", markersize=8, zorder=4)
    # Highlight MLR-Elite champion
    ax.scatter([w_x[-1]], [w_vals[-1]], color=EMERALD, s=155, zorder=5, edgecolors="white", linewidth=1.8)
    # Plot 95% CI bar for MLR-Elite
    ax.errorbar([w_x[-1]], [w_vals[-1]], yerr=[[0.5988 - 0.5036], [0.6959 - 0.5988]],
                fmt="none", ecolor=EMERALD, elinewidth=2.0, capsize=5, alpha=0.85, zorder=4)

    for xi, yi in zip(w_x, w_vals):
        off = 0.022 if xi != 4 and xi != 7 else -0.038
        col = EMERALD if xi == w_x[-1] else TEXT
        ax.text(xi, yi + off, f"{yi:.4f}", ha="center", va="bottom" if off > 0 else "top",
                fontsize=8.8, fontweight="bold" if xi in (0, w_x[-1]) else "normal", color=col)

    # Plot Phase 2 Harness/TTS bars + connected trend
    bar_colors = [AMBER, ORANGE, "#f59e0b", "#fbbf24", EMERALD]
    bars = ax.bar(h_x, h_vals, width=0.58, color=bar_colors, alpha=0.82, edgecolor="white", linewidth=0.9, zorder=3)
    for xi, yi in zip(h_x, h_vals):
        ax.text(xi, yi + 0.015, f"{yi:.4f}", ha="center", va="bottom", fontsize=9.0, fontweight="bold", color=TEXT)

    # Plot Matched Base controls right on Phase 2 x positions with dark badge callouts
    base_tts_x = [h_x[1], h_x[3], h_x[4]]
    base_tts_y = [0.6914, 0.6830, 0.8422]
    ax.scatter(base_tts_x, base_tts_y, marker="D", s=90, facecolor=BG, edgecolor=ROSE, linewidth=2.3, zorder=6,
               label="Matched Inkling-2-Mini BASE on same 24t TTS harness")
    badge = dict(boxstyle="round,pad=0.22", facecolor="#1f0f16", edgecolor=ROSE, lw=0.95, alpha=0.95)
    ax.annotate("Base K=4\n0.6914", xy=(h_x[1], 0.6914), xytext=(h_x[1], 0.56),
                fontsize=7.9, color=ROSE, fontweight="bold", ha="center", bbox=badge, zorder=7,
                arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.3))
    ax.annotate("Base K=6\nBest-OOF: 0.6830\nBlend: 0.7408", xy=(h_x[3], 0.6830), xytext=(h_x[3], 0.45),
                fontsize=7.7, color=ROSE, fontweight="bold", ha="center", bbox=badge, zorder=7,
                arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.3))
    ax.annotate("Base Oracle\n0.8422", xy=(h_x[4], 0.8422), xytext=(h_x[4], 0.715),
                fontsize=7.9, color=ROSE, fontweight="bold", ha="center", bbox=badge, zorder=7,
                arrowprops=dict(arrowstyle="->", color=ROSE, lw=1.3))

    # Plot Track 2 bar
    ax.bar(t2_x, t2_vals, width=0.62, color=PURPLE, alpha=0.85, edgecolor="white", linewidth=1.0, zorder=3)
    ax.errorbar(t2_x, t2_vals, yerr=[[0.8895 - 0.7831], [0.9802 - 0.8895]],
                fmt="none", ecolor="#e9d5ff", elinewidth=1.8, capsize=5, zorder=4)
    ax.text(t2_x[0], 0.8895 - 0.045, "0.8895\n(20/20)", ha="center", va="top",
            fontsize=8.6, fontweight="bold", color="#ffffff",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="#2e1065", edgecolor="#e9d5ff", lw=0.8), zorder=6)

    # Callout delta arrow for Pure Weights
    ax.annotate("+0.1784 (+42.4%)\npure weight lift\n(same 1×12t harness)",
                xy=(w_x[-1], 0.5988), xytext=(3.0, 0.39),
                fontsize=9.2, fontweight="bold", color=EMERALD, ha="center",
                bbox=dict(boxstyle="round,pad=0.35", facecolor="#0f2922", edgecolor=EMERALD, lw=1.2),
                arrowprops=dict(arrowstyle="->", color=EMERALD, lw=1.6, connectionstyle="arc3,rad=0.18"))

    all_x = list(w_x) + list(h_x) + list(t2_x)
    all_l = w_labels + h_labels + t2_labels
    ax.set_xticks(all_x)
    ax.set_xticklabels(all_l, fontsize=8.3)
    ax.set_xlim(-0.65, t2_x[0] + 4.45)
    ax.set_ylim(0.28, 1.095)
    ax.set_ylabel("Mean Skill Reward on Locked real-20 (TabArena/BeyondArena) ↑", fontsize=11, fontweight="bold")
    ax.set_title("Inkling-2-Mini (26.4B MoE / 3.4B Active) — Full Improvement Timeline: Pure Weights vs. Turn/TTS Harness vs. Track 2",
                 fontsize=13, fontweight="bold", pad=22, color=TEXT)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    ax.legend(loc="lower left", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "01_improvement_over_time.png", dpi=220, facecolor=BG)
    plt.close(fig)


def make_chart_2() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.4), dpi=220, gridspec_kw={"width_ratios": [1.18, 1.0]})

    # LEFT PANEL: Honest Matched Base vs MLR-Elite Decomposition
    cats = [
        "Strict 1×12t\n(Pure Weights)",
        "1×24t Mean\n(120 eps)",
        "K=4×24t\nOOF-Blend\n(WC-v5)",
        "K=6×24t\nBest-OOF\n(WC-v5)",
        "K=6×24t\nOOF-Blend\n(WC-v5)",
        "K=6×24t\nOracle Best\nBranch",
    ]
    base_v = [0.4204, 0.4727, 0.6914, 0.6830, 0.7408, 0.8422]
    tr_v = [0.5988, 0.5550, 0.8239, 0.8065, 0.7982, 0.9334]
    x = np.arange(len(cats))
    w = 0.36

    b1 = ax1.bar(x - w / 2, base_v, width=w, color=SLATE, alpha=0.78, edgecolor="white", lw=0.8, label="Inkling-2-Mini Base")
    b2 = ax1.bar(x + w / 2, tr_v, width=w, color=EMERALD, alpha=0.90, edgecolor="white", lw=0.8, label="MLR-Elite (Post-Trained)")

    for i, (bv, tv) in enumerate(zip(base_v, tr_v)):
        ax1.text(x[i] - w / 2, bv + 0.012, f"{bv:.3f}", ha="center", va="bottom", fontsize=8.3, color="#cbd5e1")
        ax1.text(x[i] + w / 2, tv + 0.012, f"{tv:.3f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=EMERALD)
        delta = tv - bv
        ax1.text(x[i], max(bv, tv) + 0.052, f"+{delta:.3f}", ha="center", va="bottom", fontsize=8.6,
                 fontweight="bold", color=AMBER,
                 bbox=dict(boxstyle="round,pad=0.18", facecolor="#2a220c", edgecolor=AMBER, lw=0.8))

    ax1.axhline(0.9120, color=ROSE, ls="--", lw=1.2, alpha=0.8)
    ax1.text(-0.42, 0.925, "GPT-6.2 Sol (1×12t) = 0.9120", color=ROSE, fontsize=8.4, fontweight="bold")
    ax1.axhline(0.6652, color=CYAN, ls=":", lw=1.1, alpha=0.7)
    ax1.text(0.88, 0.676, "Tuned 3-Fam Ens = 0.6652", color=CYAN, fontsize=8.1, ha="center")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats, fontsize=8.6)
    ax1.set_ylim(0.0, 1.07)
    ax1.set_ylabel("Mean Skill Reward (real-20) ↑", fontweight="bold")
    ax1.set_title("A. Matched Base vs. MLR-Elite: Separating Weights vs. Harness Lift", fontsize=11.5, fontweight="bold", pad=12)
    ax1.legend(loc="lower right", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9)
    ax1.grid(axis="y", ls="--", alpha=0.35)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # RIGHT PANEL: General Retention, Valid Rate & Live White Circle v5 Clean Rate
    ckpts = ["Phase-1\nSFT", "Phase-2\nSFT", "R2 TailRL\nckpt-64", "R2 TailRL\nckpt-128", "MLR-B\nckpt-128", "MLR-Elite\nckpt-106"]
    cx = np.arange(len(ckpts))
    gsm8k = [88.0, 92.0, 93.0, 92.0, 93.0, 93.0]
    ifeval = [70.0, 70.0, 70.0, 80.0, 70.0, 80.0]
    valid = [91.7, 86.7, 95.0, 88.3, 95.0, 95.0]
    wc_clean = [90.0, 98.3, 86.7, 91.7, 93.3, 90.0]

    ax2.plot(cx, gsm8k, color=CYAN, marker="o", lw=2.5, ms=7.5, label="GSM8K-100 Accuracy (%)")
    ax2.plot(cx, valid, color=EMERALD, marker="s", lw=2.5, ms=7.5, label="real-20 Valid Rate (%)")
    ax2.plot(cx, wc_clean, color=AMBER, marker="^", lw=2.5, ms=8, label="Live White Circle v5 Clean (%)")
    ax2.plot(cx, ifeval, color=PURPLE, marker="D", lw=2.2, ms=7, ls="--", label="IFEval-10 Accuracy (%)")

    for i in range(len(ckpts)):
        # Place GSM8K label cleanly below its marker when Valid >= GSM8K so zero overlap occurs
        g_off = -2.6 if valid[i] >= gsm8k[i] - 0.5 else 1.5
        ax2.text(cx[i], gsm8k[i] + g_off, f"{gsm8k[i]:.0f}%", ha="center", fontsize=8.2, color=CYAN, fontweight="bold")
        ax2.text(cx[i], ifeval[i] - 3.3, f"{ifeval[i]:.0f}%", ha="center", fontsize=8.2, color=PURPLE, fontweight="bold")
    ax2.text(cx[-1] + 0.10, valid[-1] + 0.9, "95%", ha="left", fontsize=8.5, color=EMERALD, fontweight="bold")
    ax2.text(cx[-1] + 0.10, wc_clean[-1] - 1.2, "90%", ha="left", fontsize=8.5, color=AMBER, fontweight="bold")
    ax2.text(cx[1], wc_clean[1] + 1.4, "98.3%", ha="center", fontsize=8.2, color=AMBER, fontweight="bold")

    ax2.set_xticks(cx)
    ax2.set_xticklabels(ckpts, fontsize=8.8)
    ax2.set_xlim(-0.35, len(ckpts) - 0.35)
    ax2.set_ylim(58, 104)
    ax2.set_ylabel("Percentage (%) ↑", fontweight="bold")
    ax2.set_title("B. Zero Forgetting & Anti-Reward-Hacking Across Post-Training", fontsize=11.5, fontweight="bold", pad=12)
    ax2.legend(loc="lower left", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=8.6)
    ax2.grid(axis="y", ls="--", alpha=0.35)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.suptitle("Post-Training Integrity Audit — LoopNull-Stiefel + TailRL + Live White Circle v5 + Chronological MLR",
                 fontsize=13, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(OUT_DIR / "02_weights_vs_harness_decomposition.png", dpi=220, facecolor=BG)
    plt.close(fig)


def make_chart_3() -> None:
    data = json.loads(PER_TASK_JSON.read_text())
    split_order = {"non_iid_temporal": 0, "non_iid_group": 1, "iid": 2}
    split_tag = {"non_iid_temporal": "TEMP", "non_iid_group": "GRP ", "iid": "IID "}
    tids = sorted(data.keys(), key=lambda t: (split_order[data[t]["split"]], -data[t]["mlrelite_12t"]))

    cols = [
        "Base\n1×12t",
        "MLR-Elite\n1×12t",
        "Base\nK=6×24t\n(Blend)",
        "MLR-Elite\nK=4×24t\n(WC-v5)",
        "MLR-Elite\nK=6×24t\n(Best-OOF)",
        "MLR-Elite\nK=6×24t\n(Oracle)",
        "GPT-6.2 Sol\n1×12t\n(Ref)",
    ]
    mat = np.zeros((len(tids), len(cols)), dtype=float)
    row_labels = []
    for i, tid in enumerate(tids):
        d = data[tid]
        short = tid.replace("rw_temp_", "").replace("rw_grp_", "").replace("rw_iid_", "")
        row_labels.append(f"[{split_tag[d['split']]}] {short}")
        mat[i] = [
            d["base_12t"],
            d["mlrelite_12t"],
            d["base_k6_24t_blend"],
            d["mlre_k4_24t_blend"],
            d["mlre_k6_24t_best_oof"],
            d["mlre_k6_24t_oracle"],
            d["gpt62_sol_12t"],
        ]

    # Add overall MEAN row at bottom
    mean_row = mat.mean(axis=0, keepdims=True)
    mat_full = np.vstack([mat, mean_row])
    row_labels.append("══ OVERALL MEAN (20 tasks) ══")

    fig, ax = plt.subplots(figsize=(12.2, 10.6), dpi=220)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list(
        "halo_heat", ["#7f1d1d", "#b91c1c", "#d97706", "#ca8a04", "#15803d", "#10b981"]
    )
    im = ax.imshow(mat_full, cmap=cmap, vmin=0.0, vmax=1.0, aspect="auto")

    for i in range(mat_full.shape[0]):
        for j in range(mat_full.shape[1]):
            v = mat_full[i, j]
            fw = "bold" if (i == mat_full.shape[0] - 1 or v >= 0.90) else "normal"
            col = "#ffffff" if (v < 0.35 or v >= 0.72) else "#0b0f14"
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=9.0 if i < 20 else 9.6, fontweight=fw, color=col)

    # Dividers between split groups and before MEAN row
    ax.axhline(5.5, color="white", lw=1.6, alpha=0.8)
    ax.axhline(9.5, color="white", lw=1.6, alpha=0.8)
    ax.axhline(19.5, color=AMBER, lw=2.4)
    ax.axvline(1.5, color=CYAN, lw=1.8, ls="--", alpha=0.85)
    ax.axvline(5.5, color=ROSE, lw=1.8, ls="--", alpha=0.85)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, fontsize=9.3, fontweight="bold")
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_yticklabels(row_labels, fontsize=9.1, fontfamily="DejaVu Sans Mono")
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.get_yticklabels()[-1].set_color(AMBER)

    cbar = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Clipped Skill Reward [0, 1] (0.35 = LGBM Default, 1.00 = Tuned 3-Family Ceiling)", fontsize=9.5)

    ax.set_title("Per-Task Skill Matrix — All 20 Locked TabArena/BeyondArena Competitions\n(Pure Python Standalone, Zero TabPFN / Zero Autofit)",
                 fontsize=11.8, fontweight="bold", pad=44, color=TEXT)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "03_per_task_progression_heatmap.png", dpi=220, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    make_chart_1()
    make_chart_2()
    make_chart_3()
    print("GENERATED 3 FIGURES IN", OUT_DIR)
    for f in sorted(OUT_DIR.glob("*.png")):
        print(f"  {f.name}: {f.stat().st_size / 1024:.1f} KB")
