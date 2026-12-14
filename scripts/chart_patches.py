#!/usr/bin/env python3
"""Drop-in chart functions for generate_tabarena_charts.py. Tested against tabarena_preview_check.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

BG, INK, INK2, GRID, AXIS = "#0f172a", "#f1f5f9", "#9ca3af", "#243044", "#475569"


def r0(v: float) -> int:
    """Round half up, so 1150.5 prints as 1151 and printed values agree with printed deltas."""
    return int(v + 0.5)
C_OURS, C_BASE, C_GPT, C_PUB = "#00a888", "#e76624", "#338ced", "#8793a6"  # validated: CVD dE 12.8, normal dE 19.4


def _style(fig, axes):
    fig.patch.set_facecolor(BG)
    for a in axes:
        a.set_facecolor(BG)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            a.spines[s].set_color(AXIS)
        a.tick_params(colors=INK2, labelsize=11)


def social_card(rep: dict, out_path: Path) -> None:
    """Chart 05s. Ten rows, large type, legible in a phone feed without zooming. Use for X post 1 and the Space thumbnail."""
    lb = {r["method"]: r for r in rep["leaderboard_all"]}
    spec = [
        ("CAUSILO-1.5 (default)", "Causilo-1.5 (best published)", C_PUB),
        ("GPT-6.2 Sol (K=4x24t Blend)", "GPT-6.2 Sol, 4 attempts", C_GPT),
        ("AutoGluon 1.6 (extreme, 4h)", "AutoGluon 1.6 extreme, 4 h", C_PUB),
        ("GPT-6.2 Sol (1x24t b0)", "GPT-6.2 Sol, 1 attempt", C_GPT),
        ("MLR-Elite (K=4x24t Blend)", "Post-trained, 4 attempts", C_OURS),
        ("GBM (tuned + ensemble)", "LightGBM tuned + ensembled", C_PUB),
        ("Base (K=4x24t Blend)", "Base, 4 attempts", C_BASE),
        ("MLR-Elite (1x24t b0)", "Post-trained, 1 attempt", C_OURS),
        ("Base (1x24t b0)", "Base, 1 attempt", C_BASE),
        ("GBM (default)", "LightGBM default", C_PUB),
    ]
    rows = sorted(((lb[k], lab, col, k) for k, lab, col in spec), key=lambda t: t[0]["elo"])
    y = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(8, 8.4), dpi=200)
    _style(fig, [ax])
    for yi, (r, lab, col, key) in zip(y, rows):
        ax.plot([r["elo"] - r["elo_minus"], r["elo"] + r["elo_plus"]], [yi, yi], color=col, lw=2.2, alpha=0.55, solid_capstyle="round", zorder=3)
        ax.scatter([r["elo"]], [yi], s=150, color=col, edgecolors=BG, linewidths=2, zorder=4)
        ax.text(1.03, yi, f"{r0(r['elo'])}", transform=ax.get_yaxis_transform(), ha="left", va="center", fontsize=15, color=INK,
                fontweight="bold" if col != C_PUB else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _, _ in rows], fontsize=14.5, color=INK)
    for tick, (_, _, col, _) in zip(ax.get_yticklabels(), rows):
        if col == C_PUB:
            tick.set_color(INK2)
    pos = {key: yi for yi, (_, _, _, key) in zip(y, rows)}
    m, b = lb["MLR-Elite (1x24t b0)"], lb["Base (1x24t b0)"]
    xb = max(m["elo"] + m["elo_plus"], b["elo"] + b["elo_plus"]) + 45
    y0, y1 = pos["Base (1x24t b0)"], pos["MLR-Elite (1x24t b0)"]
    ax.plot([xb - 18, xb, xb, xb - 18], [y0, y0, y1, y1], color=INK, lw=1.6, zorder=5)
    ax.text(xb + 22, (y0 + y1) / 2, f"+{r0(m['elo']) - r0(b['elo'])} Elo\nfrom post-training", ha="left", va="center", fontsize=14.5, color=INK, fontweight="bold", linespacing=1.25)
    ax.set_xlim(980, 2330)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([1000, 1250, 1500, 1750, 2000, 2250])
    ax.grid(axis="x", color=GRID, linewidth=1, zorder=0)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Elo (RandomForest default = 1000), 95% CI", fontsize=12, color=INK2, labelpad=8)
    fig.text(0.035, 0.955, f"Post-training adds {r0(m['elo']) - r0(b['elo'])} Elo in a single attempt", fontsize=20, fontweight="bold", color=INK, ha="left")
    fig.text(0.035, 0.905, "Inkling-2-Mini (3.4B active) on 51 TabArena-Lite datasets, scored against 129 published\nmethods. Agents write plain Python: no tabular foundation model, no AutoML wrapper.\nA failed run is scored as a dummy model.",
             fontsize=11.8, color=INK2, ha="left", va="top", linespacing=1.35)
    fig.subplots_adjust(left=0.40, right=0.88, top=0.80, bottom=0.10)
    fig.savefig(out_path, dpi=200, facecolor=BG)
    plt.close(fig)


def chart06(rep: dict, out_path: Path) -> None:
    """Chart 06 replacement. Left: Elo by number of attempts with CI bands. Right: tasks finished by number of attempts."""
    ks = [1, 2, 3, 4]
    sc, st = rep["k_scaling"], rep["stats"]
    lb = {r["method"]: r for r in rep["leaderboard_all"]}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13.2, 6.0), dpi=220, gridspec_kw={"width_ratios": [1.3, 1.0]})
    _style(fig, [a1, a2])
    series = (("Base", C_BASE, "Base Inkling-2-Mini"), ("MLR-Elite", C_OURS, "Post-trained (MLR-Elite)"))
    elo = {}
    for name, col, lab in series:
        e = np.array([sc[name][f"K={k}"]["elo"] for k in ks])
        hi = np.array([sc[name][f"K={k}"]["elo+"] for k in ks])
        lo = np.array([sc[name][f"K={k}"]["elo-"] for k in ks])
        elo[name] = e
        a1.fill_between(ks, e - lo, e + hi, color=col, alpha=0.13, linewidth=0, zorder=2)
        a1.plot(ks, e, color=col, lw=2.2, marker="o", ms=9, mec=BG, mew=2, label=lab, zorder=5, solid_capstyle="round")
    b, m = elo["Base"], elo["MLR-Elite"]
    for xk, val, dy, va in ((1, m[0], 10, "bottom"), (1, b[0], -10, "top"), (4, m[3], 10, "bottom"), (4, b[3], -10, "top"), (2, b[1], -10, "top")):
        a1.annotate(f"{r0(val)}", (xk, val), textcoords="offset points", xytext=(0, dy), ha="center", va=va, fontsize=12, fontweight="bold", color=INK, zorder=6)
    for key, lab, va, dy in (("GBM (tuned + ensemble)", "LightGBM tuned + ensembled", "bottom", 5), ("GBM (default)", "LightGBM default", "top", -5)):
        ref = lb[key]["elo"]
        a1.axhline(ref, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
        a1.annotate(f"{lab}, {r0(ref)}", (2.55, ref), textcoords="offset points", xytext=(0, dy), ha="center", va=va, fontsize=10.5, color=INK2)
    g = sc["GPT-6.2 Sol"]
    a1.text(0.02, 0.975, f"GPT-6.2 Sol in the same loop: {r0(g['K=1']['elo'])} with 1 attempt, {r0(g['K=4']['elo'])} with 4 (above this scale).",
            transform=a1.transAxes, fontsize=10.5, color=INK2, va="top", ha="left")
    a1.set_xlim(0.7, 4.3)
    a1.set_ylim(1010, 1500)
    a1.set_xticks(ks)
    a1.set_xticklabels(["1 attempt", "2", "3", "4 attempts"], fontsize=12, color=INK)
    a1.set_ylabel("TabArena-Lite Elo, 51 datasets", fontsize=11.5, color=INK2)
    a1.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    a1.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=11.5)
    a1.set_title("One post-trained attempt scores like two base attempts", fontsize=13, fontweight="bold", color=INK, loc="left", pad=12)

    for name, col, lab in series:
        v = [st[name][f"K={k}_valid_tasks"] for k in ks]
        a2.plot(ks, v, color=col, lw=2.2, marker="o", ms=9, mec=BG, mew=2, zorder=5, solid_capstyle="round")
        for i in ((0, 3) if name == "Base" else (0, 1)):
            a2.annotate(f"{v[i]}", (ks[i], v[i]), textcoords="offset points", xytext=(0, 10 if name != "Base" else -10), ha="center",
                        va="bottom" if name != "Base" else "top", fontsize=12, fontweight="bold", color=INK, zorder=6)
    n_tasks = rep.get("n_tasks", 51)
    a2.axhline(n_tasks, color=INK2, lw=1.5, ls=(0, (6, 4)), zorder=1)
    a2.text(4.28, n_tasks + 0.5, f"all {n_tasks} tasks", fontsize=10.5, color=INK2, ha="right", va="bottom")
    a2.set_xlim(0.7, 4.3)
    a2.set_ylim(32, 54.5)
    a2.set_yticks([35, 40, 45, 50])
    a2.set_xticks(ks)
    a2.set_xticklabels(["1 attempt", "2", "3", "4 attempts"], fontsize=12, color=INK)
    a2.set_ylabel(f"Tasks with a valid submission (of {n_tasks})", fontsize=11.5, color=INK2)
    a2.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    mv = [st["MLR-Elite"][f"K={k}_valid_tasks"] for k in ks]
    first_full = next((k for k, v in zip(ks, mv) if v == n_tasks), None)
    ttl = f"Post-trained finishes all {n_tasks} tasks by attempt {first_full}" if first_full else "Tasks finished by number of attempts"
    a2.set_title(ttl, fontsize=13, fontweight="bold", color=INK, loc="left", pad=12)
    fig.text(0.012, 0.018, "Each attempt is one 24-turn run. Attempts are blended by host-scored out-of-fold predictions. Bands: 95% bootstrap CI. Dashed lines: published TabArena results.\n"
             "Elo here comes from one pool of 141 methods (129 published plus these 12 rows), so values sit up to 8 Elo away from the 135-method leaderboard figure.",
             fontsize=9.2, color=INK2, ha="left", va="bottom", linespacing=1.4)
    fig.subplots_adjust(left=0.065, right=0.985, top=0.90, bottom=0.185, wspace=0.2)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


def chart07(rep: dict, out_path: Path, clip: float = 20.0) -> None:
    """Chart 07. Per-dataset test error at 4 attempts, post-trained vs base, ordered by training-set size."""
    rows = sorted(rep["per_dataset_51"], key=lambda r: r["n_train"])
    rel = np.array([(r["mlr_k4"] / r["base_k4"] - 1.0) * 100.0 for r in rows])
    n = np.array([r["n_train"] for r in rows])
    x = np.arange(len(rows))
    wins, losses = int((rel < 0).sum()), int((rel > 0).sum())
    fig, ax = plt.subplots(figsize=(12.5, 6.6), dpi=220)
    _style(fig, [ax])
    ax.bar(x, np.clip(rel, -clip, clip), width=0.7, color=[C_OURS if v < 0 else C_BASE for v in rel], zorder=3)
    for xi, v in zip(x, rel):
        if abs(v) > clip:
            ax.text(xi, np.sign(v) * (clip + 0.8), f"{v:+.0f}%", ha="center", va="bottom" if v > 0 else "top", fontsize=9.5, color=INK, fontweight="bold")
    ax.axhline(0, color=AXIS, lw=1.2, zorder=4)
    bands = (("under 2,000 rows", n < 2000), ("2,000 to 9,999 rows", (n >= 2000) & (n < 10000)), ("10,000 rows or more", n >= 10000))
    for i, (lab, mask) in enumerate(bands):
        idx = x[mask]
        if i:
            ax.axvline(idx[0] - 0.5, color=AXIS, lw=1, zorder=1)
        w = int((rel[mask] < 0).sum())
        ax.text(idx.mean(), clip + 6.2, f"{lab}\npost-trained better on {w} of {int(mask.sum())}", ha="center", va="center", fontsize=11.5, color=INK, linespacing=1.35)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_ylim(-clip - 4.5, clip + 9.5)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_yticklabels(["-20%", "-10%", "0", "+10%", "+20%"])
    ax.set_xticks([])
    ax.set_xlabel("51 TabArena-Lite datasets, ordered from fewest to most training rows", fontsize=11.5, color=INK2, labelpad=10)
    ax.set_ylabel("Test error, post-trained vs base", fontsize=11.5, color=INK2)
    ax.grid(axis="y", color=GRID, linewidth=1, zorder=0)
    ax.legend(handles=[Patch(facecolor=C_OURS, label=f"Post-trained has lower error ({wins} datasets)"), Patch(facecolor=C_BASE, label=f"Base has lower error ({losses} datasets)")],
              loc="lower left", frameon=False, labelcolor=INK, fontsize=11)
    fig.text(0.012, 0.955, f"With 4 attempts each, post-trained wins {wins} datasets and base wins {losses}", fontsize=15, fontweight="bold", color=INK, ha="left")
    fig.text(0.012, 0.915, "The gain from post-training at this budget sits on the larger datasets. Bars past the scale are cut at 20% and labeled with the true value.",
             fontsize=10.8, color=INK2, ha="left")
    fig.subplots_adjust(left=0.075, right=0.985, top=0.86, bottom=0.09)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


def chart08(counts: dict, out_path: Path) -> None:
    """Chart 08. What happened to the committed RL rollouts. Pass counts in display order; the last key is the vetoed group."""
    total = sum(counts.values())
    cols = [C_OURS, "#5b6b84", "#3d4a61", "#dc3c3d"]
    fig, ax = plt.subplots(figsize=(12, 3.4), dpi=220)
    _style(fig, [ax])
    left = 0
    for (name, v), col in zip(counts.items(), cols):
        ax.barh(0, v, left=left, height=0.56, color=col, edgecolor=BG, linewidth=3, zorder=3)
        ax.text(left + total * 0.008, 0, f"{v:,}", va="center", ha="left", fontsize=14, fontweight="bold", color="#ffffff", zorder=4)
        left += v
    ax.set_xlim(0, total)
    ax.set_ylim(-0.55, 0.45)
    ax.axis("off")
    ax.legend(handles=[Patch(facecolor=c, label=f"{k} ({v / total:.1%})") for (k, v), c in zip(counts.items(), cols)], loc="upper left", bbox_to_anchor=(0, 0.02),
              ncol=2, frameon=False, labelcolor=INK, fontsize=11, handlelength=1.2, columnspacing=2.4)
    vetoed = list(counts.values())[-1]
    fig.text(0.02, 0.87, f"White Circle v5 vetoed {vetoed} of {total:,} RL rollouts before any of them could be replayed", fontsize=14.5, fontweight="bold", color=INK, ha="left")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.78, bottom=0.30)
    fig.savefig(out_path, dpi=220, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    rep = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    social_card(rep, out / "05s_social_card.png")
    chart06(rep, out / "06_attempts_and_reliability.png")
    chart07(rep, out / "07_per_dataset_k4.png")
    chart08({"Clean, above the elite threshold: replayed": 412, "Clean, below the threshold": 263, "Invalid submission": 247, "Vetoed by White Circle v5": 102}, out / "08_rollout_fate.png")
    print("WROTE_PATCHED_CHARTS_OK")
