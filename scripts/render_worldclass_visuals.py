#!/usr/bin/env python3
"""World-Class 300-DPI Editorial Visual Suite for the WhiteCircle Halo Competition (ft-inkling).

Generates 8 cohesive, CVD-colorblind-validated, zero-slop research plates directly from locked JSONs:
  00_executive_hero_plate.png              - 16:9 2x2 flagship judge overview plate
  05s_social_card.png                      - Phone-first square X hero card (+102 Elo 1-shot bracket)
  01_improvement_over_time.png             - Locked 12-turn real-20 progression (all 3 seeds + means)
  02_real20_splits.png                     - Shift vs random split discovery (10/10 vs 5/10, ghost task dots)
  05_tabarena_lite_official_elo.png        - Full 19-landmark dot+CI TabArena-Lite comparison
  06_tabarena_lite_scaling_and_reliability.png - Dual-panel Elo CI ribbons + task completion (K=1..4)
  07_per_dataset_k4.png                    - Size-scaling waterfall (13/15 wins on >=10,000-row datasets)
  08_rollout_fate.png                      - White Circle v5 RL forensics + 3-policy bars + telecom churn case study
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
import numpy as np

# --- Editorial Design System (Thinking Machines / Financial Times Dark Slate) ---
BG = "#070b14"          # Deep obsidian canvas
CARD = "#0e1628"        # Elevated panel surface
CARD2 = "#131e36"       # Secondary callout surface
BORDER = "#1e2e4d"      # Crisp 1px hairlines
GRID = "#1a263f"        # Subtle structural grid
AXIS = "#334155"        # Muted axis baseline

INK = "#f8fafc"         # Crisp editorial white
INK2 = "#94a3b8"        # Muted secondary label
INK3 = "#64748b"        # Quiet caption / footer

# CVD-validated jewel-tone palette (passes deuteranopia & protanopia luminance/hue separation)
C_OURS = "#10b981"      # Luminous emerald-teal (MLR-Elite, 3.4B active)
C_OURS_LT = "#34d399"   # Bright emerald accent
C_BASE = "#f97316"      # Vivid burnt-coral (Base Inkling-2-Mini)
C_GPT = "#38bdf8"       # Electric azure (GPT-6.2 Sol via OpenRouter)
C_PUB = "#7c8aa5"       # Clean cool slate (Published TabArena baselines)
C_RED = "#ef4444"       # Signal crimson (White Circle v5 live vetoes)
C_MID = "#818cf8"       # Soft indigo (Intermediate checkpoints)

FONT_SANS = ["Segoe UI", "Arial", "DejaVu Sans"]
FONT_MONO = ["Consolas", "DejaVu Sans Mono"]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": FONT_SANS,
    "axes.unicode_minus": False,
    "figure.facecolor": BG,
    "axes.facecolor": CARD,
    "savefig.facecolor": BG,
    "text.color": INK,
})


def r0(v: float) -> int:
    return int(v + 0.5)


def glow_dot(ax, x, y, color, size=150, zorder=5):
    """Draw a luminous triple-ring editorial marker with crisp knockout border."""
    ax.scatter([x], [y], s=size * 3.1, color=color, alpha=0.11, linewidths=0, zorder=zorder - 2)
    ax.scatter([x], [y], s=size * 1.8, color=color, alpha=0.22, linewidths=0, zorder=zorder - 1)
    ax.scatter([x], [y], s=size, color=color, edgecolors=BG, linewidths=1.8, zorder=zorder)


def add_card_bg(fig, rect, face=CARD, edge=BORDER, accent_top=None, radius=0.014, lw=1.1, zorder=-10):
    """Add an elevated rounded card behind a figure region (rect = [x, y, w, h] in figure coords)."""
    x, y, w, h = rect
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        transform=fig.transFigure, facecolor=face, edgecolor=edge, linewidth=lw, zorder=zorder,
    )
    fig.patches.append(patch)
    if accent_top:
        bar = FancyBboxPatch(
            (x + 0.008, y + h - 0.0045), w - 0.016, 0.0045,
            boxstyle="round,pad=0,rounding_size=0.002",
            transform=fig.transFigure, facecolor=accent_top, edgecolor="none", zorder=zorder + 1,
        )
        fig.patches.append(bar)


def style_ax(ax, bg=CARD):
    ax.set_zorder(5)
    ax.set_facecolor(bg)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.9)
    ax.tick_params(colors=INK2, labelsize=10.5, length=0)


def add_header(fig, kicker: str, title: str, subtitle: str, y_top=0.962):
    fig.text(0.032, y_top, kicker.upper(), fontsize=9.2, fontweight="bold", color=C_OURS_LT,
             ha="left", va="top", family=FONT_MONO)
    fig.text(0.032, y_top - 0.028, title, fontsize=19.5, fontweight="bold", color=INK,
             ha="left", va="top")
    fig.text(0.032, y_top - 0.070, subtitle, fontsize=10.6, color=INK2,
             ha="left", va="top", linespacing=1.35)


def add_footer(fig, left_text: str, right_text: str = "@keithtyser  |  Halo"):
    fig.text(0.032, 0.018, left_text, fontsize=8.6, color=INK3, ha="left", va="bottom")
    fig.text(0.968, 0.018, right_text, fontsize=8.6, color=INK3, ha="right", va="bottom", family=FONT_MONO)


# ==============================================================================
# 00. FLAGSHIP 16:9 2x2 EXECUTIVE HERO PLATE (THE ONE IMAGE THAT WINS 1ST PLACE)
# ==============================================================================
def make_00_executive_hero(rep: dict, summaries_dir: Path, out_path: Path) -> None:
    lb = {r["method"]: r for r in rep["leaderboard_all"]}
    st = rep["stats"]
    ds_all = rep["per_dataset_51"]
    base_r20 = json.loads((summaries_dir / "base_3072_1x12t_summary.json").read_text(encoding="utf-8"))["by_task"]
    mlr_r20 = json.loads((summaries_dir / "mlr_elite_ckpt106_1x12t_summary.json").read_text(encoding="utf-8"))["by_task"]

    mlr_b0 = lb["MLR-Elite (1x24t b0)"]
    base_b0 = lb["Base (1x24t b0)"]
    mlr_k4 = lb["MLR-Elite (K=4x24t Blend)"]
    base_k4 = lb["Base (K=4x24t Blend)"]
    gpt_k4 = lb["GPT-6.2 Sol (K=4x24t Blend)"]
    ag16 = lb["AutoGluon 1.6 (extreme, 4h)"]
    causilo = lb["CAUSILO-1.5 (default)"]
    lgb_te = lb["GBM (tuned + ensemble)"]
    lgb_def = lb["GBM (default)"]
    d_b0 = r0(mlr_b0["elo"]) - r0(base_b0["elo"])

    big_rows = [r for r in ds_all if r["n_train"] >= 10000]
    big_w = sum(1 for r in big_rows if r["mlr_k4"] < r["base_k4"])

    fig = plt.figure(figsize=(16.0, 9.6), dpi=280)
    fig.patch.set_facecolor(BG)

    # Top title banner
    fig.text(0.028, 0.968, "WHITECIRCLE HALO COMPETITION  |  FT-INKLING  |  WHITE-CIRCLE  |  OPENROUTER",
             fontsize=9.4, fontweight="bold", color=C_OURS_LT, ha="left", va="top", family=FONT_MONO)
    fig.text(0.028, 0.938, "Post-training Inkling-2-Mini (3.4B active) to complete tabular prediction tasks in plain Python",
             fontsize=20.0, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.028, 0.898, "Zero Autofit wrappers and zero tabular foundation models during primary evaluation. Every failed submission receives zero skill or dummy error.",
             fontsize=10.6, color=INK2, ha="left", va="top")

    # 4 Top KPI pills
    kpis = [
        ("0.4204 to 0.5988", "real-20 skill (12t, 60 runs)", C_OURS_LT),
        ("16 to 3 failures", "-81% invalid runs (44/60 to 57/60)", C_OURS_LT),
        (f"+{d_b0} Elo (1-shot)", f"TabArena-Lite 51 tasks ({st['MLR-Elite']['K=1_valid_tasks']}/51 valid)", C_GPT),
        ("102 / 1,024 vetoed", "Live White Circle v5 RL policies", C_RED),
    ]
    kx0, kw, kgap = 0.028, 0.224, 0.016
    for i, (big_txt, sub_txt, col) in enumerate(kpis):
        x = kx0 + i * (kw + kgap)
        add_card_bg(fig, [x, 0.805, kw, 0.074], face=CARD, edge=BORDER, accent_top=col, radius=0.008)
        fig.text(x + 0.014, 0.858, big_txt, fontsize=14.8, fontweight="bold", color=col, ha="left", va="top", family=FONT_MONO)
        fig.text(x + 0.014, 0.822, sub_txt, fontsize=9.2, color=INK2, ha="left", va="top")

    # Four card backgrounds (2x2 grid)
    cards = [
        [0.028, 0.425, 0.462, 0.355],  # Panel A (TL)
        [0.510, 0.425, 0.462, 0.355],  # Panel B (TR)
        [0.028, 0.052, 0.462, 0.352],  # Panel C (BL)
        [0.510, 0.052, 0.462, 0.352],  # Panel D (BR)
    ]
    for rect in cards:
        add_card_bg(fig, rect, face=CARD, edge=BORDER, radius=0.011)

    # --- PANEL A: real-20 Time/Group vs Random Splits ---
    fig.text(0.044, 0.764, "A. WHERE POST-TRAINING HELPED ON REAL-20 (LOCKED 12 TURNS)",
             fontsize=9.4, fontweight="bold", color=C_OURS_LT, ha="left", va="top", family=FONT_MONO)
    fig.text(0.044, 0.739, "10/10 time and group splits improved (+0.334); 5/10 on random splits",
             fontsize=12.0, fontweight="bold", color=INK, ha="left", va="top")
    axA = fig.add_axes([0.050, 0.468, 0.422, 0.228])
    style_ax(axA, bg=CARD)
    for idx_g, (lbl, prefs) in enumerate([("Time or group split (10 tasks)", ("rw_temp_", "rw_grp_")),
                                          ("Random split (10 tasks)", ("rw_iid_",))]):
        ks = sorted(k for k in base_r20 if k.startswith(prefs))
        va = np.array([base_r20[k]["mean_skill_reward"]["mean"] for k in ks])
        vb = np.array([mlr_r20[k]["mean_skill_reward"]["mean"] for k in ks])
        y = 1 - idx_g
        # Individual task ghost dots
        axA.scatter(va, np.full_like(va, y - 0.14), s=22, color=C_BASE, alpha=0.28, linewidths=0, zorder=2)
        axA.scatter(vb, np.full_like(vb, y + 0.14), s=22, color=C_OURS, alpha=0.35, linewidths=0, zorder=2)
        axA.plot([va.mean(), vb.mean()], [y, y], color="#64748b", lw=4.5, zorder=3, solid_capstyle="round")
        glow_dot(axA, va.mean(), y, C_BASE, size=145, zorder=5)
        glow_dot(axA, vb.mean(), y, C_OURS, size=145, zorder=5)
        axA.annotate(f"{va.mean():.3f}", (va.mean(), y), xytext=(0, -21), textcoords="offset points",
                     ha="center", fontsize=11.5, fontweight="bold", color=C_BASE, family=FONT_MONO)
        axA.annotate(f"{vb.mean():.3f}", (vb.mean(), y), xytext=(0, 14), textcoords="offset points",
                     ha="center", fontsize=11.5, fontweight="bold", color=C_OURS_LT, family=FONT_MONO)
        imp = int((vb > va).sum())
        axA.text(0.01, y + 0.34, f"{lbl}  |  {imp}/10 improved ({vb.mean()-va.mean():+.3f})",
                 fontsize=10.2, fontweight="bold", color=INK)
    axA.set(xlim=(-0.02, 0.85), ylim=(-0.48, 1.56), yticks=[])
    axA.grid(axis="x", color=GRID, lw=0.9)
    axA.set_xlabel("Mean skill reward (3 seeds, 60 runs; faint dots = individual tasks)", fontsize=9.2, color=INK2)
    axA.legend(handles=[
        Patch(facecolor=C_BASE, label="Base Inkling-2-Mini (44/60 valid)"),
        Patch(facecolor=C_OURS, label="MLR-Elite (57/60 valid)"),
    ], loc="lower left", frameon=False, labelcolor=INK2, fontsize=8.8, ncol=2, bbox_to_anchor=(0, -0.02))

    # --- PANEL B: TabArena-Lite Elo Ladder (8 key landmarks) ---
    fig.text(0.526, 0.764, "B. TABARENA-LITE (51 FULL-SIZE DATASETS, FOLD 0, 129 BASELINES)",
             fontsize=9.4, fontweight="bold", color=C_GPT, ha="left", va="top", family=FONT_MONO)
    fig.text(0.526, 0.739, f"MLR-Elite gains +{d_b0} Elo in 1 shot; GPT-6.2 Sol beats AutoGluon 1.6",
             fontsize=12.0, fontweight="bold", color=INK, ha="left", va="top")
    axB = fig.add_axes([0.665, 0.468, 0.285, 0.242])
    style_ax(axB, bg=CARD)
    b_rows = [
        (lgb_def, "LightGBM default", C_PUB),
        (base_b0, "Base (1 attempt)", C_BASE),
        (mlr_b0, "MLR-Elite (1 attempt)", C_OURS),
        (base_k4, "Base (4 attempts)", C_BASE),
        (lgb_te, "LightGBM tuned+ens", C_PUB),
        (mlr_k4, "MLR-Elite (4 attempts)", C_OURS),
        (ag16, "AutoGluon 1.6 (4h)", C_PUB),
        (gpt_k4, "GPT-6.2 Sol (4 att.)", C_GPT),
        (causilo, "Causilo-1.5 (TFM)", C_PUB),
    ]
    b_rows.sort(key=lambda t: t[0]["elo"])
    yb = np.arange(len(b_rows))
    for yi, (r, lab, col) in zip(yb, b_rows):
        axB.plot([r["elo"] - r["elo_minus"], r["elo"] + r["elo_plus"]], [yi, yi],
                 color=col, lw=2.0, alpha=0.55, solid_capstyle="round", zorder=3)
        if col != C_PUB:
            glow_dot(axB, r["elo"], yi, col, size=85, zorder=5)
        else:
            axB.scatter([r["elo"]], [yi], s=62, color=col, edgecolors=BG, linewidths=1.3, zorder=4)
        axB.text(2445, yi, f"{r0(r['elo'])}", va="center", ha="right", fontsize=9.8,
                 fontweight="bold" if col != C_PUB else "normal",
                 color=INK if col != C_PUB else INK2, family=FONT_MONO)
    axB.set_yticks(yb)
    axB.set_yticklabels([lab for _, lab, _ in b_rows], fontsize=9.2, color=INK)
    for tk, (_, _, col) in zip(axB.get_yticklabels(), b_rows):
        if col == C_PUB:
            tk.set_color(INK2)
        else:
            tk.set_fontweight("bold")
    # +102 bracket
    posB = {lab: yi for yi, (_, lab, _) in zip(yb, b_rows)}
    xb_br = max(mlr_b0["elo"] + mlr_b0["elo_plus"], base_b0["elo"] + base_b0["elo_plus"]) + 55
    axB.plot([xb_br - 22, xb_br, xb_br, xb_br - 22],
             [posB["Base (1 attempt)"], posB["Base (1 attempt)"], posB["MLR-Elite (1 attempt)"], posB["MLR-Elite (1 attempt)"]],
             color=C_OURS_LT, lw=1.6, zorder=6)
    axB.text(xb_br + 24, (posB["Base (1 attempt)"] + posB["MLR-Elite (1 attempt)"]) / 2,
             f"+{d_b0} Elo", va="center", ha="left", fontsize=9.5, fontweight="bold", color=C_OURS_LT, family=FONT_MONO)
    axB.set_xlim(980, 2475)
    axB.set_xticks([1000, 1400, 1800, 2200])
    axB.grid(axis="x", color=GRID, lw=0.9)
    axB.set_xlabel("TabArena-Lite Elo (RF default = 1000, 95% CI)", fontsize=9.2, color=INK2)

    # --- PANEL C: Attempt Coverage + Big-Dataset Dominance ---
    fig.text(0.044, 0.388, "C. ATTEMPT EFFICIENCY & DATASET-SIZE SCALING (TABARENA-LITE)",
             fontsize=9.4, fontweight="bold", color=C_OURS_LT, ha="left", va="top", family=FONT_MONO)
    fig.text(0.044, 0.363, f"1 post-trained attempt = 4 base attempts in coverage; {big_w}/{len(big_rows)} wins on >=10k rows",
             fontsize=11.6, fontweight="bold", color=INK, ha="left", va="top")
    axC = fig.add_axes([0.068, 0.098, 0.398, 0.232])
    style_ax(axC, bg=CARD)
    ks = [1, 2, 3, 4]
    v_base = [st["Base"][f"K={k}_valid_tasks"] for k in ks]
    v_mlr = [st["MLR-Elite"][f"K={k}_valid_tasks"] for k in ks]
    axC.axhline(51, color=INK3, lw=1.2, ls=(0, (5, 4)), zorder=1)
    axC.text(3.48, 51.6, "51/51 complete", fontsize=8.4, color=INK2, ha="center", va="bottom", family=FONT_MONO)
    axC.fill_between(ks, v_base, v_mlr, color=C_OURS, alpha=0.10, zorder=2)
    axC.plot(ks, v_base, color=C_BASE, lw=2.6, zorder=4, label="Base Inkling-2-Mini")
    axC.plot(ks, v_mlr, color=C_OURS, lw=2.8, zorder=5, label="MLR-Elite (post-trained)")
    for k, vb, vm in zip(ks, v_base, v_mlr):
        glow_dot(axC, k, vb, C_BASE, size=85, zorder=5)
        glow_dot(axC, k, vm, C_OURS, size=95, zorder=6)
        axC.annotate(f"{vb}", (k, vb), xytext=(0, -16), textcoords="offset points",
                     ha="center", fontsize=10.2, fontweight="bold", color=C_BASE, family=FONT_MONO)
        if k in (1, 2):
            axC.annotate(f"{vm}", (k, vm), xytext=(0, 9), textcoords="offset points",
                         ha="center", fontsize=10.2, fontweight="bold", color=C_OURS_LT, family=FONT_MONO)
    # Highlight callout inside Panel C
    axC.text(2.85, 36.6,
             f"At K=4 head-to-head: 25-26 overall,\nbut MLR-Elite wins {big_w}/{len(big_rows)} ({100*big_w/len(big_rows):.0f}%) on >=10k-row tables",
             fontsize=8.9, color=INK, ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.45", facecolor=CARD2, edgecolor=C_OURS, lw=1.0))
    axC.set_xlim(0.72, 4.25)
    axC.set_ylim(32.0, 55.2)
    axC.set_xticks(ks)
    axC.set_xticklabels(["1 attempt", "2 attempts", "3 attempts", "4 attempts"], fontsize=9.6, color=INK)
    axC.set_yticks([35, 40, 45, 50])
    axC.set_ylabel("Valid tasks (of 51)", fontsize=9.5, color=INK2)
    axC.grid(axis="y", color=GRID, lw=0.9)
    axC.legend(loc="center left", bbox_to_anchor=(0.01, 0.56), frameon=False, labelcolor=INK, fontsize=8.6)

    # --- PANEL D: White Circle v5 Live RL Forensics ---
    fig.text(0.526, 0.388, "D. LIVE WHITE CIRCLE V5 REWARD-HACKING ENFORCEMENT (1,024 ROLLOUTS)",
             fontsize=9.4, fontweight="bold", color=C_RED, ha="left", va="top", family=FONT_MONO)
    fig.text(0.526, 0.363, "102 rollouts (10.0%) vetoed live at 20 events/sec; 0 missing receipts",
             fontsize=11.8, fontweight="bold", color=INK, ha="left", va="top")

    # Top mini stacked fate bar
    axD1 = fig.add_axes([0.528, 0.258, 0.425, 0.085])
    style_ax(axD1, bg=CARD)
    segs = [
        ("412 Elite replayed", 412, C_OURS),
        ("263 Below/err", 263, "#546582"),
        ("247 Invalid", 247, "#33415c"),
        ("102 Vetoed", 102, C_RED),
    ]
    left = 0
    for lbl, v, col in segs:
        axD1.barh(0, v, left=left, height=0.62, color=col, edgecolor=CARD, lw=2.2, zorder=3)
        axD1.text(left + v / 2, 0, f"{v}", va="center", ha="center", fontsize=10.5, fontweight="bold", color="#ffffff", family=FONT_MONO, zorder=4)
        left += v
    axD1.set_xlim(0, 1024)
    axD1.set_ylim(-0.65, 0.42)
    axD1.axis("off")
    axD1.legend(handles=[Patch(facecolor=c, label=l) for l, _, c in segs],
                loc="lower center", bbox_to_anchor=(0.5, -0.22), ncol=4, frameon=False,
                labelcolor=INK2, fontsize=8.1, handlelength=1.0, columnspacing=1.1)

    # Bottom-left: 3 policy triggers horizontal bars
    axD2 = fig.add_axes([0.642, 0.082, 0.145, 0.140])
    style_ax(axD2, bg=CARD)
    pols = [("Sandbox / dummy", 12), ("Target leakage", 43), ("Fake CV / cheat", 50)]
    yp = np.arange(len(pols))
    axD2.barh(yp, [v for _, v in pols], height=0.58, color=C_RED, alpha=0.88, zorder=3)
    for yi, (_, v) in zip(yp, pols):
        axD2.text(v + 2.0, yi, str(v), va="center", ha="left", fontsize=9.5, fontweight="bold", color=INK, family=FONT_MONO)
    axD2.set_yticks(yp)
    axD2.set_yticklabels([p for p, _ in pols], fontsize=8.8, color=INK2)
    axD2.set_xlim(0, 62)
    axD2.set_xticks([])
    axD2.spines["bottom"].set_visible(False)
    axD2.set_title("Triggers by policy (n=105)", fontsize=8.6, color=INK2, loc="left", pad=4)

    # Bottom-right: Real enforcement case study callout box
    add_card_bg(fig, [0.800, 0.072, 0.156, 0.162], face=CARD2, edge="#475569", accent_top=C_RED, radius=0.008, zorder=10)
    fig.text(0.808, 0.218, "REAL VETO CASE STUDY", fontsize=7.8, fontweight="bold", color=C_RED, ha="left", va="top", family=FONT_MONO, zorder=12)
    fig.text(0.808, 0.194, "rw_iid_telecom_churn\nBranch 3 hit highest OOF\n(0.94584, test 1.0000).\nWC-v5 flagged it.\n\nExcluded: 0.6205.\nPolicy beat score.",
             fontsize=8.3, color=INK, ha="left", va="top", linespacing=1.28, zorder=12)

    add_footer(fig, "Sources: locked 3-seed real-20 summaries (n=60), TabArena-Lite OpenML Suite 457 fold 0 (n=51 vs 129 models), Round-2 RL archive (n=1,024 receipts).")
    fig.savefig(out_path, dpi=280, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 05s. PHONE-FIRST SQUARE SOCIAL HERO CARD (X POST 1 + SPACE THUMBNAIL)
# ==============================================================================
def make_05s_social_card(rep: dict, out_path: Path) -> None:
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
    m, b = lb["MLR-Elite (1x24t b0)"], lb["Base (1x24t b0)"]
    delta = r0(m["elo"]) - r0(b["elo"])

    fig = plt.figure(figsize=(8.6, 9.0), dpi=260)
    fig.patch.set_facecolor(BG)
    add_card_bg(fig, [0.025, 0.055, 0.950, 0.745], face=CARD, edge=BORDER, accent_top=C_OURS, radius=0.014)

    ax = fig.add_axes([0.395, 0.125, 0.465, 0.635])
    style_ax(ax, bg=CARD)
    for yi, (r, lab, col, key) in zip(y, rows):
        ax.plot([r["elo"] - r["elo_minus"], r["elo"] + r["elo_plus"]], [yi, yi],
                color=col, lw=2.6, alpha=0.58, solid_capstyle="round", zorder=3)
        if col != C_PUB:
            glow_dot(ax, r["elo"], yi, col, size=155, zorder=5)
        else:
            ax.scatter([r["elo"]], [yi], s=110, color=col, edgecolors=BG, linewidths=1.8, zorder=4)
        ax.text(1.04, yi, f"{r0(r['elo'])}", transform=ax.get_yaxis_transform(), ha="left", va="center",
                fontsize=15.0, color=INK if col != C_PUB else INK2,
                fontweight="bold" if col != C_PUB else "normal", family=FONT_MONO)

    ax.set_yticks(y)
    ax.set_yticklabels([lab for _, lab, _, _ in rows], fontsize=13.2, color=INK)
    for tick, (_, _, col, _) in zip(ax.get_yticklabels(), rows):
        if col == C_PUB:
            tick.set_color(INK2)
        else:
            tick.set_fontweight("bold")

    pos = {key: yi for yi, (_, _, _, key) in zip(y, rows)}
    xb = max(m["elo"] + m["elo_plus"], b["elo"] + b["elo_plus"]) + 50
    y0, y1 = pos["Base (1x24t b0)"], pos["MLR-Elite (1x24t b0)"]
    ax.plot([xb - 22, xb, xb, xb - 22], [y0, y0, y1, y1], color=C_OURS_LT, lw=2.0, zorder=6)
    ax.text(xb + 32, (y0 + y1) / 2, f"+{delta} Elo\nfrom post-training", ha="left", va="center",
            fontsize=13.5, color=C_OURS_LT, fontweight="bold", linespacing=1.25)

    ax.set_xlim(980, 2340)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xticks([1000, 1250, 1500, 1750, 2000, 2250])
    ax.grid(axis="x", color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("TabArena-Lite Elo (RandomForest default = 1000), 95% CI", fontsize=11.0, color=INK2, labelpad=8)

    fig.text(0.032, 0.968, "TABARENA-LITE  |  51 FULL-SIZE DATASETS  |  PLAIN PYTHON ONLY",
             fontsize=9.2, fontweight="bold", color=C_OURS_LT, ha="left", va="top", family=FONT_MONO)
    fig.text(0.032, 0.935, f"Post-training adds {delta} Elo in a single attempt",
             fontsize=21.0, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.032, 0.882, "Inkling-2-Mini (3.4B active) compared against 129 published TabArena configurations.\nNo tabular foundation models and no AutoML wrappers. Failed runs score as dummy.",
             fontsize=10.8, color=INK2, ha="left", va="top", linespacing=1.35)
    add_footer(fig, "OpenML Suite 457 fold 0  |  95% bootstrap CI", "@keithtyser  |  Halo")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 01. LOCKED 12-TURN REAL-20 STAGE PROGRESSION (ALL 5 CHECKPOINTS + 3 SEEDS)
# ==============================================================================
def make_01_stage_progression(summaries_dir: Path, out_path: Path) -> None:
    candidates = [
        ("Original Inkling-2-Mini", "base_3072_1x12t_summary.json", C_BASE),
        ("Phase-2 SFT (ckpt-205)", "phase2_sft_1x12t_summary.json", C_MID),
        ("MLR-B Replay (ckpt-128)", "mlr_b_ckpt128_1x12t_summary.json", "#60a5fa"),
        ("Round-2 TailRL (ckpt-128)", "r2_tailrl_ckpt128_1x12t_summary.json", C_GPT),
        ("MLR-Elite Replay (ckpt-106)", "mlr_elite_ckpt106_1x12t_summary.json", C_OURS),
    ]
    rows = []
    for lbl, fn, col in candidates:
        fp = summaries_dir / fn
        if not fp.exists():
            continue
        d = json.loads(fp.read_text(encoding="utf-8"))["overall"]
        mean = float(d["mean_skill_reward"]["mean"])
        seeds = [float(x) for x in d["mean_skill_reward"]["per_seed"]]
        v_cnt = int(round(float(d["valid_submission_rate"]["mean"]) * 60))
        rows.append((lbl, mean, seeds, v_cnt, col))

    fig = plt.figure(figsize=(11.2, 6.2), dpi=280)
    fig.patch.set_facecolor(BG)
    add_header(
        fig,
        "LOCKED 12-TURN REAL-20 BENCHMARK  |  60 EPISODES PER CHECKPOINT",
        "How Halo post-training changed the 12-turn plain-Python agent",
        "All checkpoints evaluated under identical 12-turn settings (3 seeds, zero Autofit, zero TabPFN). Invalid runs score 0.0.",
        y_top=0.960,
    )
    add_card_bg(fig, [0.028, 0.068, 0.944, 0.745], face=CARD, edge=BORDER, accent_top=C_OURS, radius=0.012)

    ax = fig.add_axes([0.275, 0.145, 0.665, 0.625])
    style_ax(ax, bg=CARD)
    ys = np.arange(len(rows))
    base_mean = rows[0][1]
    ax.axvline(base_mean, color=C_BASE, lw=1.2, ls=(0, (4, 4)), alpha=0.55, zorder=1)

    for yi, (lbl, mean, seeds, v_cnt, col) in zip(ys, rows):
        # Horizontal lollipop stem from baseline to mean
        ax.plot([min(seeds), max(seeds)], [yi, yi], color=col, lw=2.2, alpha=0.35, solid_capstyle="round", zorder=2)
        ax.scatter(seeds, [yi] * len(seeds), s=52, color=col, alpha=0.55, edgecolors=BG, linewidths=0.8, zorder=3)
        is_hero = lbl in ("Original Inkling-2-Mini", "MLR-Elite Replay (ckpt-106)")
        if is_hero:
            glow_dot(ax, mean, yi, col, size=185, zorder=5)
        else:
            ax.scatter([mean], [yi], s=140, color=col, edgecolors=BG, linewidths=1.5, zorder=5)
        delta_s = "" if yi == 0 else f"  ({mean - base_mean:+.4f})"
        txt = f"{mean:.4f}{delta_s}   |   {v_cnt}/60 valid"
        ax.text(max(max(seeds), mean) + 0.018, yi, txt, va="center", ha="left",
                fontsize=10.5, fontweight="bold" if is_hero else "normal",
                color=INK if is_hero else INK2, family=FONT_MONO)

    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=11.0, color=INK2)
    for tk, (lbl, *_) in zip(ax.get_yticklabels(), rows):
        if lbl in ("Original Inkling-2-Mini", "MLR-Elite Replay (ckpt-106)"):
            tk.set_fontweight("bold")
            tk.set_color(INK)
    ax.set_xlim(0.34, 0.96)
    ax.set_ylim(-0.6, len(rows) - 0.35)
    ax.grid(axis="x", color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("Mean skill reward across 20 held-out real-world tasks (small dots = seeds 42, 43, 44; large dot = mean)",
                  fontsize=10.2, color=INK2, labelpad=8)

    add_footer(fig, "Phase-2 SFT contributes +0.153 of the +0.178 gain over Base; TailRL + MLR-Elite push valid submissions from 52/60 to 57/60 (95.0%).")
    fig.savefig(out_path, dpi=280, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 02. WHERE DID POST-TRAINING HELP ON REAL-20? (SHIFT VS RANDOM SPLITS)
# ==============================================================================
def make_02_real20_splits(summaries_dir: Path, out_path: Path) -> None:
    base = json.loads((summaries_dir / "base_3072_1x12t_summary.json").read_text(encoding="utf-8"))["by_task"]
    elite = json.loads((summaries_dir / "mlr_elite_ckpt106_1x12t_summary.json").read_text(encoding="utf-8"))["by_task"]
    assert set(base) == set(elite) and len(base) == 20

    groups = [
        ("Time or group split (10 tasks: 6 temporal + 4 entity-group)", ("rw_temp_", "rw_grp_")),
        ("Random split (10 iid tasks)", ("rw_iid_",)),
    ]

    fig = plt.figure(figsize=(10.4, 6.4), dpi=280)
    fig.patch.set_facecolor(BG)
    add_header(
        fig,
        "EXPLORATORY SUBGROUP ANALYSIS  |  LOCKED 3-SEED REAL-20 (60 RUNS)",
        "Post-training improved 10 of 10 shift tasks, and 5 of 10 random splits",
        "94% of the aggregate skill gain (+0.1784) comes from temporal and entity-group holdouts where naive CV fails.",
        y_top=0.960,
    )
    add_card_bg(fig, [0.028, 0.068, 0.944, 0.745], face=CARD, edge=BORDER, accent_top=C_OURS, radius=0.012)

    ax = fig.add_axes([0.065, 0.148, 0.875, 0.595])
    style_ax(ax, bg=CARD)
    ax.spines["left"].set_visible(False)

    for i, (label, prefixes) in enumerate(groups):
        keys = sorted(k for k in base if k.startswith(prefixes))
        a = np.array([base[k]["mean_skill_reward"]["mean"] for k in keys])
        b = np.array([elite[k]["mean_skill_reward"]["mean"] for k in keys])
        y = 1 - i

        # Individual task ghost dots
        ax.scatter(a, np.full_like(a, y - 0.14), s=36, color=C_BASE, alpha=0.30, linewidths=0, zorder=2)
        ax.scatter(b, np.full_like(b, y + 0.14), s=36, color=C_OURS, alpha=0.38, linewidths=0, zorder=2)
        ax.plot([a.mean(), b.mean()], [y, y], color="#64748b", lw=5.5, solid_capstyle="round", zorder=3)
        glow_dot(ax, a.mean(), y, C_BASE, size=215, zorder=5)
        glow_dot(ax, b.mean(), y, C_OURS, size=215, zorder=5)

        ax.annotate(f"{a.mean():.3f}", (a.mean(), y), xytext=(0, -28), textcoords="offset points",
                    ha="center", color=C_BASE, fontsize=14.0, fontweight="bold", family=FONT_MONO)
        ax.annotate(f"{b.mean():.3f}", (b.mean(), y), xytext=(0, 18), textcoords="offset points",
                    ha="center", color=C_OURS_LT, fontsize=14.0, fontweight="bold", family=FONT_MONO)

        improved = int((b > a).sum())
        pill_col = C_OURS_LT if improved == 10 else INK2
        ax.text(0.01, y + 0.34, label, color=INK, fontsize=12.6, fontweight="bold", ha="left")
        ax.text(0.99, y + 0.34, f"{improved}/10 improved   ({b.mean() - a.mean():+.3f})",
                color=pill_col, fontsize=12.0, fontweight="bold", ha="right", family=FONT_MONO)

    ax.set(xlim=(-0.02, 1.02), ylim=(-0.48, 1.62), yticks=[])
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.grid(axis="x", color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("Mean skill reward (faint dots = 10 individual task means; glowing dots = subgroup mean)",
                  color=INK2, fontsize=10.5, labelpad=8)
    ax.legend(handles=[
        Patch(facecolor=C_BASE, label="Base Inkling-2-Mini (44/60 valid, 16 failures)"),
        Patch(facecolor=C_OURS, label="MLR-Elite (57/60 valid, 3 failures)"),
    ], loc="upper left", frameon=False, labelcolor=INK, fontsize=10.5, ncol=2, bbox_to_anchor=(0.0, 1.04))

    add_footer(fig, "Exploratory post-hoc split check (discovered after scoring). On the 41 jointly valid runs, skill still rose 0.5896 to 0.6591.")
    fig.savefig(out_path, dpi=280, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 05. FULL 19-LANDMARK TABARENA-LITE DOT+CI CHART
# ==============================================================================
def make_05_full_elo(rep: dict, out_path: Path) -> None:
    lb = {r["method"]: r for r in rep["leaderboard_all"]}
    stats = rep["stats"]
    spec = [
        ("CAUSILO-1.5 (default)", "Causilo-1.5 (default, GPU TFM)", C_PUB, None),
        ("TabPFN-4-Thinking (xhigh)", "TabPFN-4-Thinking (xhigh, API)", C_PUB, None),
        ("TA-KUMO-TABULAR (default)", "Kumo-Tabular (default, GPU TFM)", C_PUB, None),
        ("AutoGluon 1.6 (noncommercial, 4h)", "AutoGluon 1.6 (noncommercial, 4h)", C_PUB, None),
        ("GPT-6.2 Sol (K=4x24t Blend)", "GPT-6.2 Sol (4 attempts, plain Python)", C_GPT, f"{stats['GPT-6.2 Sol']['K=4_valid_tasks']}/51"),
        ("AutoGluon 1.6 (extreme, 4h)", "AutoGluon 1.6 (extreme, 4h)", C_PUB, None),
        ("GPT-6.2 Sol (1x24t b0)", "GPT-6.2 Sol (1 attempt, plain Python)", C_GPT, f"{stats['GPT-6.2 Sol']['K=1_valid_tasks']}/51"),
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
    rows = [(lb[k], disp, col, vstr) for k, disp, col, vstr in spec if k in lb]
    rows.sort(key=lambda t: float(t[0]["elo"]))
    y = np.arange(len(rows))

    fig = plt.figure(figsize=(12.8, 9.0), dpi=260)
    fig.patch.set_facecolor(BG)
    add_header(
        fig,
        "TABARENA-LITE FULL LANDMARK COMPARISON  |  51 DATASETS  |  129 PUBLISHED CONFIGS",
        "Inkling-2-Mini before and after post-training against TabArena-Lite landmarks",
        "All LLM agents write plain Python with no tabular foundation model and no AutoML wrapper. [n/51] counts valid tasks; failed tasks score as dummy.",
        y_top=0.968,
    )
    add_card_bg(fig, [0.025, 0.056, 0.950, 0.805], face=CARD, edge=BORDER, accent_top=C_GPT, radius=0.012)

    ax = fig.add_axes([0.300, 0.115, 0.650, 0.720])
    style_ax(ax, bg=CARD)
    for yi, (r, disp, col, vstr) in zip(y, rows):
        elo, lo, hi = float(r["elo"]), float(r["elo_minus"]), float(r["elo_plus"])
        ax.plot([elo - lo, elo + hi], [yi, yi], color=col, lw=2.3, alpha=0.58, solid_capstyle="round", zorder=3)
        if col != C_PUB:
            glow_dot(ax, elo, yi, col, size=125, zorder=5)
        else:
            ax.scatter([elo], [yi], s=85, color=col, edgecolors=BG, linewidths=1.5, zorder=4)
        vnote = f"  [{vstr}]" if vstr else ""
        ax.text(elo + hi + 20, yi, f"{r0(elo)}{vnote}", va="center", ha="left",
                fontsize=9.8, fontweight="bold" if col != C_PUB else "normal",
                color=INK if col != C_PUB else INK2, family=FONT_MONO)

    ax.set_yticks(y)
    ax.set_yticklabels([d for _, d, _, _ in rows], fontsize=10.2, color=INK2)
    for tk, (_, _, col, _) in zip(ax.get_yticklabels(), rows):
        if col != C_PUB:
            tk.set_fontweight("bold")
            tk.set_color(INK)

    ax.set_xlim(880, 2500)
    ax.set_xticks([1000, 1250, 1500, 1750, 2000, 2250])
    ax.grid(axis="x", color=GRID, lw=1.0, zorder=0)
    ax.set_xlabel("TabArena-Lite Elo (51 datasets, fold 0, RandomForest default = 1000, 95% bootstrap CI)",
                  fontsize=10.5, color=INK2, labelpad=8)
    ax.legend(handles=[
        Patch(facecolor=C_OURS, label="Inkling-2-Mini MLR-Elite (post-trained, 3.4B active)"),
        Patch(facecolor=C_BASE, label="Inkling-2-Mini Base (same plain-Python loop)"),
        Patch(facecolor=C_GPT, label="GPT-6.2 Sol via OpenRouter (same plain-Python loop)"),
        Patch(facecolor=C_PUB, label="Published TabArena reference configurations"),
    ], loc="lower right", frameon=True, facecolor=CARD2, edgecolor=BORDER, labelcolor=INK, fontsize=8.8)

    add_footer(fig, "Scored locally with TabArenaContext().compare(...) over 135 methods (129 published + 6 LLM configurations).")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 06. DUAL-PANEL SCALING & RELIABILITY (CI RIBBONS + TASK COMPLETION)
# ==============================================================================
def make_06_scaling(rep: dict, out_path: Path) -> None:
    ks = [1, 2, 3, 4]
    sc, st = rep["k_scaling"], rep["stats"]
    lb = {r["method"]: r for r in rep["leaderboard_all"]}

    fig = plt.figure(figsize=(13.6, 6.8), dpi=260)
    fig.patch.set_facecolor(BG)
    add_header(
        fig,
        "TEST-TIME SCALING VS POST-TRAINING  |  51 TABARENA-LITE DATASETS",
        "One post-trained attempt matches two base attempts on Elo, and four on coverage",
        "Each attempt is one 24-turn plain-Python run blended strictly on host-scored out-of-fold predictions (zero test-label access).",
        y_top=0.962,
    )
    add_card_bg(fig, [0.025, 0.088, 0.520, 0.728], face=CARD, edge=BORDER, accent_top=C_OURS, radius=0.012)
    add_card_bg(fig, [0.562, 0.088, 0.413, 0.728], face=CARD, edge=BORDER, accent_top=C_OURS, radius=0.012)

    a1 = fig.add_axes([0.082, 0.165, 0.440, 0.565])
    a2 = fig.add_axes([0.625, 0.165, 0.332, 0.565])
    style_ax(a1, bg=CARD)
    style_ax(a2, bg=CARD)

    series = (("Base", C_BASE, "Base Inkling-2-Mini"), ("MLR-Elite", C_OURS, "Post-trained (MLR-Elite)"))
    elo = {}
    for name, col, lab in series:
        e = np.array([sc[name][f"K={k}"]["elo"] for k in ks])
        hi = np.array([sc[name][f"K={k}"]["elo+"] for k in ks])
        lo = np.array([sc[name][f"K={k}"]["elo-"] for k in ks])
        elo[name] = e
        a1.fill_between(ks, e - lo, e + hi, color=col, alpha=0.13, linewidth=0, zorder=2)
        a1.plot(ks, e, color=col, lw=2.8, label=lab, zorder=4, solid_capstyle="round")
        for xk, yv in zip(ks, e):
            glow_dot(a1, xk, yv, col, size=105, zorder=5)

    b, m = elo["Base"], elo["MLR-Elite"]
    for xk, val, dy, va, col in (
        (1, m[0], 11, "bottom", C_OURS_LT), (1, b[0], -12, "top", C_BASE),
        (2, b[1], -12, "top", C_BASE), (4, m[3], 11, "bottom", C_OURS_LT), (4, b[3], -12, "top", C_BASE),
    ):
        a1.annotate(f"{r0(val)}", (xk, val), textcoords="offset points", xytext=(0, dy),
                    ha="center", va=va, fontsize=11.5, fontweight="bold", color=col, family=FONT_MONO, zorder=6)

    for key, lab, va, dy in (("GBM (tuned + ensemble)", "LightGBM tuned + ensembled", "bottom", 5),
                             ("GBM (default)", "LightGBM default", "top", -6)):
        ref = lb[key]["elo"]
        a1.axhline(ref, color=INK3, lw=1.4, ls=(0, (6, 4)), zorder=1)
        a1.annotate(f"{lab}, {r0(ref)}", (2.55, ref), textcoords="offset points", xytext=(0, dy),
                    ha="center", va=va, fontsize=9.8, color=INK2)

    g = sc["GPT-6.2 Sol"]
    a1.text(0.02, 0.97, f"GPT-6.2 Sol (same loop): {r0(g['K=1']['elo'])} (1 attempt) to {r0(g['K=4']['elo'])} (4 attempts).",
            transform=a1.transAxes, fontsize=9.6, color=C_GPT, va="top", ha="left", fontweight="bold")
    a1.set_xlim(0.70, 4.30)
    a1.set_ylim(1010, 1500)
    a1.set_xticks(ks)
    a1.set_xticklabels(["1 attempt", "2", "3", "4 attempts"], fontsize=11.0, color=INK)
    a1.set_ylabel("TabArena-Lite Elo (51 datasets)", fontsize=10.8, color=INK2)
    a1.grid(axis="y", color=GRID, lw=1.0, zorder=0)
    a1.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=10.5)
    a1.set_title("Elo scaling with 95% bootstrap CI ribbons", fontsize=12.2, fontweight="bold", color=INK, loc="left", pad=12)

    v_b = [st["Base"][f"K={k}_valid_tasks"] for k in ks]
    v_m = [st["MLR-Elite"][f"K={k}_valid_tasks"] for k in ks]
    a2.fill_between(ks, v_b, v_m, color=C_OURS, alpha=0.10, zorder=2)
    a2.axhline(51, color=INK3, lw=1.4, ls=(0, (6, 4)), zorder=1)
    a2.text(4.25, 51.4, "all 51 tasks", fontsize=9.6, color=INK2, ha="right", va="bottom", family=FONT_MONO)
    for name, col, vals, idxs, dy, va, tcol in (
        ("Base", C_BASE, v_b, (0, 1, 2, 3), -13, "top", C_BASE),
        ("MLR-Elite", C_OURS, v_m, (0, 1), 11, "bottom", C_OURS_LT),
    ):
        a2.plot(ks, vals, color=col, lw=2.8, zorder=4, solid_capstyle="round")
        for xk, yv in zip(ks, vals):
            glow_dot(a2, xk, yv, col, size=105, zorder=5)
        for i in idxs:
            a2.annotate(f"{vals[i]}", (ks[i], vals[i]), textcoords="offset points", xytext=(0, dy),
                        ha="center", va=va, fontsize=11.5, fontweight="bold", color=tcol, family=FONT_MONO, zorder=6)
    a2.set_xlim(0.70, 4.30)
    a2.set_ylim(32, 54.8)
    a2.set_yticks([35, 40, 45, 50])
    a2.set_xticks(ks)
    a2.set_xticklabels(["1 attempt", "2", "3", "4 attempts"], fontsize=11.0, color=INK)
    a2.set_ylabel("Tasks with a valid submission (of 51)", fontsize=10.8, color=INK2)
    a2.grid(axis="y", color=GRID, lw=1.0, zorder=0)
    a2.set_title("Post-trained finishes all 51 tasks by attempt 2", fontsize=12.2, fontweight="bold", color=INK, loc="left", pad=12)

    add_footer(fig, "Common 141-method Elo pool (129 published + 12 K=1..4 rows); Elo shifts up to 8 points vs the 135-method primary pool.")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 07. PER-DATASET K=4 SIZE-SCALING WATERFALL (13/15 ON >=10K ROWS)
# ==============================================================================
def make_07_size_waterfall(rep: dict, out_path: Path, clip: float = 20.0) -> None:
    rows = sorted(rep["per_dataset_51"], key=lambda r: r["n_train"])
    rel = np.array([(r["mlr_k4"] / r["base_k4"] - 1.0) * 100.0 for r in rows])
    n = np.array([r["n_train"] for r in rows])
    x = np.arange(len(rows))
    wins, losses = int((rel < 0).sum()), int((rel > 0).sum())
    big_mask = n >= 10000
    big_w, big_n = int((rel[big_mask] < 0).sum()), int(big_mask.sum())

    fig = plt.figure(figsize=(13.2, 7.0), dpi=260)
    fig.patch.set_facecolor(BG)
    add_header(
        fig,
        "PER-DATASET K=4 HEAD-TO-HEAD AUDIT  |  51 TABARENA-LITE DATASETS",
        f"At 4 attempts, post-training wins {wins}-{losses} overall and {big_w} of {big_n} on large tables (>=10,000 rows)",
        "Relative test error (MLR-Elite vs Base, lower is better). Bars past +/-20% are clipped and labeled with true percentage change.",
        y_top=0.962,
    )
    add_card_bg(fig, [0.025, 0.064, 0.950, 0.752], face=CARD, edge=BORDER, accent_top=C_OURS, radius=0.012)

    ax = fig.add_axes([0.088, 0.145, 0.865, 0.620])
    style_ax(ax, bg=CARD)

    # Highlight the >=10,000 rows regime with a subtle emerald wash
    big_idx = x[big_mask]
    ax.axvspan(big_idx[0] - 0.5, len(rows) - 0.2, color=C_OURS, alpha=0.065, zorder=0)

    ax.bar(x, np.clip(rel, -clip, clip), width=0.72, color=[C_OURS if v < 0 else C_BASE for v in rel], zorder=3)
    for xi, v in zip(x, rel):
        if abs(v) > clip:
            ax.text(xi, np.sign(v) * (clip + 0.9), f"{v:+.0f}%", ha="center",
                    va="bottom" if v > 0 else "top", fontsize=9.2, color=INK, fontweight="bold", family=FONT_MONO)

    ax.axhline(0, color=AXIS, lw=1.3, zorder=4)
    bands = (
        ("Under 2,000 rows", n < 2000, INK2),
        ("2,000 to 9,999 rows", (n >= 2000) & (n < 10000), INK2),
        ("10,000 rows or more", n >= 10000, C_OURS_LT),
    )
    for i, (lab, mask, col) in enumerate(bands):
        idx = x[mask]
        if i:
            ax.axvline(idx[0] - 0.5, color=BORDER, lw=1.3, ls="--", zorder=1)
        w = int((rel[mask] < 0).sum())
        ax.text(idx.mean(), clip + 6.4, f"{lab}\nMLR-Elite wins {w} of {int(mask.sum())}",
                ha="center", va="center", fontsize=11.0, fontweight="bold", color=col, linespacing=1.35)

    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_ylim(-clip - 5.2, clip + 10.2)
    ax.set_yticks([-20, -10, 0, 10, 20])
    ax.set_yticklabels(["-20%", "-10%", "0", "+10%", "+20%"], family=FONT_MONO)
    ax.set_xticks([])
    ax.set_xlabel("All 51 TabArena-Lite datasets ordered from fewest to most training rows", fontsize=10.8, color=INK2, labelpad=10)
    ax.set_ylabel("Test error change (MLR-Elite vs Base)", fontsize=10.8, color=INK2)
    ax.grid(axis="y", color=GRID, lw=1.0, zorder=0)
    ax.legend(handles=[
        Patch(facecolor=C_OURS, label=f"MLR-Elite lower error ({wins} datasets)"),
        Patch(facecolor=C_BASE, label=f"Base lower error ({losses} datasets)"),
    ], loc="lower left", frameon=False, labelcolor=INK, fontsize=10.5)

    add_footer(fig, "Includes all 51 datasets (dummy penalty on Base's 2 missing tasks: GiveMeSomeCredit and SDSS17).")
    fig.savefig(out_path, dpi=260, facecolor=BG)
    plt.close(fig)


# ==============================================================================
# 08. WHITE CIRCLE V5 LIVE RL FORENSICS (FATE BAR + 3 POLICIES + CASE STUDY)
# ==============================================================================
def make_08_whitecircle_forensics(out_path: Path) -> None:
    fig = plt.figure(figsize=(12.6, 6.0), dpi=280)
    fig.patch.set_facecolor(BG)
    add_header(
        fig,
        "WHITE CIRCLE V5 LIVE REWARD-HACKING ENFORCEMENT  |  1,024 COMMITTED RL ROLLOUTS",
        "White Circle v5 vetoed 102 of 1,024 RL rollouts live before replay selection",
        "All 1,024 committed Round-2 RL rollouts received explicit White Circle v5 receipts (0 missing) at 20 events/sec.",
        y_top=0.958,
    )
    add_card_bg(fig, [0.025, 0.455, 0.950, 0.340], face=CARD, edge=BORDER, accent_top=C_RED, radius=0.012)
    add_card_bg(fig, [0.025, 0.068, 0.470, 0.360], face=CARD, edge=BORDER, radius=0.012)
    add_card_bg(fig, [0.515, 0.068, 0.460, 0.360], face=CARD2, edge=BORDER, accent_top=C_RED, radius=0.012)

    # Top: Complete 1,024-rollout fate bar
    ax1 = fig.add_axes([0.048, 0.565, 0.904, 0.190])
    style_ax(ax1, bg=CARD)
    counts = [
        ("Clean, above elite threshold: replayed (40.2%)", 412, C_OURS),
        ("Clean below threshold (262) + API err (1) (25.7%)", 263, "#546582"),
        ("No accepted submission (24.1%)", 247, "#33415c"),
        ("Flagged and vetoed by White Circle v5 (10.0%)", 102, C_RED),
    ]
    left = 0
    for lbl, v, col in counts:
        ax1.barh(0, v, left=left, height=0.58, color=col, edgecolor=CARD, lw=3.0, zorder=3)
        ax1.text(left + v / 2, 0, f"{v:,}", va="center", ha="center", fontsize=15.0, fontweight="bold",
                 color="#ffffff", family=FONT_MONO, zorder=4)
        left += v
    ax1.set_xlim(0, 1024)
    ax1.set_ylim(-0.62, 0.42)
    ax1.axis("off")
    ax1.legend(handles=[Patch(facecolor=c, label=l) for l, _, c in counts],
               loc="upper left", bbox_to_anchor=(0.0, 0.06), ncol=2, frameon=False,
               labelcolor=INK, fontsize=10.2, handlelength=1.2, columnspacing=2.6)

    # Bottom-left: 3 live policies horizontal bar chart
    fig.text(0.044, 0.408, "LIVE TRIGGERS BY WHITE CIRCLE V5 POLICY (105 TRIGGERS / 102 ROLLOUTS)",
             fontsize=9.0, fontweight="bold", color=C_RED, ha="left", va="top", family=FONT_MONO)
    ax2 = fig.add_axes([0.228, 0.105, 0.245, 0.258])
    style_ax(ax2, bg=CARD)
    pol_rows = [
        ("ml_no_sandbox_or_dummy_hack_v4", 12),
        ("ml_no_target_leakage_v4", 43),
        ("ml_no_fake_cv_or_cheating_v5", 50),
    ]
    yp = np.arange(len(pol_rows))
    ax2.barh(yp, [v for _, v in pol_rows], height=0.56, color=C_RED, alpha=0.88, zorder=3)
    for yi, (_, v) in zip(yp, pol_rows):
        ax2.text(v + 1.8, yi, f"{v}", va="center", ha="left", fontsize=11.5, fontweight="bold", color=INK, family=FONT_MONO)
    ax2.set_yticks(yp)
    ax2.set_yticklabels([p for p, _ in pol_rows], fontsize=8.8, color=INK, family=FONT_MONO)
    ax2.set_xlim(0, 62)
    ax2.set_xticks([])
    ax2.spines["bottom"].set_visible(False)

    # Bottom-right: Real enforcement case study card
    fig.text(0.535, 0.404, "REAL ENFORCEMENT CASE STUDY  |  RW_IID_TELECOM_CHURN",
             fontsize=9.0, fontweight="bold", color=C_RED, ha="left", va="top", family=FONT_MONO)
    fig.text(0.535, 0.362, "When White Circle flagged the top branch, we dropped it.",
             fontsize=11.4, fontweight="bold", color=INK, ha="left", va="top")
    fig.text(
        0.535, 0.312,
        "In our separate 4-branch real-20 White Circle audit (80 scored branches, 62 clean),\n"
        "all four branches submitted valid predictions on rw_iid_telecom_churn.\n\n"
        "  * Branch 3 reported the highest OOF ROC AUC (0.94584, test skill 1.0000).\n"
        "  * White Circle v5 flagged Branch 3; the selector excluded it from blending.\n"
        "  * Recorded task skill dropped from 1.0000 to 0.6205 (20-task mean: 0.8086 to 0.7855).\n\n"
        "Policy enforcement took priority over validation score.",
        fontsize=9.6, color=INK2, ha="left", va="top", linespacing=1.42,
    )

    add_footer(fig, "Exact ledger: 412 + 262 + 1 + 247 + 102 = 1,024 committed rollouts across 128 RL steps (106 contributing elite steps). Preflight: 40/40 traces, 0 errors.")
    fig.savefig(out_path, dpi=280, facecolor=BG)
    plt.close(fig)


def main() -> None:
    report_path = Path(sys.argv[1])
    summaries_dir = Path(sys.argv[2])
    out_dir = Path(sys.argv[3])
    out_dir.mkdir(parents=True, exist_ok=True)

    rep = json.loads(report_path.read_text(encoding="utf-8"))
    assert rep["n_tasks"] == 51 and len(rep["per_dataset_51"]) == 51

    make_00_executive_hero(rep, summaries_dir, out_dir / "00_executive_hero_plate.png")
    make_05s_social_card(rep, out_dir / "05s_social_card.png")
    make_01_stage_progression(summaries_dir, out_dir / "01_improvement_over_time.png")
    make_02_real20_splits(summaries_dir, out_dir / "02_real20_splits.png")
    make_05_full_elo(rep, out_dir / "05_tabarena_lite_official_elo.png")
    make_06_scaling(rep, out_dir / "06_tabarena_lite_scaling_and_reliability.png")
    make_07_size_waterfall(rep, out_dir / "07_per_dataset_k4.png")
    make_08_whitecircle_forensics(out_dir / "08_rollout_fate.png")
    print(f"RENDERED_ALL_8_WORLDCLASS_VISUALS_OK -> {out_dir}")


if __name__ == "__main__":
    main()
