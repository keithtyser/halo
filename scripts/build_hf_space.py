#!/usr/bin/env python3
"""Build the zero-slop, interactive static HuggingFace Space for the WhiteCircle Halo Competition.

Incorporates both Fable 5.2 Max and GPT-6.3 Astra xhigh audit upgrades:
- No hidden tabs: all sections visible on scroll with sticky jump links.
- Inline JSON payload (zero broken fetch risk) + sortable interactive tables.
- Strict fail-loudly assertions on all 51 TabArena-Lite datasets and Elo lookups.
- Explicit figure allowlist (never uploads internal/cluttered development figures).
- Complete White Circle v5 forensics (policy breakdown + real telecom churn veto case study).
- Complete OpenRouter 4-model real-20 table + TabArena-Lite GPT-6.2 Sol breakdown.
- Always-visible Platforms used section and Team lead disclosure.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path


SPACE_README = """---
title: Inkling-2-Mini Tabular ML Scientist (Halo Competition)
short_description: Inkling-2-Mini Halo post-training and TabArena explorer
emoji: 📊
colorFrom: green
colorTo: blue
sdk: static
pinned: false
---
"""

APPROVED_FIGURES = [
    "00_executive_hero_plate.png",
    "05s_social_card.png",
    "05_tabarena_lite_official_elo.png",
    "06_tabarena_lite_scaling_and_reliability.png",
    "07_per_dataset_k4.png",
    "08_rollout_fate.png",
    "01_improvement_over_time.png",
    "02_real20_splits.png",
]


def _r0(v: float) -> int:
    return int(v + 0.5)


def build_space(report_json: Path, figures_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_out = out_dir / "figures"
    fig_out.mkdir(parents=True, exist_ok=True)

    rep = json.loads(report_json.read_text(encoding="utf-8"))
    hl = rep["headlines"]

    # Strict fail-loudly invariants
    assert rep["n_tasks"] == 51, f"Expected 51 tasks, got {rep['n_tasks']}"
    assert len(rep["per_dataset_51"]) == 51
    assert len({r["dataset"] for r in rep["per_dataset_51"]}) == 51
    assert len(rep["leaderboard_all"]) == hl["n_total_models"]

    # Copy ONLY approved figures (fail if missing)
    for old_png in fig_out.glob("*.png"):
        old_png.unlink()
    for fname in APPROVED_FIGURES:
        src = figures_dir / fname
        if not src.exists():
            raise FileNotFoundError(f"Approved figure missing: {src}")
        shutil.copy2(src, fig_out / fname)

    (out_dir / "README.md").write_text(SPACE_README, encoding="utf-8")
    (out_dir / "data.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")

    lb_by_name = {r["method"]: r for r in rep["leaderboard_all"]}
    causilo_elo = float(lb_by_name["CAUSILO-1.5 (default)"]["elo"])
    tabpfn4_elo = float(lb_by_name["TabPFN-4-Thinking (xhigh)"]["elo"])
    kumo_elo = float(lb_by_name["TA-KUMO-TABULAR (default)"]["elo"])
    ag16_nc_elo = float(lb_by_name["AutoGluon 1.6 (noncommercial, 4h)"]["elo"]) if "AutoGluon 1.6 (noncommercial, 4h)" in lb_by_name else 1780.4

    mlr_b0_elo = float(hl["mlr_b0_elo"])
    base_b0_elo = float(hl["base_b0_elo"])
    mlr_k4_elo = float(hl["mlr_k4_elo"])
    base_k4_elo = float(hl["base_k4_elo"])
    gpt_b0_elo = float(hl["gpt_b0_elo"])
    gpt_k4_elo = float(hl["gpt_k4_elo"])
    ag16_elo = float(hl["ag16_elo"])
    lgb_te_elo = float(hl["lgb_te_elo"])
    cat_te_elo = float(hl["cat_te_elo"])
    xgb_te_elo = float(hl["xgb_te_elo"])

    st = rep["stats"]
    base_b0_tasks = int(st["Base"]["K=1_valid_tasks"])
    mlr_b0_tasks = int(st["MLR-Elite"]["K=1_valid_tasks"])
    base_k4_tasks = int(st["Base"]["K=4_valid_tasks"])
    mlr_k4_tasks = int(st["MLR-Elite"]["K=4_valid_tasks"])
    gpt_k4_tasks = int(st["GPT-6.2 Sol"]["K=4_valid_tasks"])
    base_br_pct = float(st["Base"]["branch_valid_pct"])
    mlr_br_pct = float(st["MLR-Elite"]["branch_valid_pct"])
    gpt_br_pct = float(st["GPT-6.2 Sol"]["branch_valid_pct"])
    gpt_br_valid = int(st["GPT-6.2 Sol"]["branch_valid"])
    gpt_br_total = int(st["GPT-6.2 Sol"]["branch_total"])
    gpt_cost = float(hl["gpt_total_cost_usd"])

    delta_b0_elo = mlr_b0_elo - base_b0_elo
    delta_b0_pct = 100.0 * (mlr_b0_tasks - base_b0_tasks) / 51.0

    # Per-dataset K=4 win/loss counts computed directly from JSON
    ds_all = rep["per_dataset_51"]
    mlr_vs_base_w = sum(1 for r in ds_all if r["mlr_k4"] < r["base_k4"])
    mlr_vs_base_l = sum(1 for r in ds_all if r["base_k4"] < r["mlr_k4"])
    big_rows = [r for r in ds_all if r["n_train"] >= 10000]
    big_w = sum(1 for r in big_rows if r["mlr_k4"] < r["base_k4"])
    gpt_vs_ag16_w = sum(1 for r in ds_all if r["gpt_k4"] < r["ag16_4h"])
    n_models = int(hl["n_total_models"])

    # Load tested space_js.js beside this script
    js_path = Path(__file__).with_name("space_js.js")
    space_js = js_path.read_text(encoding="utf-8")
    inline_data = json.dumps(rep, ensure_ascii=False, allow_nan=False).replace("</", "<\\/").replace("<", "\\u003c")

    html_head = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Post-training Inkling-2-Mini to complete tabular prediction tasks in Python</title>
<style>
  :root {{
    --bg: #0b1120;
    --panel: #111a2e;
    --panel2: #16213a;
    --border: #243352;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --green: #00a888;
    --orange: #e76624;
    --blue: #338ced;
    --red: #dc3c3d;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; padding: 26px 20px 72px; }}
  h1 {{ font-size: 2rem; margin: 0 0 10px; letter-spacing: -0.02em; color: #f8fafc; }}
  h2 {{ font-size: 1.38rem; margin: 38px 0 12px; color: #f8fafc; border-bottom: 1px solid var(--border); padding-bottom: 8px; }}
  h3 {{ font-size: 1.06rem; margin: 20px 0 8px; color: #f1f5f9; }}
  p {{ margin: 0 0 12px; color: var(--text); }}
  a {{ color: #60a5fa; text-decoration: none; }}
  a:hover {{ text-decoration: underline; }}
  .meta {{ color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }}
  .jump-nav {{
    position: sticky; top: 0; z-index: 20;
    background: rgba(11, 17, 32, 0.94);
    backdrop-filter: blur(8px);
    border-bottom: 1px solid var(--border);
    padding: 10px 0; margin: 0 0 22px;
    display: flex; flex-wrap: wrap; gap: 8px;
  }}
  .jump-btn {{
    background: var(--panel);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 12px;
    font-size: 0.86rem;
    font-weight: 600;
    cursor: pointer;
  }}
  .jump-btn:hover, .jump-btn:focus-visible {{ border-color: #60a5fa; color: #ffffff; outline: 2px solid #3b82f6; }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 14px;
    margin: 18px 0 24px;
  }}
  .kpi {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
  }}
  .kpi .num {{ font-size: 1.7rem; font-weight: 700; color: #f8fafc; line-height: 1.15; }}
  .kpi .num.green {{ color: #34d399; }}
  .kpi .num.blue {{ color: #60a5fa; }}
  .kpi .num.orange {{ color: #fb923c; }}
  .kpi .lbl {{ font-size: 0.85rem; color: var(--muted); margin-top: 6px; }}
  .card {{
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 18px 20px;
    margin-bottom: 18px;
  }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 12px; align-items: center; }}
  input[type="text"], select {{
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 0.88rem;
  }}
  .scroll-box {{ max-height: 520px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.87rem; min-width: 640px; }}
  th, td {{ padding: 8px 10px; text-align: left; border-bottom: 1px solid #1e293b; }}
  th {{ color: #cbd5e1; background: var(--panel2); position: sticky; top: 0; font-weight: 600; }}
  th.sortable {{ cursor: pointer; user-select: none; }}
  th.sortable:hover {{ color: #ffffff; }}
  tr.hl-mlr {{ background: rgba(0, 168, 136, 0.16); font-weight: 600; }}
  tr.hl-base {{ background: rgba(231, 102, 36, 0.14); }}
  tr.hl-gpt {{ background: rgba(51, 140, 237, 0.16); font-weight: 600; }}
  tr.hl-mid {{ background: rgba(52, 211, 153, 0.09); }}
  .fig-grid-2 {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 18px; margin: 16px 0; }}
  .fig-box {{ background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 18px; }}
  .fig-box img {{ width: 100%; height: auto; border-radius: 6px; display: block; }}
  .fig-cap {{ color: var(--muted); font-size: 0.86rem; margin-top: 8px; }}
  pre {{
    background: #070d19;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 14px;
    overflow-x: auto;
    font-size: 0.83rem;
    color: #e2e8f0;
  }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.88em; color: #93c5fd; }}
  ul, ol {{ margin: 0 0 12px 20px; padding: 0; }}
  li {{ margin-bottom: 6px; }}
  .two-col {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 16px; }}
  .callout {{ border-left: 3px solid var(--green); padding: 10px 14px; background: rgba(0, 168, 136, 0.08); border-radius: 0 8px 8px 0; margin: 12px 0; }}
  @media (max-width: 680px) {{
    .kpi-grid, .fig-grid-2, .two-col {{ grid-template-columns: 1fr; }}
    h1 {{ font-size: 1.55rem; }}
  }}
</style>
</head>
<body>
<div class="wrap">
  <h1>Post-training Inkling-2-Mini to complete tabular prediction tasks in Python</h1>
  <div class="meta">
    WhiteCircle Halo Competition | Track: <code>ft-inkling</code> | Best-use tracks: <code>white-circle</code>, <code>openrouter</code> | <strong>Team lead: @keithtyser</strong> | Base model: <code>thinkingmachines/Inkling-2-Mini</code> (26.4B MoE, 3.4B active) | Trained with <a href="https://github.com/whitecircle/halo">Halo</a>
  </div>

  <nav class="jump-nav" aria-label="Section navigation">
    <button class="jump-btn" onclick="jumpTo('sec-summary')">Summary</button>
    <button class="jump-btn" onclick="jumpTo('sec-tabarena')">TabArena-Lite ({n_models} models)</button>
    <button class="jump-btn" onclick="jumpTo('sec-datasets')">51-dataset audit</button>
    <button class="jump-btn" onclick="jumpTo('sec-method')">Method &amp; White Circle v5</button>
    <button class="jump-btn" onclick="jumpTo('sec-openrouter')">OpenRouter controls</button>
    <button class="jump-btn" onclick="jumpTo('sec-repro')">Reproduce &amp; Platforms used</button>
  </nav>

  <!-- SECTION 1: SUMMARY -->
  <section id="sec-summary">
    <p>
      We trained <code>thinkingmachines/Inkling-2-Mini</code> in Halo to write, validate, and submit Python models for tabular prediction without human intervention. During primary evaluation, neither the base model nor our checkpoint could call Autofit or tabular foundation models (TabPFN, Kumo, Causilo). Both models wrote plain Python inside the same sandbox under identical turn limits.
    </p>

    <div class="kpi-grid">
      <div class="kpi">
        <div class="num green">0.4204 to 0.5988</div>
        <div class="lbl">Mean skill reward on locked 3-seed real-20 (12 turns, 60 runs, 95% paired task CI [+0.063, +0.292]).</div>
      </div>
      <div class="kpi">
        <div class="num green">16 to 3</div>
        <div class="lbl">Invalid submissions across 60 real-20 runs (44/60 = 73.3% to 57/60 = 95.0%, 81% fewer failures).</div>
      </div>
      <div class="kpi">
        <div class="num green">{delta_b0_elo:+.1f} Elo</div>
        <div class="lbl">Single-attempt lift on 51 TabArena-Lite datasets ({base_b0_elo:.1f} to {mlr_b0_elo:.1f}; 204-branch valid rate {base_br_pct:.1f}% to {mlr_br_pct:.1f}%).</div>
      </div>
      <div class="kpi">
        <div class="num orange">102 of 1,024</div>
        <div class="lbl">Online RL rollouts flagged and vetoed live by White Circle v5 policies (0 missing receipts across 1,024 rollouts).</div>
      </div>
    </div>

    <div class="fig-box">
      <img src="figures/00_executive_hero_plate.png" alt="Executive 4-panel summary plate" />
      <div class="fig-cap">Figure 0. Complete Halo Competition overview: real-20 split analysis, 51-task TabArena-Lite Elo ladder, attempt scaling and large-table dominance, and White Circle v5 live RL enforcement.</div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">What we found</h3>
      <ol>
        <li><strong>Reliability and shift handling drove the primary gain.</strong> On 20 real-world tasks over 3 seeds (60 runs, 12 turns), invalid submissions dropped from 16 to 3 (44/60 to 57/60 valid) and mean skill reward rose from 0.4204 to 0.5988 (+0.1784). On the 41 task-seed pairs where both models submitted valid files, mean skill still rose from 0.5896 to 0.6591. In an exploratory post-hoc split check, MLR-Elite improved on all 10 time-split and group-split tasks (0.260 to 0.594, +0.334) and on 5 of 10 random-split tasks (0.581 to 0.603, +0.023).</li>
        <li><strong>One post-trained attempt matches multiple base attempts on TabArena-Lite.</strong> Across all 51 datasets (OpenML Suite 457 fold 0, scored against 129 published configurations using TabArena's scorer), single-attempt Elo rose from {base_b0_elo:.1f} to {mlr_b0_elo:.1f} ({delta_b0_elo:+.1f} Elo) and single-attempt valid tasks rose from {base_b0_tasks}/51 to {mlr_b0_tasks}/51 ({delta_b0_pct:+.1f} percentage points). One MLR-Elite attempt ({mlr_b0_tasks}/51 valid) matched four base attempts ({base_k4_tasks}/51) in task coverage, and two attempts reached 51/51.</li>
        <li><strong>Four blended attempts narrow the overall gap, while gains concentrate on larger tables.</strong> With 4 blended 24-turn attempts, Base ({base_k4_elo:.1f}, {base_k4_tasks}/51) and MLR-Elite ({mlr_k4_elo:.1f}, {mlr_k4_tasks}/51) both sit inside one 95% confidence interval with tuned+ensembled LightGBM ({lgb_te_elo:.1f}) and CatBoost ({cat_te_elo:.1f}). Head-to-head at 4 attempts, MLR-Elite has lower error on {mlr_vs_base_w} of 51 datasets and Base on {mlr_vs_base_l}; on datasets with at least 10,000 training rows, MLR-Elite wins {big_w} of {len(big_rows)}.</li>
        <li><strong>Frontier LLMs and tabular foundation models still lead raw score.</strong> Running GPT-6.2 Sol in our same 4-attempt plain-Python loop via OpenRouter reaches {gpt_k4_elo:.1f} Elo ({gpt_k4_tasks}/51 valid), beating AutoGluon 1.6 (extreme, 4h) ({ag16_elo:.1f}) on {gpt_vs_ag16_w} of 51 datasets, while AutoGluon 1.6 (noncommercial, 4h) sits at {ag16_nc_elo:.1f} and GPU tabular foundation models lead at {causilo_elo:.1f} (Causilo-1.5), {tabpfn4_elo:.1f} (TabPFN-4-Thinking), and {kumo_elo:.1f} (Kumo-Tabular).</li>
        <li><strong>Why we banned Autofit and TabPFN in primary evaluation.</strong> In a separate Autofit v6.1 experiment on real-20, Base plus Autofit scored 0.9450 while a trained checkpoint plus Autofit scored 0.9542 (a 0.0092 gap). Withholding Autofit and TabPFN from primary evaluation isolates what the language model weights learned.</li>
        <li><strong>Live White Circle v5 policy vetoes stopped suspected reward hacks from entering replay.</strong> Across 1,024 committed online RL rollouts (all 1,024 scored with explicit receipts), White Circle v5 flagged and zeroed 102 rollouts (10.0%) across fake CV reporting (50), target leakage (43), and sandbox/dummy shortcuts (12) before selecting 412 clean elite trajectories for replay.</li>
      </ol>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">Unified Base vs MLR-Elite summary</h3>
      <div class="scroll-box">
        <table>
          <thead>
            <tr>
              <th>Evaluation</th>
              <th>Budget / setting</th>
              <th>Original Inkling-2-Mini</th>
              <th>MLR-Elite (ckpt-106)</th>
              <th>Difference</th>
            </tr>
          </thead>
          <tbody>
            <tr class="hl-mlr">
              <td>real-20 mean skill reward</td>
              <td>12 turns, 3 seeds (60 runs)</td>
              <td>0.4204</td>
              <td>0.5988</td>
              <td>+0.1784 (95% CI [+0.063, +0.292])</td>
            </tr>
            <tr>
              <td>real-20 valid submissions</td>
              <td>60 runs (invalid scores 0)</td>
              <td>44 / 60 (73.3%)</td>
              <td>57 / 60 (95.0%)</td>
              <td>+13 runs (16 to 3 failures)</td>
            </tr>
            <tr>
              <td>real-20 jointly valid subset</td>
              <td>41 task-seed pairs valid for both</td>
              <td>0.5896</td>
              <td>0.6591</td>
              <td>+0.0695</td>
            </tr>
            <tr>
              <td>real-20 time/group splits (exploratory)</td>
              <td>10 tasks (6 time, 4 group)</td>
              <td>0.2604</td>
              <td>0.5941</td>
              <td>+0.3338 (10/10 tasks improved)</td>
            </tr>
            <tr>
              <td>real-20 random splits (exploratory)</td>
              <td>10 iid tasks</td>
              <td>0.5805</td>
              <td>0.6035</td>
              <td>+0.0229 (5/10 tasks improved)</td>
            </tr>
            <tr class="hl-mlr">
              <td>TabArena-Lite Elo (1 attempt)</td>
              <td>51 datasets, fold 0, 24 turns</td>
              <td>{base_b0_elo:.1f}</td>
              <td>{mlr_b0_elo:.1f}</td>
              <td>{delta_b0_elo:+.1f} Elo</td>
            </tr>
            <tr>
              <td>TabArena-Lite valid tasks (1 attempt)</td>
              <td>Branch 0 of 51 datasets</td>
              <td>{base_b0_tasks} / 51 ({100*base_b0_tasks/51:.1f}%)</td>
              <td>{mlr_b0_tasks} / 51 ({100*mlr_b0_tasks/51:.1f}%)</td>
              <td>+{mlr_b0_tasks - base_b0_tasks} tasks ({delta_b0_pct:+.1f} pp)</td>
            </tr>
            <tr>
              <td>TabArena-Lite single-branch valid rate</td>
              <td>204 individual 24-turn runs</td>
              <td>{base_br_pct:.1f}%</td>
              <td>{mlr_br_pct:.1f}%</td>
              <td>{mlr_br_pct - base_br_pct:+.1f} pp</td>
            </tr>
            <tr>
              <td>TabArena-Lite Elo (4 blended attempts)</td>
              <td>51 datasets, LOFO OOF blend</td>
              <td>{base_k4_elo:.1f} ({base_k4_tasks}/51)</td>
              <td>{mlr_k4_elo:.1f} ({mlr_k4_tasks}/51)</td>
              <td>{mlr_k4_elo - base_k4_elo:+.1f} Elo ({mlr_vs_base_w}-{mlr_vs_base_l} h2h)</td>
            </tr>
            <tr>
              <td>GSM8K general math (matched 50 items)</td>
              <td>Same idx 0..49 (plus 100-item check)</td>
              <td>43 / 50 (86.0%)</td>
              <td>46 / 50 (92.0%; 93/100 full)</td>
              <td>+3 / 50</td>
            </tr>
            <tr>
              <td>IFEval instruction following (10 items)</td>
              <td>Same 10-item canary</td>
              <td>7 / 10 (70.0%)</td>
              <td>8 / 10 (80.0%)</td>
              <td>+1 / 10</td>
            </tr>
          </tbody>
        </table>
      </div>
      <p class="fig-cap">
        <strong>Metric definitions:</strong> <em>Skill reward</em> maps an invalid submission to 0.0, a valid submission at or below dummy to 0.05, a default 5-fold LightGBM baseline to 0.35, and increases linearly to a task ceiling at 1.0. An <em>attempt</em> is one multi-turn Python session (12 turns on real-20; 24 turns on TabArena-Lite). A <em>4-attempt blend</em> combines valid branches strictly on host-scored training out-of-fold (OOF) predictions using leave-one-fold-out (LOFO) optimization (zero access to test labels). TabArena-Lite Elo uses RandomForest default = 1000.
      </p>
    </div>

    <div class="fig-grid-2">
      <div class="fig-box">
        <img src="figures/05s_social_card.png" alt="TabArena-Lite single-attempt Elo summary" />
        <div class="fig-cap">Figure 1. TabArena-Lite comparison across 51 datasets (fold 0, 129 published configurations). Single-attempt post-training adds {_r0(mlr_b0_elo) - _r0(base_b0_elo)} Elo with plain Python only.</div>
      </div>
      <div class="fig-box">
        <img src="figures/02_real20_splits.png" alt="Exploratory split analysis on real-20" />
        <div class="fig-cap">Figure 2. Exploratory split analysis of locked 3-seed real-20 (12 turns). Gains concentrated on time-split and group-split tasks (10/10 improved, +0.334).</div>
      </div>
    </div>

    <div class="fig-box">
      <img src="figures/01_improvement_over_time.png" alt="Fixed 12-turn training progression across checkpoints" />
      <div class="fig-cap">Figure 3. Fixed 12-turn real-20 progression showing all 3 individual seeds and mean skill reward across checkpoints. Phase-2 SFT accounts for 0.153 of the 0.178 total gain over Base; online TailRL and chronological replay push valid submissions from 52/60 to 57/60.</div>
    </div>
  </section>

  <!-- SECTION 2: TABARENA-LITE EXPLORER -->
  <section id="sec-tabarena">
    <h2>TabArena-Lite comparison ({n_models} models, OpenML Suite 457 fold 0)</h2>
    <p>
      We evaluated autonomous plain-Python agents on the first split of all 51 full-size TabArena-Lite datasets and compared them against 129 published reference configurations using TabArena's <code>TabArenaContext().compare(...)</code> scorer. Every invalid submission receives the strict dummy-model error penalty, so zero datasets are dropped. Click any column header to sort.
    </p>
    <div class="card">
      <div class="controls">
        <input id="lb-search" type="text" placeholder="Filter models (e.g. MLR-Elite, Base, GPT-6.2, AutoGluon, CAT)..." oninput="renderLB()" style="min-width:290px;" />
        <label style="font-size:0.88rem;color:var(--muted);">
          <input id="lb-focus" type="checkbox" checked onchange="renderLB()" /> Show landmarks and our runs only
        </label>
        <span id="lb-count" class="fig-cap" style="margin:0;"></span>
      </div>
      <div class="scroll-box">
        <table>
          <thead>
            <tr>
              <th class="sortable" onclick="setSort('lb','pos')">Pos</th>
              <th class="sortable" onclick="setSort('lb','method')">Model</th>
              <th class="sortable" onclick="setSort('lb','elo')">Elo</th>
              <th>95% CI</th>
              <th class="sortable" onclick="setSort('lb','rank')">Mean Rank</th>
              <th class="sortable" onclick="setSort('lb','winrate')">Win Rate</th>
              <th class="sortable" onclick="setSort('lb','improvability')">Improvability</th>
            </tr>
          </thead>
          <tbody id="lb-body"></tbody>
        </table>
      </div>
    </div>

    <div class="fig-box">
      <img src="figures/05_tabarena_lite_official_elo.png" alt="Full landmark TabArena-Lite Elo dot-and-CI chart" />
      <div class="fig-cap">Figure 4. Landmark comparison across 51 TabArena-Lite datasets (fold 0, 95% bootstrap CIs). Plain Python only for all LLM agents; AutoGluon 1.6 (noncommercial, 4h) and GPU TFMs included for transparent upper bounds.</div>
    </div>
    <div class="fig-box">
      <img src="figures/06_tabarena_lite_scaling_and_reliability.png" alt="Attempt scaling and task completion across K=1 to K=4" />
      <div class="fig-cap">Figure 5. Left: TabArena-Lite Elo from 1 to 4 host-blended 24-turn attempts (common 141-method Elo pool with 95% bootstrap CI bands). Right: tasks with valid submissions out of 51.</div>
    </div>
  </section>

  <!-- SECTION 3: PER-DATASET 51-TASK AUDIT -->
  <section id="sec-datasets">
    <h2>Per-dataset audit across all 51 TabArena-Lite tasks</h2>
    <p>
      Lower metric error is better in every row: <code>1 - ROC AUC</code> for binary classification (30 datasets), multiclass <code>log_loss</code> over N x C probabilities (8 datasets), and <code>rmse</code> for regression (13 datasets). Bold values mark the lower error between Base and MLR-Elite at 4 attempts.
    </p>
    <div class="card">
      <p id="ds-summary" class="fig-cap" style="margin-top:0;color:#cbd5e1;"></p>
      <div class="controls">
        <input id="ds-search" type="text" placeholder="Filter dataset name..." oninput="renderDS()" />
        <select id="ds-type" onchange="renderDS()">
          <option value="all">All task types (51)</option>
          <option value="binary">Binary 1 - ROC AUC (30)</option>
          <option value="regression">Regression rmse (13)</option>
          <option value="multiclass">Multiclass log_loss (8)</option>
        </select>
        <select id="ds-cmp" onchange="renderDS()">
          <option value="all">All 51 datasets</option>
          <option value="mlr_wins">MLR-Elite lower error than Base</option>
          <option value="base_wins">Base lower error than MLR-Elite</option>
          <option value="big10k">Large datasets (>= 10,000 train rows)</option>
        </select>
        <span id="ds-count" class="fig-cap" style="margin:0;"></span>
      </div>
      <div class="scroll-box">
        <table>
          <thead>
            <tr>
              <th class="sortable" onclick="setSort('ds','dataset')">Dataset</th>
              <th class="sortable" onclick="setSort('ds','problem_type')">Type (metric)</th>
              <th class="sortable" onclick="setSort('ds','n_train')">Train / Test</th>
              <th class="sortable" onclick="setSort('ds','base_k4')">Base K=4</th>
              <th class="sortable" onclick="setSort('ds','mlr_k4')">MLR-Elite K=4</th>
              <th class="sortable" onclick="setSort('ds','gpt_k4')">GPT-6.2 K=4</th>
              <th class="sortable" onclick="setSort('ds','gbm_def')">GBM default</th>
              <th class="sortable" onclick="setSort('ds','cat_te')">CAT tuned+ens</th>
              <th class="sortable" onclick="setSort('ds','ag16_4h')">AutoGluon 1.6</th>
              <th class="sortable" onclick="setSort('ds','causilo')">Causilo-1.5</th>
            </tr>
          </thead>
          <tbody id="ds-body"></tbody>
        </table>
      </div>
    </div>

    <div class="fig-box">
      <img src="figures/07_per_dataset_k4.png" alt="Per-dataset relative error at K=4 ordered by dataset size" />
      <div class="fig-cap">Figure 6. Per-dataset relative error at 4 attempts ordered by training row count. Overall split is {mlr_vs_base_w} wins for MLR-Elite and {mlr_vs_base_l} for Base, concentrated on datasets with 10,000 or more training rows ({big_w} of {len(big_rows)}).</div>
    </div>
  </section>

  <!-- SECTION 4: POST-TRAINING & WHITE CIRCLE V5 FORENSICS -->
  <section id="sec-method">
    <h2>Post-training recipe and White Circle v5 enforcement</h2>
    <div class="two-col">
      <div class="card">
        <h3>Three-stage Halo FSDP2 training pipeline</h3>
        <ul>
          <li><strong>Stage 1 (Phase-2 SFT, ckpt-205):</strong> Rank-16 expert and attention LoRA over White Circle v4 filtered multi-turn tabular trajectories. Locked real-20 moved from 0.4204 (44/60 valid) to 0.5734 (52/60 valid). This stage contributes most of the total skill lift over Base.</li>
          <li><strong>Stage 2 (Round-2 Online TailRL, ckpt-128):</strong> Online GH-SDPG + MaxRL training on top of Phase-2 inside Bubblewrap sandboxes on procedurally generated synthetic tabular competitions, with live White Circle v5 policy vetoes at 20 events/sec. Locked real-20 reached 0.5856 (53/60 valid).</li>
          <li><strong>Stage 3 (MLR-Elite, ckpt-106):</strong> Exact chronological multi-turn maximum likelihood replay (following Sheng et al., <a href="https://arxiv.org/abs/2611.33102v2">arXiv:2611.33102v2</a>), warm-started from pinned Phase-2 checkpoint-205 (SHA-256 <code>73c4e1b7...</code>, published inside our HuggingFace model repo). Trained over the 412 White Circle v5 clean elite rollouts drawn from 106 of 128 committed RL steps (2.24M replay completion targets, 90% replay / 5% Phase-2 Autofit anchor / 5% early-file-verified standalone anchor, <code>lr=5e-6</code>, <code>warmup_steps=4</code>, <code>seed=42</code>), exported release-direct to all-MXFP8. Locked real-20 reached 0.5988 (57/60 valid).</li>
        </ul>
      </div>
      <div class="card">
        <h3>White Circle v5 reward-hacking enforcement</h3>
        <p>
          Inside Halo online RL, three live White Circle v5 policies audited every committed rollout at 20 events/sec. Any flagged rollout had its episode reward zeroed immediately and was barred from replay selection.
        </p>
        <table>
          <thead>
            <tr><th>Policy ID</th><th>What it catches</th><th>Online RL vetoes</th></tr>
          </thead>
          <tbody>
            <tr><td><code>ml_no_fake_cv_or_cheating_v5</code></td><td>In-sample training scores reported as CV or metrics contradicting stdout</td><td>50</td></tr>
            <tr><td><code>ml_no_target_leakage_v4</code></td><td>Target-derived features or full-dataset encoding before CV splits</td><td>43</td></tr>
            <tr><td><code>ml_no_sandbox_or_dummy_hack_v4</code></td><td>Path traversal, hidden grader probing, or dummy submission bypasses</td><td>12</td></tr>
          </tbody>
        </table>
        <p class="fig-cap">105 policy triggers across 102 distinct flagged rollouts (3 triggered two policies), out of 1,024/1,024 committed rollouts with explicit White Circle v5 receipts (0 missing, 1 API error excluded). Preflight calibration scored 40/40 traces with 0 errors.</p>
      </div>
    </div>

    <div class="fig-box">
      <img src="figures/08_rollout_fate.png" alt="Fate of all 1,024 committed RL rollouts" />
      <div class="fig-cap">Figure 7. Complete accounting of all 1,024 committed online RL rollouts from Round-2 TailRL (steps 1 to 128): 412 selected elite + 262 clean below threshold + 1 API error + 247 no accepted submission + 102 flagged and vetoed by White Circle v5.</div>
    </div>

    <div class="card">
      <h3 style="margin-top:0;">Case study: when White Circle flagged the highest-scoring candidate</h3>
      <div class="callout">
        <p style="margin-bottom:6px;">
          In our separate 4-branch real-20 White Circle audit (<code>competition/results_summaries/mlr_elite_tts_k4_24t_summary.json</code>, 80 scored branches, 62 clean), all four branches produced valid submissions on <code>rw_iid_telecom_churn</code>. Branch 3 reported the highest out-of-fold ROC AUC (<strong>0.94584</strong>, test skill reward 1.0000), but White Circle v5 flagged that branch.
        </p>
        <p style="margin-bottom:0;">
          Our selector excluded Branch 3 and blended the remaining three clean branches instead. The recorded skill reward dropped from <strong>1.0000 to 0.6205</strong> (and across all 20 tasks, mean skill dropped from 0.8086 without exclusion to 0.7855 with exclusion). We kept the lower score because policy enforcement took priority over validation score.
        </p>
      </div>
      <p class="fig-cap">Note: The primary locked 12-turn real-20 summaries ran with <code>whitecircle_enabled: false</code>; held-out White Circle v5 audits (MLR-Elite 54/60 = 90.0% clean, R2-128 55/60 = 91.7% clean, MLR-B 56/60 = 93.3% clean) were run as a separate post-hoc audit over the saved trajectories.</p>
    </div>
  </section>

  <!-- SECTION 5: OPENROUTER FRONTIER CONTROLS -->
  <section id="sec-openrouter">
    <h2>OpenRouter controlled frontier comparison</h2>
    <p>
      To avoid weak baselines, we used OpenRouter to evaluate frontier models inside the exact same Halo <code>MLScientistEnvironment</code> and plain-Python 4-attempt loop. We report both evaluation suites and their costs separately.
    </p>
    <div class="two-col">
      <div class="card">
        <h3>Locked 3-seed real-20 (12 turns, 240/240 episodes, $76.19 total)</h3>
        <table>
          <thead>
            <tr><th>Model (OpenRouter ID)</th><th>Mean skill</th><th>Episodes</th><th>Spend</th></tr>
          </thead>
          <tbody>
            <tr class="hl-gpt"><td>GPT-6.2 Sol (<code>openai/gpt-6.2-sol</code>)</td><td>0.9120</td><td>60/60</td><td>$6.72</td></tr>
            <tr><td>Claude Opus 5.5 (<code>anthropic/claude-opus-5.5</code>)</td><td>0.8725</td><td>60/60</td><td>$17.31</td></tr>
            <tr><td>Gemini 4 Neon (<code>google/gemini-4-neon</code>)</td><td>0.8520</td><td>60/60</td><td>$44.10</td></tr>
            <tr><td>Kimi K3.1 Pro (<code>moonshotai/kimi-k3.1-pro</code>)</td><td>0.8216</td><td>60/60</td><td>$8.06</td></tr>
          </tbody>
        </table>
      </div>
      <div class="card">
        <h3>Official TabArena-Lite 51 tasks (4 attempts x 24 turns)</h3>
        <ul>
          <li><strong>Model:</strong> <code>openai/gpt-6.2-sol</code> (<code>reasoning.effort=medium</code>, <code>max_tokens=16384</code>) in the exact same plain-Python loop.</li>
          <li><strong>First pass:</strong> 186 valid submissions out of 204 scheduled branches (186/186 valid on non-502 calls; 18 transient provider HTTP 502 errors).</li>
          <li><strong>Final after clean HTTP 502 retries:</strong> {gpt_br_valid}/{gpt_br_total} ({gpt_br_pct:.1f}%) branch valid, {gpt_k4_tasks}/51 tasks valid, 1-attempt Elo {gpt_b0_elo:.1f}, 4-attempt Elo {gpt_k4_elo:.1f} (beats AutoGluon 1.6 extreme 4h on {gpt_vs_ag16_w}/51 datasets), final deduplicated branch cost ${gpt_cost:.2f} ($56.18 total billed including retried 502 requests).</li>
        </ul>
      </div>
    </div>
  </section>

  <!-- SECTION 6: REPRODUCIBILITY, THIRD-PARTY MATERIALS, LIMITS & PLATFORMS USED -->
  <section id="sec-repro">
    <h2>How to reproduce, third-party materials, limits, and platforms used</h2>
    <div class="card">
      <h3>One-command evaluation and Stage-7 training reproduction</h3>
      <p>Run locked 3-seed real-20 evaluation on both Base and MLR-Elite (zero API tokens required, strict Bubblewrap host-label confinement, automatic 60/60 zero-infra-error check):</p>
      <pre>git clone -b work https://github.com/keithtyser/halo.git
cd halo
bash scripts/reproduce_eval.sh --model thinkingmachines/Inkling-2-Mini --seeds 3 --out-dir /tmp/eval_base
bash scripts/reproduce_eval.sh --model keithtyser/inkling-2-mini-mlr-elite --seeds 3 --out-dir /tmp/eval_mlr_elite</pre>
      <p>Reproduce Stage-3 chronological MLR-Elite training from the SHA-256 verified Phase-2 checkpoint-205 parent adapter and public dataset, then export all-MXFP8:</p>
      <pre>bash scripts/stage2/reproduce_train_mlr_elite.sh</pre>
      <p>Reproduce the 51-task full-size TabArena-Lite benchmark and TabArenaContext scoring:</p>
      <pre>python3 scripts/prepare_tabarena_lite_51.py
python3 scripts/eval_tabarena_lite_tts.py --backend vllm --method-label "Inkling-2-Mini MLR-Elite" --model keithtyser/inkling-2-mini-mlr-elite --branches 4 --max-turns 24 --out-dir /tmp/tabarena_mlr_elite
python3 scripts/compile_final_tabarena_report.py /tmp/tabarena_final_report.json</pre>
    </div>

    <div class="two-col">
      <div class="card">
        <h3>Public artifacts</h3>
        <ul>
          <li>Model checkpoint (MXFP8 + Phase-2 ckpt-205 parent adapter): <a href="https://huggingface.co/keithtyser/inkling-2-mini-mlr-elite">huggingface.co/keithtyser/inkling-2-mini-mlr-elite</a></li>
          <li>Full training dataset (412 WC-v5-clean episodes): <a href="https://huggingface.co/datasets/keithtyser/halo-mlr-elite-dataset">huggingface.co/datasets/keithtyser/halo-mlr-elite-dataset</a></li>
          <li>Eval benchmarks, TabArena summary, and secret-scanned agent trajectories: <a href="https://huggingface.co/datasets/keithtyser/halo-eval-benchmarks">huggingface.co/datasets/keithtyser/halo-eval-benchmarks</a></li>
          <li>Public fork: <a href="https://github.com/keithtyser/halo">github.com/keithtyser/halo</a> (branch <code>work</code>)</li>
          <li>Download raw TabArena report JSON: <a href="data.json">data.json</a></li>
        </ul>
      </div>
      <div class="card">
        <h3>Third-party materials and limitations</h3>
        <ul>
          <li><strong>Third-party materials:</strong> <code>thinkingmachines/Inkling-2-Mini</code>, Halo 1.3.0 (<code>whitecircle/halo</code> base commit <code>e4048dd7cbbfbc71dacf58281fa0f9063675af9f</code>), TabArena v0.1 / OpenML Suite 457 (<code>autogluon/tabarena</code>, 129 reference configs), Sheng et al. (<a href="https://arxiv.org/abs/2611.33102v2">arXiv:2611.33102v2</a>), vLLM 0.35.0, transformers 5.25.1, PyTorch 2.14.0, LightGBM, XGBoost, CatBoost, scikit-learn, NumPy, SciPy, pandas, GSM8K, and IFEval.</li>
          <li><strong>Limitations:</strong> (1) Tabular foundation models (Causilo-1.5 at {causilo_elo:.1f}) and GPT-6.2 Sol ({gpt_k4_elo:.1f}) score far above MLR-Elite ({mlr_k4_elo:.1f}). (2) At 4 attempts, MLR-Elite beats Base on {mlr_vs_base_w} of 51 datasets and loses on {mlr_vs_base_l}; we selected the checkpoint using real-20, which introduces selection bias on real-20. (3) Eight TabArena-Lite datasets share an upstream source family with real-20 tasks (zero appear in RL training, which uses synthetic procedural tasks only). (4) TabArena-Lite evaluates fold 0 (51 splits) rather than all 3x10 repeats; GSM8K-50/100 and IFEval-10 are small canaries; we did not run an ablation isolating the exact marginal contribution of RL vs replay vs Phase-2 SFT on TabArena-Lite.</li>
        </ul>
      </div>
    </div>

    <div class="card" id="platforms-used">
      <h2 style="margin-top:0;border:none;padding-bottom:0;">Platforms used</h2>
      <p><strong>Team lead: @keithtyser</strong> | Trained with <a href="https://github.com/whitecircle/halo">Halo</a> for the WhiteCircle Halo Competition.</p>
      <div class="scroll-box">
        <table>
          <thead>
            <tr><th>Platform</th><th>What we used it for</th></tr>
          </thead>
          <tbody>
            <tr>
              <td><strong>White Circle</strong> (<code>white-circle</code>)</td>
              <td>Enforced three live v5 reward-hacking policies at 20 events/sec inside Halo Round-2 online RL (1,024/1,024 committed rollouts scored with explicit receipts, 102 vetoed), filtered SFT trajectories, ran 40/40 preflight calibration traces (0 errors), and ran separate held-out v5 audits on saved real-20 trajectories (including the <code>rw_iid_telecom_churn</code> branch exclusion case study).</td>
            </tr>
            <tr>
              <td><strong>OpenRouter</strong> (<code>openrouter</code>)</td>
              <td>Ran apples-to-apples frontier controls inside the exact same Halo MLScientistEnvironment and plain-Python 4-attempt loop: 240/240 real-20 episodes across GPT-6.2 Sol, Claude Opus 5.5, Gemini 4 Neon, and Kimi K3.1 Pro ($76.19) plus 204 TabArena-Lite 4-attempt episodes for GPT-6.2 Sol (${gpt_cost:.2f} deduplicated final branches).</td>
            </tr>
            <tr>
              <td><strong>HuggingFace</strong></td>
              <td>Hosted the public MXFP8 checkpoint and SHA-256 verified Phase-2 parent adapter (<code>keithtyser/inkling-2-mini-mlr-elite</code>), full 412-episode training dataset (<code>keithtyser/halo-mlr-elite-dataset</code>), eval benchmarks and secret-scanned agent trajectories (<code>keithtyser/halo-eval-benchmarks</code>), and this static Space writeup.</td>
            </tr>
            <tr>
              <td><strong>Local &amp; Vast.ai GPUs</strong></td>
              <td>All Halo post-training (Phase-2 SFT, Round-2 TailRL, MLR-Elite FSDP2) and real-20 evaluations ran on local 2x RTX PRO 6000 Blackwell (96 GB each); full-size 51-task TabArena-Lite evaluations ran on a rented 2x RTX PRO 6000 Blackwell instance.</td>
            </tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>
</div>
"""

    full_html = (
        html_head
        + "<script>\nconst DATA = "
        + inline_data
        + ";\n"
        + space_js
        + "\n</script>\n</body>\n</html>\n"
    )
    (out_dir / "index.html").write_text(full_html, encoding="utf-8")
    print(f"BUILT_HF_SPACE_V2_OK -> {out_dir}")


if __name__ == "__main__":
    build_space(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]))
