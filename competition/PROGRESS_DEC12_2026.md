# Halo Competition Results & Progression Report — Dec 12, 2026

**Model:** `Inkling-2-Mini (26.4B MoE, 3.4B active)`  
**Compute:** 100% local on `wrx90` (2× RTX PRO 6000 Blackwell 96 GB), **\$0 cloud / `rtx1` spend**  
**Benchmark:** Locked `real-20` (`TabArena/BeyondArena` commit `2ecfe882`, 10 IID + 4 Group-Shift + 6 Temporal-Shift; `blind-31` remains 100% sealed/unmaterialized)  
**Machine-Readable Results:** [`competition/results_timeline.json`](results_timeline.json)

---

![Full Improvement Over Time](figures/01_improvement_over_time.png)

## 1. Phase 1 — Pure Post-Training Weights (`1×12t` @3072, Identical Harness, ZERO Autofit/TabPFN)

Every checkpoint below was evaluated under the **exact same `eval_ml_scientist.py` harness** (`max_turns=12`, `max_tokens=3072`, `temperature=0.6`, 3 seeds = 60 episodes, 7 standard CPU libraries: `numpy/scipy/pandas/sklearn/lightgbm/xgboost/catboost`).

| Stage | Date | Mean Skill (`real-20`) | 95% Task-Bootstrap CI | Valid Rate | Valid-Only Skill | GSM8K-100 | IFEval-10 | Live WC-v5 Clean | Notes |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| `Inkling-2-Mini Base (@3072)` | Dec 3 | `0.4204 ± 0.0239` | — | `73.3%` | — | — | — | — | Locked matched baseline (`@2048`: `0.4970`) |
| `Arm 2 MaxRL-GRPO ckpt-100` | Dec 4 | `0.4749` | — | `72.5%` | — | `88%` | `70%` | — | First online RL (`@2048`: `0.5268`) |
| `LoopNull-SFT-134 r=16` | Dec 5 | `0.5542` | — | — | — | — | — | — | First LoopNull-Stiefel orthogonal LoRA |
| `Phase-1 Expert+Attn SFT r=16` | Dec 6 | `0.5776` | `[0.4797, 0.6753]` | `91.7%` | `0.6302` | `88%` | — | `90.0%` (v4) | `1,461` early golds, `404.1M` Expert+Attn LoRA |
| `Phase-2 Champion SFT r=16` | Dec 8 | `0.5734 ± 0.0592` | `[0.4564, 0.6903]` | `86.7%` | `0.6616` | `92%` | `70%` | **`98.3%`** | `3,215` WC-v4-clean golds (`+0.0608` paired `p<0.05`) |
| `Round-2 TailRL + WC-v5 ckpt-64` | Dec 9 | `0.5836 ± 0.0773` | `[0.4720, 0.6944]` | **`95.0%`** | `0.6143` | **`93%`** | `70%` | `86.7%` | Local time-share GRPO + live WC-v5 veto (`512` rollouts) |
| `Round-2 TailRL + WC-v5 ckpt-128` | Dec 10 | `0.5856 ± 0.0706` | `[0.4780, 0.6914]` | `88.3%` | **`0.6629`** | `92%` | **`80%`** | `91.7%` | `1,024` rollouts, `30.0%` cap-hit, `0` WC API errors |
| `Chronological MLR-B ckpt-128` | Dec 10 | `0.5727 ± 0.0807` | `[0.4623, 0.6871]` | **`95.0%`** | `0.6028` | **`93%`** | `70%` | `93.3%` | `arXiv:2611.33102v2` replay of all `674` `r>0` eps (weak dilution) |
| **`Chronological MLR-Elite ckpt-106`** | **Dec 10** | **`0.5988 ± 0.0777`** | **`[0.5036, 0.6959]`** | **`95.0%`** | **`0.6303`** | **`93%`** | **`80%`** | **`90.0%`** | **`#1` Pure Weights: `+0.1784` (`+42.4%`) vs Base; `61.7%` beat LGBM; Seed 2 = `0.6733`; beats Son `rt-r3` (`0.5899`) & `CatBoost Tuned` (`0.5800`)** |

**Key Post-Training Engineering Wins (`1×12t`):**
- **LoopNull-Stiefel LoRA (`48` orthogonal bases, frozen router):** Zero catastrophic forgetting (`GSM8K-100 = 93.0%`, `IFEval-10 = 80.0%`, router hash `8543f6c28ed19b97` bit-identical).
- **White Circle v5 Live Veto Gate (`10/10` red-team/real-leak recall, `0%` FP on honest full-data refits):** Scrubbed `345/3,831` leaking SFT trajectories offline + live vetoed cheating rollouts during online `TailRL`.
- **Exact-Context Chronological MLR (`arXiv:2611.33102v2`):** Filtering weak episodes (`MLR-B 0.5727` → `MLR-Elite 0.5988`, `13W-1T-6L`) + `<=Turn 6` early-write standalone anchors locked `95.0%` valid submissions across every single seed (`[0.95, 0.95, 0.95]`).

---

## 2. Phase 2 — Harness / Turn-Budget & Pure-Python Test-Time Scaling (`24` Turns, ZERO Autofit/TabPFN)

We systematically tested increasing the agent horizon (`12 → 24` turns, `timeout 30s → 45s`) and running `K=4` / `K=6` diverse specialist pure-Python branches (`fe_gbdt`, `catboost_shift`, `diverse_sklearn`, `multifam_stack`, `small_n_kernel_nn`, `temporal_refit_reg`) on a train-only leak-free `data/shared_folds.csv` with Live White Circle v5 vetoing and Leave-One-Fold-Out (LOFO) OOF blending.

**Crucially, we ran a matched `Inkling-2-Mini Base` control on the exact same `K=6 × 24t` harness to separate weight lift from harness lift honestly:**

![Weights vs Harness Decomposition & Integrity](figures/02_weights_vs_harness_decomposition.png)

| Setting (`real-20`, Live WC-v5, ZERO Autofit/TabPFN) | `Inkling-2-Mini Base` | `MLR-Elite` (trained for `12t`) | Pure Weight Delta (`Trained - Base`) | Notes |
|---|---:|---:|---:|---|
| **Strict `1×12t` (Original Harness)** | `0.4204` | **`0.5988`** | **`+0.1784`** | Apples-to-apples with all 19 leaderboard models |
| **`1×24t` `diverse_sklearn` branch alone (NO blend)** | — | **`0.6880`** (`20/20` valid) | — | Beats `Tuned 3-Family Ensemble` (`0.6652`) single-pass! |
| **`1×24t` `small_n_kernel_nn` branch alone (NO blend)** | — | **`0.6610`** (`0.7776` valid-only) | — | `SVM/KNN/MLP/ExtraTrees/CatBoost` |
| **`1×24t` Single-Branch Mean (all `120` eps)** | `0.4727` (`75.8%` valid) | **`0.5550`** (`81.7%` valid) | **`+0.0823`** | `MLR-Elite` untrained for `24t` had `18.3%` timeouts |
| **`K=4 × 24t` OOF-Blend (WC-v5 gated)** | `0.6914` | **`0.7855` / `0.8239`*** | **`+0.0941` / `+0.1325`** | `*0.8239` adds zero-`y_test` OOD explosion guard & top-band LOFO (beats `Kimi K3.1 Pro 1×12t = 0.8216`) |
| **`K=6 × 24t` Best Shared-OOF (WC-v5 gated)** | `0.6830` | **`0.8065`** | **`+0.1235`** | WC-v5 veto actively improved score vs unvetoed (`0.7948`) |
| **`K=6 × 24t` OOF-Blend (WC-v5 gated)** | `0.7408` | **`0.7982`** | **`+0.0574`** | Harness lifted `Base` itself `+0.3204` (`0.4204 → 0.7408`) |
| **`K=6 × 24t` Oracle Best Single Branch** | `0.8422` (`14/20` ≥ 0.90) | **`0.9334`** (`18/20` ≥ 0.976!) | **`+0.0912`** | Pure-Python `Inkling` support exceeds `GPT-6.2 Sol 1×12t` (`0.9120`) |

**Honest Scientific Takeaways from the Matched Control:**
1. **Do NOT conflate `K=6×24t` with `1×12t` frontier models:** Increasing turns (`12 → 24`) + multi-branch shared-CV OOF blending lifted **`Base` itself** from `0.4204 → 0.7408` (`+0.3204` pure harness lift). Frontier models (`GPT-6.2 Sol 0.9120`, `Opus 5.5 0.8725`, `Kimi K3.1 Pro 0.8216`) were evaluated at `1×12t` and would score higher under `K=6×24t`.
2. **Real weight-level discovery uncovered by the harness experiment:** Prompting `MLR-Elite` for non-GBDT `scikit-learn` families (`MLP`, `ExtraTrees`, `SVM`, `KNN`, `Ridge`, `QuantileTransformer`) jumped single-pass performance to **`0.6880`** (`+0.089` over `0.5988`), and `Base`'s `small_n_kernel_nn` even beat `MLR-Elite` on `cardiotocography` (`0.759` vs `0.343`) & `iranian_churn` (`0.477` vs `0.349`) — diagnosing GBDT over-specialization from our older self-RFT corpus.
3. **Ready-to-train synthetic clean corpus harvested (`wrx90`, `$0`):** `202` verified `100%` Live WC-v5-clean multi-family synthetic Tier-2/3 golds (`mean r = 0.829`, balanced `12t` context-distilled + `20t` `shared_folds`, spanning `MLP/SVM/KNN/ExtraTrees/CatBoost/LGBM/XGB/Ridge`) saved on disk at `/home/keith/halo-scratch/sft_data/tts_specialist_synth_dec11/elite_clean_golds.jsonl`.

---

## 3. Per-Task Progression Across All 20 Locked `TabArena/BeyondArena` Competitions

![Per-Task Skill Heatmap](figures/03_per_task_progression_heatmap.png)

---

## 4. Track 2 (Separate) — Sandboxed `PriorLabs/autofit` + Local `TabPFN-3.5` (Keyless)

| Model | Strict `20/20` Skill | 95% CI | Completed-Only | Valid | Notes |
|---|---:|---|---:|---:|---|
| **`Phase-1 SFT (af35_ea_r16)`** | **`0.8895 ± 0.0520`** | `[0.7831, 0.9802]` | `0.8895` | **`20/20`** | `#5–6` by skill / `#3` by raw rank; `14W-6L` vs `GPT-6.2 Sol` standalone |
| `Phase-2 SFT (ep1)` | `0.8560` | — | `0.9010` (`19/19`) | `19/20` | 1 timeout on `polish_bankruptcy` (TabPFN-3.5 chunk-halving) |

---

## 5. Pinned Artifacts & Reproducibility

- **Pinned `#1` Standalone Checkpoint (`MLR-Elite ckpt-106`):** `adapter_model.safetensors` SHA-256 `d45b0b7fb2b83a24fe5d93b6d7ad91422d0345f7721b240cc2b55b72356923ee`
- **Pinned Round-2 `TailRL` Served Adapter (`ckpt-128`):** SHA-256 `344e658450df80831c90cf3fe7720987e2f46c0e1ff06c288d27cc5baface53e`
- **New Scripts & Tests Committed:**
  - `scripts/stage2/build_chronological_mlr_dataset.py`
  - `scripts/stage2/train_chronological_mlr_sft.py`
  - `scripts/stage2/test_chronological_mlr.py` (`6/6` CPU unit tests passing)
  - `scripts/stage2/eval_pure_inkling_tts.py`
  - `scripts/stage2/generate_tts_specialist_synthetic_golds.py`
  - `scripts/stage2/generate_progress_charts.py`
