# Halo Competition Progress Update — Dec 9, 2026 (07:35 AM ET)

**Model:** `Inkling-2-Mini (26.4B MoE, 3.4B active)`  
**Compute:** 100% local on `wrx90` (2x RTX PRO 6000 Blackwell 96 GB), **\$0 cloud / `rtx1` spend** (`0` active `rtx1` jobs)  
**W&B Live Run (Round-2 `TailRL` + White Circle v5):** https://wandb.ai/keithtyser-personal/environmental-grpo/runs/1b622586  
**Private Standalone SFT Corpus (HF):** https://huggingface.co/datasets/keithtyser/halo-ml-scientist-golds-3831

---

## 1. Executive Summary

1. **White Circle Anti-Reward-Hacking Pipeline Live (Offline + Online RL):**
   - Screened all **`3,831`** standalone golds (`3,486` clean, **`345` leaking/cheating trajectories purged**) and **`179`** local Wave-3B Autofit golds (`165` clean, **`14` target-leaking trajectories purged**) with **`0` API errors**.
   - Live White Circle evaluation on `real-20` caught a subtle real temporal target-encoding leak (`coffee_rating seed=0`) and led to **White Circle v5** (`ml_no_target_leakage_v4`, `ml_no_fake_cv_or_cheating_v5`, `ml_no_sandbox_or_dummy_hack_v4`) calibrated at **`10/10` (`100%` recall on red-team + real leak, `0%` false positives on honest final full-data refits)**.
2. **Phase-2 Champion 1-Epoch SFT (`r=16`, `404.1M` Expert + Attention LoRA) Complete & Evaluated on Both Tracks:**
   - Trained 1 epoch (`205/205` steps, `7h 30m`) on **`3,215` WC-v4-clean verified trajectories** (`22.84M` shifted unmasked assistant targets: `40.5%` frontier Kimi K3.1 Pro + DS4-Pro, `57.1%` high-bar RFT, `2.4%` reconciled Wave-3B Autofit; `7,073` crashed assistant turns masked to `-100`).
   - Monotonic held-out validation curve (`93` unique packs / `1.56M` tokens): `0.2626 → 0.2482 → 0.2420 → 0.2394 → 0.23895` NLL (`92.41%` exact token accuracy, `Router immobility VERIFIED`).
   - **Track 1 (Pure Standalone `real-20` @3072, NO Autofit/TabPFN):** Statistically significant **`+0.0608` paired both-valid task-mean skill jump (`0.6314 → 0.6857`, 95% CI `[+0.0084, +0.1147]`, `p < 0.05`)** — already ahead of `Tuned 3-Family Ensemble (0.6652)` on paired valid tasks — while **CV–test gap dropped 15% (`0.2237 → 0.1903`)**, `GSM8K-100` rose **`88.0% → 92.0%`**, and `0/60` episodes had Autofit bleed. All-episode mean (`0.5734` vs Phase-1 `0.5776`) was held back strictly by **`8/60` turn-12 timeouts** (ambitious multi-family ensembles running out of turns before calling `submit_prediction`) — the exact behavior online `TailRL` fixes.
   - **Track 2 (`PriorLabs/autofit` + Local `TabPFN-3.5` on `real-20`):** **`0.9010`** paired mean across `19/19` completed tasks (**`+0.0173` over Phase-1's `0.8837`**, `16/19` perfect `1.0000`s, `7/7` `1.0000`s on tasks 14–20). Strict `20/20` was `0.8560` due to one `1080s` timeout on task 13 (`polish_bankruptcy`) from TabPFN-3.5 chunk-halving; Phase-1 (`0.8895`, `#3/19`, `20/20` valid) stays preserved as Track 2 fallback.
3. **100% Local `wrx90` Round-2 Online `TailRL` + Live White Circle v5 Veto Gate Running Smoothly (`35/192` Steps Overnight):**
   - Built **Architecture A time-sharing** (2x local Blackwell MXFP8 vLLM replicas with `--enable-sleep-mode` level 1: **`0.73s` wake / `0.75s` sleep**, **`2.1s` FSDP2 reload**, `50 GiB / 97.9 GiB` peak VRAM, `77 GiB` host RAM free).
   - Passed full **4-step pilot + cold new-process restart (`checkpoint-2 → checkpoint-4`)** before launching production (`kl=0` at step 0, new nonzero adapter digest swap verified on resume, `mlr_archive/` append-only continuity across branches).
   - Production run (`10h` continuous, **`0` errors/OOMs**): **`35/192` steps done** (`16.3 min/step`), `checkpoint-8/16/24/32` saved, **`mean_ESS = 0.9486`** (`min = 0.9367`), **`mean_KL = 0.0043`** (`max = 0.0213`), **`WC-v5 scored = 99.64%`** (`29/288 = 10.1%` live violations caught & vetoed to `0.0`), **`173 MB` (`288` trajectories)** archived chronologically for post-RL MLR.

---

## 2. Track 1 — Pure Standalone Agent Leaderboard (`real-20` @3072, 3 Seeds = 60 Episodes, NO Autofit / NO TabPFN)

| Model | All-Ep Skill | Valid-Only Skill | Paired Both-Valid (vs P1) | Win vs LGBM (All / Valid) | Valid Rate | Norm. CV–Test Gap | WC-v5 Clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| GPT-6.2 Sol (3-seed agent) | `0.9120` | — | — | `93.3%` | — | — | — |
| Claude Opus 5.5 (3-seed agent) | `0.8725` | — | — | `91.7%` | — | — | — |
| Gemini 4 Neon (3-seed agent) | `0.8520` | — | — | `86.7%` | — | — | — |
| Kimi K3.1 Pro (3-seed agent) | `0.8216` | — | — | `85.0%` | — | — | — |
| Tuned 3-Family Ensemble | `0.6652` | — | — | `75.0%` | `100%` | — | — |
| **Phase-2 Champion SFT (`r=16`, `3,215` WC-v4 golds)** | `0.5734` | **`0.6616`** | **`0.6857` (`+0.0608` task, `p<0.05`)** | `60.0%` / **`69.2%`** | `86.7%` (`52/60`)* | **`0.1903` (`-15%`)** | **`98.3%` (`59/60`)** |
| Phase-1 SFT (`r=16`, `1,461` early golds) | `0.5776` | `0.6302` | `0.6314` | `60.0%` / `65.5%` | `91.7%` (`55/60`) | `0.2237` | `90.0%` (v4) |
| Inkling-2-Mini Base (`@2048`) | `0.4970` | — | — | `51.7%` | `73.3%` | — | — |
| LightGBM Default | `0.3500` | — | — | `0.0%` | `100%` | — | — |

*\*All 8/60 invalid episodes in Phase-2 hit the 12-turn cap (`turns=12`) while building multi-family ensembles before calling `submit_prediction` (including `rw_temp_ghana_climate` `0/3` where seed 0 wrote `submission.csv` on turn 12, and `rw_temp_mercedes_mfg` which scored `1.0000` on both valid seeds).*

**Standout Track 1 Per-Task Jumps (Phase-1 → Phase-2):**
- `rw_temp_coffee_rating`: `0.7508 → 1.0000` (`+0.2492`)
- `rw_temp_anes_voting`: `0.8126 → 0.9991` (`+0.1865`)
- `rw_iid_miami_housing`: `0.8069 → 0.9599` (`+0.1529`)
- `rw_iid_student_dropout`: `0.6438 → 0.8621` (`+0.2183`)
- `rw_iid_wine_quality`: `0.4894 → 0.7550` (`+0.2655`)
- `rw_iid_taiwan_bankruptcy`: `0.2644 → 0.5191` (`+0.2547`)

**General Capability Retention:** `GSM8K-100 = 92.0%` (`+4.0 pp` over Phase-1's `88.0%`) | `IFEval-10 = 70.0%`.

---

## 3. Track 2 — Sandboxed `PriorLabs/autofit` + Local `TabPFN-3.5` (`real-20`, Keyless)

| Model | Strict `20/20` Skill | Completed-Only Skill | Win vs Tuned 3-Family Ens. | Notes |
|---|---:|---:|---:|---|
| Autofit + TabPFN-4 (Opus 5.5) (`#1/19`) | `0.9677` | `0.9677` | `100%` | Reference ceiling |
| TabPFN-3.5 Local GPU | `0.9388` | `0.9388` | `95.0%` | Pure TabPFN-3.5 |
| **Phase-1 SFT (`af35_ea_r16`, `#3/19` Overall)** | **`0.8895`** | `0.8895` (`20/20`) | **`95.0%`** | `14W–6L` vs TabPFN-3.5 & GPT-6.2 Sol (preserved fallback) |
| **Phase-2 Champion SFT (`p2_t2_af35`)** | `0.8560` | **`0.9010` (`19/19`)** | `94.7%` (completed) | **`+0.0173` vs Phase-1 on 19 completed (`16/19` perfect `1.0000`s)**; 1 timeout on `polish_bankruptcy` |

**Standout Track 2 Raw Score Gains (Phase-1 → Phase-2):**
- `rw_temp_coffee_rating` (RMSE ↓): `1.4996 → 1.1348` (`-24.3%`)
- `rw_temp_ghana_climate` (Macro-F1 ↑): `0.3431 → 0.4090` (`skill 0.3316 → 1.0000`)
- `rw_grp_sat11_runtime` (RMSE ↓): `1.8741 → 1.8355`
- `rw_grp_videogame_fps` (RMSE ↓): `0.00725 → 0.00685`
- `rw_iid_seismic_bumps` (PR-AUC ↑): `0.2553 → 0.2600`
- `rw_iid_telecom_churn` (ROC-AUC ↑): `0.9360 → 0.9403`

---

## 4. Live Round-2 Local `TailRL` + White Circle v5 Telemetry (`35/192` Steps as of 07:35 AM ET)

| Window (8-Step Blocks) | Tiers Drawn | Settled Reward | Raw Env Skill | Valid Rate | Beat Baseline | WC-v5 Veto | ESS | KL |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Steps `1–8` | `T1:8, T2:40, T3:16` | `0.618` | `0.658` | `79.7%` | `76.6%` | `4.7%` | `0.9486` | `0.0036` |
| Steps `9–16` | `T1:16, T2:24, T3:24` | `0.460` | `0.521` | `81.2%` | `65.6%` | `10.9%` | `0.9491` | `0.0031` |
| Steps `17–24` | `T2:48, T3:16` | `0.413` | `0.431` | `70.3%` | `59.4%` | `6.2%` | `0.9481` | `0.0060` |
| Steps `25–32` | `T2:40, T3:24` | `0.439` | `0.520` | `70.3%` | `67.2%` | `15.6%` | `0.9489` | `0.0040` |
| Steps `33–35` | `T2:16, T3:16` | `0.396` | `0.433` | `58.3%` | `58.3%` | `16.7%` | `0.9476` | `0.0055` |
| **Overall (`35` steps)** | **288 rollouts** | — | — | — | — | **`10.0%` (`99.64%` scored)** | **`0.9486`** | **`0.0043`** |

- **Exact Terminal Reward Table enforced live (`tests/cpu/rewards/test_whitecircle.py`, `263/263` CPU unit tests passing):**
  - Invalid/missing submission → `0.0`
  - Valid submission with any confirmed White Circle v5 violation → `0.0` (`veto_on_flag: true`)
  - Clean valid submission → full Environment skill
  - Missing judge verdict → `on_error: invalid` (withheld from group baseline)

---

## 5. Roadmap Through Submission (Deadline: Sun Dec 13, 11:59 PM PT)

1. **Wed Dec 9 ~4:00 PM ET (`checkpoint-64`):** Brief ~40-min pause for matched `@3072` Track 1 `real-20` + `GSM8K-100` mid-run checkpoint probe, then cold-resume cleanly from `checkpoint-64`.
2. **Wed Night → Thu Afternoon (`checkpoint-128` to `checkpoint-160`):** Complete Round-2 attention-only `TailRL` + live White Circle v5 while archiving every committed step chronologically in `mlr_archive/`.
3. **Thu Evening → Fri Morning:** Run **Post-RL Chronological Maximum Likelihood Replay (`arXiv:2611.33102v2`)** via plain SFT to distill `TailRL`'s gains into **all `404.1M` Expert + Attention parameters** (~2h locally on `wrx90`), then export release-direct all-MXFP8.
4. **Fri Dec 11 – Sat Dec 12 (Protected Eval & Verification Window):** Final matched `@3072` `real-20` on BOTH tracks separately, White Circle v5 scientific-integrity progression scorecard, single locked **`blind-31`** eval, full `GSM8K-1319` + `IFEval-541`, clean-checkout verification, HF publish, and public fork submission to `keithtyser/halo`.
