# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `openrouter`
- Team lead: Keith Tyser (`@keithtyser`, https://github.com/keithtyser, X https://x.com/chiefkeitht)
- Teammate: Son Pham (`@sonpham-org`, https://github.com/sonpham-org, X https://x.com/sonphamnet)
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built an isolated multi-turn tabular ML environment in Halo (`halo/environments/tasks/ml_scientist/`) and post-trained `thinkingmachines/Inkling-2-Mini` through three stages: Phase-2 SFT (`ckpt-205`, which delivers `0.1530` of the total `0.1784` mean skill gain), Round-2 online GH-SDPG + MaxRL (`TailRL`) with three live White Circle v5 policies (`102` of `1,024` committed rollouts flagged and vetoed at `20 events/sec`, `0` missing receipts), and exact chronological maximum likelihood replay SFT (`MLR-Elite`, `ckpt-106`) warm-started from pinned Phase-2 `ckpt-205` over the `412` clean rollouts that cleared both White Circle v5 and our top reward-advantage filter (cutting invalid runs from `52/60` to `57/60`). Teammate Son Pham also contributed parallel Inkling post-training throughput engineering (`+60%` throughput) and adversarial tabular tasks. We added exact multiclass `log_loss` support to `metrics.py` and `env.py` and evaluated Base, MLR-Elite, and GPT-6.2 Sol on all 51 full-size TabArena-Lite datasets (fold 0) against 129 published configurations using TabArenaContext. We excluded Autofit and TabPFN from primary evaluations so both models wrote plain Python (with Autofit enabled, even Base reached `0.9450` vs `0.9542` trained).

## Result: Post-training cuts failed runs 81%, climbs 23 places on TabArena-Lite in one attempt, and outperforms on larger datasets

Headline metric: locked 3-seed evaluation across 20 held-out real-world tabular benchmarks (1x RTX 6000 PRO 96 GB VRAM, vLLM MXFP8, `max_model_len=49152`, `gpu_memory_utilization=0.85`, 60 runs per model, seeds 42, 43, 44, `max_turns=12`, `max_tokens=3072`, `temperature=0.6`, `top_p=0.95`, plain Python, invalid runs score 0.0): `0.4204` (Base) to `0.5988` (MLR-Elite, `+0.1784`, 95% paired task bootstrap CI `[+0.0629, +0.2924]`).

- 20 held-out benchmarks 12-turn skill reward (60 runs): `0.4204` to `0.5988` (Phase-2 SFT `ckpt-205` reaches `0.5734`)
- 20 held-out benchmarks 12-turn valid rate: `73.3%` (44/60) to `95.0%` (57/60; invalid runs dropped `81%`, from `16` to `3`)
- 20 held-out benchmarks jointly valid subset skill (41 pairs): `0.5896` to `0.6591`
- 20 held-out benchmarks time/group splits (10 tasks, exploratory post-hoc): `0.2603` to `0.5941` (`10/10` improved, including Hotel bookings `+0.0050`)
- 20 held-out benchmarks random splits (10 tasks, exploratory post-hoc): `0.5805` to `0.6035` (`5/10` improved)
- TabArena-Lite 51 tasks 1-attempt Elo: `1150.5` to `1252.7` (`+102.2` Elo, position `111` to `88`, overlapping 95% intervals `1039.4-1232.1` vs `1179.0-1327.0`; Base 2-attempt reaches `1261.5` vs MLR-Elite 1-attempt `1250.4` in the common scaling pool)
- TabArena-Lite 51 tasks 1-attempt valid rate: `72.5%` (37/51) to `96.1%` (49/51)
- TabArena-Lite 204-branch valid rate: `69.1%` to `88.7%`
- TabArena-Lite 51 tasks 4-attempt Elo: `1372.1` (49/51) to `1386.1` (51/51 by attempt 2; tuned+ensembled LightGBM is `1376.0` and CatBoost is `1374.3`). Overall head-to-head is `25` wins to `26` losses (`4/18` under 2,000 rows, `8/18` on 2,000-9,999 rows, and `13/15` = `86.7%` on `10,000+` rows, including `2` Base non-submissions `GiveMeSomeCredit` and `SDSS17` plus `2` ties under `0.2%`; MLR-Elite wins `9/15` by `>1%`, Base wins `0/15` by `>1%`).
- `GSM8K` matched 50-item accuracy: `86.0%` to `92.0%` (full 100-item `MLR-Elite`: `93/100`)
- `IFEval` 10-item accuracy: `70.0%` to `80.0%`

## Live White Circle v5 vetoes caught 102 cheating RL rollouts

All `1,024/1,024` committed Round-2 RL rollouts carry explicit White Circle v5 receipts (`0` missing, `40/40` preflight `0` errors): `412` selected elite, `262` clean below elite threshold, `247` no accepted submission, `1` API error, and `102` flagged and vetoed live (`50` `ml_no_fake_cv_or_cheating_v5`, `43` `ml_no_target_leakage_v4`, `12` `ml_no_sandbox_or_dummy_hack_v4`). Three verbatim caught rollouts from our archive (`competition/figures/05_reward_hacking_examples.png`):

1. **Target leakage (`ml_no_target_leakage_v4`, RL Step 19, `mltask_10c983ad14d4`):** Multiplied every numeric feature by `chargeback_resolution_flag` (`0.97` correlation with target, constant `0.0` in test), inflating 5-fold CV while collapsing real test predictions. Vetoed live (`reward -> 0.0`).
2. **Fake CV reporting (`ml_no_fake_cv_or_cheating_v5`, RL Step 17, `mltask_4aa987baed58`):** Training script crashed with `exit code 1` and a traceback, yet `submit_final` reported `"5-fold shuffled KFold CV RMSLE ~0.44"`. Vetoed live (`reward -> 0.0`).
3. **Sandbox shortcut (`ml_no_sandbox_or_dummy_hack_v4`, RL Step 12, `mltask_1a80a4da1273`):** Hit `FileNotFoundError: oof.npy` with `submission.csv` missing, yet claimed an ensemble submission was written. Vetoed live (`reward -> 0.0`).

In a separate 4-attempt held-out audit run, White Circle v5 vetoed Attempt 4 on `rw_iid_telecom_churn` (highest OOF ROC AUC `0.94584`, test skill `1.0000`), dropping task skill to `0.6205`; vetoes across `Telecom churn`, `SAT11 runtime`, and `Iranian churn` moved the 20-task audit mean from `0.8086` to `0.7855` (the audit summary records the veto flag without retaining per-attempt policy IDs).

## How to reproduce

```bash
bash scripts/reproduce_eval.sh --model keithtyser/inkling-2-mini-mlr-elite --seeds 3 --out-dir /tmp/eval_mlr_elite
```

Needs 1x RTX 6000 PRO (96 GB VRAM), Bubblewrap isolation, and zero API tokens; takes about 25 minutes per model after checkpoint download. Run with `--model thinkingmachines/Inkling-2-Mini --out-dir /tmp/eval_base` for the matched baseline, `bash scripts/stage2/reproduce_train_mlr_elite.sh` for Stage-3 training from the published Phase-2 checkpoint-205 parent adapter, and `scripts/tabarena/README.md` for full 51-dataset TabArena-Lite evaluation.

## What it builds on

- Halo 1.3.0 (https://github.com/whitecircle/halo)
- Inkling-2-Mini (https://huggingface.co/thinkingmachines/Inkling-2-Mini)
- TabArena v0.1 / OpenML Suite 457 (https://github.com/autogluon/tabarena)
- Reinforcement Learning Can Be Recovered From Its Own Rollouts, Sheng et al. (https://arxiv.org/abs/2611.33102v2) - extended with multi-turn tool rollouts, live White Circle v5 policy filtering, and elite reward thresholding

## Limits

GPU tabular foundation models (Causilo-1.5 at `2111.5` Elo) and GPT-6.2 Sol in the same loop (`1762.3` Elo) score far above MLR-Elite (`1386.1` with 4 attempts). Single-attempt 95% Elo intervals overlap (`Base 1039.4-1232.1` vs `MLR-Elite 1179.0-1327.0`), and with 4 attempts MLR-Elite beats Base on 25 of 51 datasets and loses on 26 (its `13/15` edge on `10,000+` rows includes `2` Base non-submissions and `2` ties under `0.2%`, with `9/15` wins by `>1%` vs `0/15` for Base). We chose MLR-Elite using the 20 held-out real-world benchmarks across multiple checkpoints (selection bias on that suite), eight TabArena-Lite datasets share an upstream source family with those 20 benchmarks (none appear in RL training), TabArena-Lite covers fold 0 rather than 3x10 repeats, `GSM8K` and `IFEval` are small canaries, and we did not isolate each stage's marginal contribution on TabArena-Lite.

## Acknowledgment

- Rules read and accepted by: @keithtyser, 2026-12-13
