# Submission

## Track

- Track: `ft-inkling`
- Model: `thinkingmachines/Inkling-2-Mini`
- Category (optimization tracks): n/a
- Reference row (optimization tracks): n/a
- Best-use tracks: `white-circle`, `openrouter`
- Team lead: `@keithtyser`
- Teammate: Son Pham (`@sonpham-org`, https://github.com/sonpham-org)
- Branch of the public fork that holds the final code: `work`

## What changed and why

We built an isolated multi-turn tabular ML environment in Halo (`halo/environments/tasks/ml_scientist/`) and post-trained `thinkingmachines/Inkling-2-Mini` through Phase-2 SFT, Round-2 online GH-SDPG + MaxRL with three live White Circle v5 policies (102 of 1,024 committed rollouts flagged and vetoed at 20 events/sec, 0 missing receipts), and exact chronological maximum likelihood replay SFT (`MLR-Elite`, ckpt-106) warm-started from pinned Phase-2 checkpoint-205 over 412 clean elite trajectories. We added exact multiclass `log_loss` support to `metrics.py` and `env.py` and evaluated Base, MLR-Elite, and GPT-6.2 Sol on all 51 full-size TabArena-Lite datasets (fold 0) against 129 published configurations using TabArenaContext. We excluded Autofit and TabPFN from primary evaluations so both models wrote plain Python.

## Result

Headline metric: locked 3-seed evaluation across 20 held-out real-world tabular benchmarks (1x RTX 6000 PRO 96 GB VRAM, vLLM MXFP8, `max_model_len=49152`, `gpu_memory_utilization=0.85`, 60 runs per model, seeds 42, 43, 44, `max_turns=12`, `max_tokens=3072`, `temperature=0.6`, `top_p=0.95`, plain Python, invalid runs score 0.0): `0.4204` (Base) to `0.5988` (MLR-Elite, `+0.1784`, 95% paired task bootstrap CI `[+0.0629, +0.2924]`).

- 20 held-out benchmarks 12-turn skill reward (60 runs): `0.4204` to `0.5988`
- 20 held-out benchmarks 12-turn valid rate: `73.3%` (44/60) to `95.0%` (57/60; invalid runs dropped from 16 to 3)
- 20 held-out benchmarks jointly valid subset skill (41 pairs): `0.5896` to `0.6591`
- 20 held-out benchmarks time/group splits (10 tasks, exploratory): `0.2603` to `0.5941` (10/10 improved)
- 20 held-out benchmarks random splits (10 tasks, exploratory): `0.5805` to `0.6035` (5/10 improved)
- TabArena-Lite 51 tasks 1-attempt Elo: `1150.5` to `1252.7` (`+102.2` Elo)
- TabArena-Lite 51 tasks 1-attempt valid rate: `72.5%` (37/51) to `96.1%` (49/51)
- TabArena-Lite 204-branch valid rate: `69.1%` to `88.7%`
- TabArena-Lite 51 tasks 4-attempt Elo: `1372.1` (49/51) to `1386.1` (51/51; tuned+ensembled LightGBM is `1376.0`; 25 of 51 wins overall and 13 of 15 on datasets with at least 10,000 training rows)
- `GSM8K` matched 50-item accuracy: `86.0%` to `92.0%`
- `IFEval` 10-item accuracy: `70.0%` to `80.0%`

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

GPU tabular foundation models (Causilo-1.5 at `2111.5` Elo) and GPT-6.2 Sol in the same loop (`1762.3` Elo) score far above MLR-Elite (`1386.1` with 4 attempts). With 4 attempts, MLR-Elite beats Base on 25 of 51 datasets and loses on 26. We chose MLR-Elite using the 20 held-out real-world benchmarks across multiple checkpoints (selection bias on that suite), eight TabArena-Lite datasets share an upstream source family with those 20 benchmarks (none appear in RL training), TabArena-Lite covers fold 0 rather than 3x10 repeats, `GSM8K` and `IFEval` are small canaries, and we did not isolate each stage's marginal contribution on TabArena-Lite.

## Acknowledgment

- Rules read and accepted by: @keithtyser, 2026-12-13
