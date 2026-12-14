# Full 51-Dataset TabArena-Lite Evaluation Guide

Exact protocol used to evaluate `Inkling-2-Mini (Base)`, `Inkling-2-Mini (MLR-Elite)`, and `GPT-6.2 Sol` on all 51 full-size **TabArena-Lite** datasets (OpenML Suite 457, `fold=0`, `repeat=0`) and score against all 129 published TabArena configurations using `TabArenaContext().compare(...)`.

## 0. Prerequisites

- Python environment with `tabarena`, `openml`, `scikit-learn`, `lightgbm`, `xgboost`, `catboost`, `pandas`, `numpy`, `scipy`, `httpx`, `openai`.
- Local **vLLM** serving your Inkling-2-Mini checkpoint (free locally, zero API cost; takes ~45-60 min on 2x RTX 6000 PRO or ~90 min on 1x RTX 6000 PRO for all 204 episodes = 51 datasets x 4 attempts).
- Our exact locked baseline results JSONs (`Base`, `MLR-Elite`, and `GPT-6.2 Sol`) are already compiled in `competition/tabarena_final_report.json` (SHA-256 `7e119f949e0ac356065fd722a6901f8cf1e9b928504a2ba5c76b8f2bdf425843`). You only need to run your trained checkpoint(s) to compare directly on the exact same Elo scale.

## 1. Materialize All 51 Full-Size TabArena-Lite Datasets + Official Reference Table

This downloads all 51 OpenML Suite 457 fold-0 datasets into `/workspace/tabarena_lite_51/tasks/`, stores hidden ground truth in `/root/tabarena_gt_hidden/`, and caches the official 129-model TabArena precomputed fold-0 pickle (`/workspace/tabarena_lite_51/tabarena_official_lite_results.pkl`):

```bash
python scripts/tabarena/prepare_tabarena_lite_51.py
```

(If you prefer another root directory instead of `/workspace/tabarena_lite_51`, edit `OUT_ROOT` / `GT_DIR` at the top of `prepare_tabarena_lite_51.py` and pass `--manifest /path/to/manifest.json` below.)

## 2. Serve Your Trained Checkpoint via vLLM

Example on 1 GPU (port `8796`) or 2 GPUs (ports `8796` and `8798`):

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve /path/to/your_inkling_checkpoint \
  --served-model-name your-ckpt-name \
  --port 8796 \
  --max-model-len 49152 \
  --gpu-memory-utilization 0.85 \
  --enable-auto-tool-choice \
  --tool-call-parser inkling \
  --reasoning-parser inkling
```

## 3. Run the Exact 51-Dataset Evaluation (Plain Python, 24 Turns, 4 Attempts)

Matches our exact locked hyperparameters (`--branches 4 --max-turns 24 --seed-base 42 --temperature 0.6 --top-p 0.95 --max-tokens 3072 --python-timeout 120 --memory-limit-mb 16384`):

```bash
python scripts/tabarena/eval_tabarena_lite_tts.py \
  --backend vllm \
  --method-label "Inkling-2-Mini (YourCkpt)" \
  --model your-ckpt-name \
  --base-urls "http://127.0.0.1:8796/v1" \
  --manifest /workspace/tabarena_lite_51/manifest.json \
  --out-dir /workspace/tabarena_eval_yourckpt \
  --branches 4 \
  --max-turns 24 \
  --seed-base 42 \
  --temperature 0.6 \
  --top-p 0.95 \
  --max-tokens 3072 \
  --workers-per-gpu 6 \
  --python-timeout 120 \
  --memory-limit-mb 16384 \
  --python-bin /opt/ml_sandbox/bin/python
```

- For 2 GPUs, pass `--base-urls "http://127.0.0.1:8796/v1,http://127.0.0.1:8798/v1"`.
- For single-attempt (`K=1`) fast comparison first, pass `--branches 1` (~15-20 min on 1 GPU!).
- Outputs produced inside `--out-dir`:
  - `results_k_blend.jsonl`: strict 51-dataset 4-attempt OOF-blended test errors (`dummy_fallback` applied automatically for any invalid submission).
  - `results_single_b0.jsonl`: strict 51-dataset single-attempt (`attempt 1`) test errors.
  - `results_k_best_oof.jsonl`: best single OOF-selected attempt out of 4.
  - `branches.jsonl`: all `204` (`51 x 4`) individual branch records.

## 4. Score Against All 129 Official TabArena Models + Our Locked Runs

```bash
python scripts/tabarena/score_tabarena_lite_51.py \
  --official-pkl /workspace/tabarena_lite_51/tabarena_official_lite_results.pkl \
  --out-dir /workspace/tabarena_scored_yourckpt \
  --inputs \
    "YourCkpt (1-attempt)=/workspace/tabarena_eval_yourckpt/results_single_b0.jsonl" \
    "YourCkpt (4-attempt)=/workspace/tabarena_eval_yourckpt/results_k_blend.jsonl"
```

This prints the exact `TabArenaContext().compare(...)` Elo, rank, winrate, and improvability table alongside all 129 published TabArena models (`Causilo-1.5`, `TabPFN-4-Thinking`, `AutoGluon 1.6 (extreme, 4h)`, `CatBoost/LightGBM/XGBoost (tuned + ensemble)`, etc.) and writes `leaderboard_full_all_models.csv`.

## 5. Locked Reference Numbers to Compare Against (from `competition/tabarena_final_report.json`)

| Model | 1-Attempt Elo (Valid) | 4-Attempt Elo (Valid) | 204-Branch Valid Rate |
|---|---:|---:|---:|
| `Inkling-2-Mini (Base)` | `1150.5` (`37/51`, `72.5%`) | `1372.1` (`49/51`, `96.1%`) | `69.1%` (`141/204`) |
| `Inkling-2-Mini (MLR-Elite)` | `1252.7` (`49/51`, `96.1%`) | `1386.1` (`51/51`, `100.0%`) | `88.7%` (`181/204`) |
| `GPT-6.2 Sol` (OpenRouter, same loop) | `1692.4` (`51/51`, `100.0%`) | `1762.3` (`51/51`, `100.0%`) | `98.5%` (`201/204`) |
| `LightGBM (tuned + ensemble)` (ref) | - | `1376.0` | - |
| `AutoGluon 1.6 (extreme, 4h)` (ref) | - | `1729.2` | - |
| `Causilo-1.5 (default)` (ref) | - | `2111.5` | - |
