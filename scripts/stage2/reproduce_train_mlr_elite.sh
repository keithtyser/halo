#!/usr/bin/env bash
# Portable clean-checkout Stage-7 training + MXFP8 export script for Inkling-2-Mini MLR-Elite.
# Zero workstation paths and zero tokens required once HuggingFace repos are public.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
WORK_DIR="${WORK_DIR:-/tmp/halo_mlr_elite_retrain}"
OUT_DIR="${WORK_DIR}/mlr_elite_run"
MXFP8_DIR="${WORK_DIR}/inkling-2-mini-mlr-elite-mxfp8"
BASE_MODEL="${BASE_MODEL:-thinkingmachines/Inkling-2-Mini}"
INIT_SHA="73c4e1b7ee3612e209973da6f774b02d8d764cea990f9f29963993e66c84f37a"

mkdir -p "${WORK_DIR}"

echo "[1/4] Downloading SHA-256 verified Phase-2 checkpoint-205 parent adapter..."
python3 - "${WORK_DIR}" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download
work = Path(sys.argv[1])
snapshot_download(
    repo_id="keithtyser/inkling-2-mini-mlr-elite",
    repo_type="model",
    allow_patterns=["parent_phase2_ckpt205/*"],
    local_dir=str(work),
    token=False,
)
snapshot_download(
    repo_id="keithtyser/halo-mlr-elite-dataset",
    repo_type="dataset",
    local_dir=str(work / "dataset"),
    token=False,
)
PY

INIT_DIR="${WORK_DIR}/parent_phase2_ckpt205"
DATASET_DIR="${WORK_DIR}/dataset"

echo "[2/4] Launching Exact-Context Chronological MLR-Elite SFT (arXiv:2611.33102v2, seed=42)..."
PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/scripts/stage2" \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  torchrun --nproc_per_node=2 \
    "${REPO_ROOT}/scripts/stage2/train_chronological_mlr_sft.py" \
    "${REPO_ROOT}/configs/ml_scientist_mlr_elite_sft.yaml" \
    --model_name_or_path "${BASE_MODEL}" \
    --dataset "${DATASET_DIR}" \
    --init-adapter-dir "${INIT_DIR}" \
    --expected-init-adapter-sha256 "${INIT_SHA}" \
    --ce-chunk-size 512 \
    --moe-token-chunk 4096 \
    --output_dir "${OUT_DIR}" \
    --report_to none

FINAL_CKPT="$(ls -d "${OUT_DIR}"/checkpoint-* | sort -V | tail -n 1)"
echo "[3/4] Exporting release-direct all-MXFP8 checkpoint from ${FINAL_CKPT}..."
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/scripts/stage2/export_inkling2_expert_lora_mxfp8.py" \
  --adapter-dir "${FINAL_CKPT}" \
  --release-base "${BASE_MODEL}" \
  --output-dir "${MXFP8_DIR}"

echo "[4/4] Done. Exported MXFP8 checkpoint at ${MXFP8_DIR}"
