#!/usr/bin/env bash
# Post-RL Exact-Context Reward-Filtered Chronological MLR (arXiv:2611.33102v2, Astra Audit #60)
# - Warm-starts 404.1M Expert+Attn LoRA r=16 directly from pinned Phase-2 Champion checkpoint-205 (73c4e1b7...)
# - Replays committed Round-2 TailRL rollouts (Steps 1..MAX_STEP) in strict chronological step order
# - Exact archived prompt_token_ids + completion token_ids (compatible prefixes combined, zero context drift)
# - Exact 90% replay / 5% Phase-2 Autofit / 5% Phase-2 Standalone global token-weighted loss per step
# - 5e-6 peak LR, 4-step linear warmup, constant thereafter, wd=0.0, clip=1.0, saves at halfway + final
# - Release-direct All-MXFP8 export + GPU0/GPU1 parity + matched @3072 real-20 (3 seeds) + GSM8K-100
set -euo pipefail

MODE="${MODE:-B}"
MAX_STEP="${MAX_STEP:-128}"
RUN_NAME="${RUN_NAME:-stage2_mlr_${MODE}_exact_s${MAX_STEP}_r16_fsdp2}"
DATA_DIR="/home/keith/halo-scratch/sft_gold/${RUN_NAME}_dataset"
YAML="/home/keith/halo-scratch/sft_runs/${RUN_NAME}.yaml"
OUT_DIR="/home/keith/halo-scratch/sft_runs/${RUN_NAME}_run1"
MXFP8_DIR="/home/keith/halo-scratch/models/Inkling-2-Mini-${RUN_NAME}_mxfp8"
EVAL_DIR="/home/keith/halo-scratch/evals/${RUN_NAME}"
RELEASE_BASE="/home/keith/halo-scratch/models/Inkling-2-Mini"
INIT_ADAPTER_DIR="/home/keith/halo-scratch/sft_runs/phase2_champion_option_b_wcv4_r16_ep1_fsdp2_run1/checkpoint-205"
INIT_ADAPTER_SHA="73c4e1b7ee3612e209973da6f774b02d8d764cea990f9f29963993e66c84f37a"
VLLM_IMG="vllm/vllm-openai:inkling-2-mini@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"

mkdir -p /home/keith/halo-scratch/sft_runs "${EVAL_DIR}/real20_t3072"

cleanup() {
  docker rm -f vllm-eval-gpu0 vllm-eval-gpu1 >/dev/null 2>&1 || true
}
trap cleanup EXIT
cleanup

if [[ "${SKIP_BUILD:-0}" != "1" || ! -f "${DATA_DIR}/mlr_build_summary.json" ]]; then
echo "[$(date -u +%FT%TZ)] === STEP 0: Build Exact-Context Step-Aligned Chronological MLR-${MODE} Dataset (Steps 1..${MAX_STEP}) ==="
docker run --rm \
  -v /home/keith/halo-private:/workspace:ro \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -w /workspace -e PYTHONPATH=/workspace:/home/keith/halo-scratch/scripts/stage2_audit14 \
  halo:blackwell-1.3.0 \
  python3 /home/keith/halo-scratch/scripts/stage2_audit14/build_chronological_mlr_dataset.py \
    --mode "${MODE}" \
    --max-step "${MAX_STEP}" \
    --output-dir "${DATA_DIR}" \
    --replay-weight 0.90 \
    --autofit-weight 0.05 \
    --standalone-weight 0.05 \
    --seed 42 \
  | tee "${EVAL_DIR}/build_dataset.log"
else
  echo "[$(date -u +%FT%TZ)] === STEP 0: Reusing verified dataset at ${DATA_DIR} ==="
fi

read -r TOTAL_STEPS GRAD_ACCUM HALF_STEPS < <(
  python3 -c "
import json
s = json.load(open('${DATA_DIR}/mlr_build_summary.json'))['layout']
tot = int(s['num_steps'])
ga = int(s['grad_accum_steps'])
half = tot // 2
print(tot, ga, half)
"
)
echo "[$(date -u +%FT%TZ)] Layout locked: TOTAL_STEPS=${TOTAL_STEPS} GRAD_ACCUM=${GRAD_ACCUM} HALF_STEPS=${HALF_STEPS}"

cat > "${YAML}" <<YAML_EOF
# Post-RL Exact-Context Chronological MLR-${MODE} (arXiv:2611.33102v2, Astra Audit #60)
# Warm-started from Phase-2 Champion checkpoint-205 (404.1M Expert+Attn LoRA r=16, alpha=32)

model_name_or_path: /home/keith/halo-scratch/models/Inkling-2-Mini-bf16
pad_token: "<|endoftext|>"

expert_parallel_size: 1
fsdp_shard_ep1_experts: true
fsdp_reshard_after_forward: true
frozen_quantized_experts: false
moe_balancing: none

use_peft: true
lora_r: 16
lora_alpha: 32
lora_dropout: 0.0
lora_target_modules:
  - q_proj.linear
  - k_proj.linear
  - v_proj.linear
  - relative_position_bias.linear
  - o_proj.linear
  - gate_up_proj
  - down_proj

dataset: ${DATA_DIR}
train_on_completions_only: true
assistant_message_template: "<|message_model|>"
packing: true
max_length: 32768

per_device_train_batch_size: 1
per_device_eval_batch_size: 1
gradient_accumulation_steps: ${GRAD_ACCUM}
num_train_epochs: 1.0
learning_rate: 5.0e-06
lr_scheduler_type: constant_with_warmup
warmup_steps: 4
adam_beta2: 0.95
weight_decay: 0.0
max_grad_norm: 1.0
bf16: true
optim: adamw_torch_fused
average_tokens_across_devices: true
gradient_checkpointing: true
gradient_checkpointing_kwargs:
  use_reentrant: true
seed: 42
dataloader_num_workers: 2
remove_unused_columns: false

output_dir: ${OUT_DIR}
eval_on_start: true
eval_strategy: steps
eval_steps: ${HALF_STEPS}
save_strategy: steps
save_steps: ${HALF_STEPS}
save_only_model: true
save_total_limit: 4
logging_steps: 1
logging_first_step: true
report_to: none
YAML_EOF

echo "[$(date -u +%FT%TZ)] === STEP 1: Launch Exact-Context Chronological MLR-${MODE} (${TOTAL_STEPS} steps, grad_accum=${GRAD_ACCUM}) ==="
docker run --rm --gpus all --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -w /workspace -e PYTHONPATH=/workspace:/home/keith/halo-scratch/scripts/stage2_audit14 \
  halo:blackwell-1.3.0 \
  torchrun --nproc_per_node=2 --master_port=29557 \
    /home/keith/halo-scratch/scripts/stage2_audit14/train_chronological_mlr_sft.py \
    "${YAML}" \
    --init-adapter-dir "${INIT_ADAPTER_DIR}" \
    --expected-init-adapter-sha256 "${INIT_ADAPTER_SHA}" \
    --ce-chunk-size 512 \
    --moe-token-chunk 4096 \
    --output_dir="${OUT_DIR}" \
  > "${OUT_DIR}.train.log" 2>&1

echo "[$(date -u +%FT%TZ)] TRAINING COMPLETE! Summary:"
grep -E "MLR AUDIT|MLR STEP|MLR EXACT|Saved|'loss'|'eval_loss'" "${OUT_DIR}.train.log" | tail -n 35 || true

CKPT_DIR="${OUT_DIR}/checkpoint-${TOTAL_STEPS}"
if [[ ! -f "${CKPT_DIR}/adapter_model.safetensors" ]]; then
  echo "FAIL-CLOSED ERROR: Missing expected final checkpoint ${CKPT_DIR}/adapter_model.safetensors!"
  ls -la "${OUT_DIR}" || true
  exit 1
fi
ADAPTER_SHA="$(sha256sum "${CKPT_DIR}/adapter_model.safetensors" | awk '{print $1}')"
echo "[$(date -u +%FT%TZ)] PINNED FINAL CHECKPOINT VERIFIED: ${CKPT_DIR} (sha256=${ADAPTER_SHA})"
printf '%s  %s\n' "${ADAPTER_SHA}" "${CKPT_DIR}/adapter_model.safetensors" > "${EVAL_DIR}/pinned_checkpoint.sha256"

echo "[$(date -u +%FT%TZ)] === STEP 2: Release-Direct All-MXFP8 Export ==="
docker run --rm \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -w /workspace -e PYTHONPATH=/workspace \
  halo:blackwell-1.3.0 \
  python3 /home/keith/halo-scratch/scripts/stage2_audit14/export_inkling2_expert_lora_mxfp8.py \
    --adapter-dir "${CKPT_DIR}" \
    --release-base "${RELEASE_BASE}" \
    --output-dir "${MXFP8_DIR}" \
  > "${EVAL_DIR}/export_mxfp8.log" 2>&1
tail -n 20 "${EVAL_DIR}/export_mxfp8.log"

echo "[$(date -u +%FT%TZ)] === STEP 3: Start 2x vLLM MXFP8 Replicas + GPU0/GPU1 Forced-Continuation Parity ==="
wait_vllm() {
  local name="$1"; local port="$2"
  for i in $(seq 1 120); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      echo "ERROR: $name exited early!"; docker logs --tail 60 "$name" || true; exit 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[$(date -u +%FT%TZ)] $name (:${port}) READY after $((i*5))s"; return 0
    fi
    sleep 5
  done
  exit 1
}

docker run -d --name vllm-eval-gpu0 --gpus '"device=0"' --network host --ipc=host \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch:ro \
  -v /home/keith/halo-scratch/vllm-cache:/root/.cache/vllm \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  "$VLLM_IMG" \
  "$MXFP8_DIR" --host 127.0.0.1 --port 8796 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 49152 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser inkling --reasoning-parser inkling >/dev/null

docker run -d --name vllm-eval-gpu1 --gpus '"device=1"' --network host --ipc=host \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch:ro \
  -v /home/keith/halo-scratch/vllm-cache:/root/.cache/vllm \
  -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
  "$VLLM_IMG" \
  "$MXFP8_DIR" --host 127.0.0.1 --port 8798 \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 49152 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser inkling --reasoning-parser inkling >/dev/null

wait_vllm vllm-eval-gpu0 8796
wait_vllm vllm-eval-gpu1 8798

docker run --rm --network host \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -w /workspace -e PYTHONPATH=/workspace \
  halo:blackwell-1.3.0 \
  python3 /home/keith/halo-scratch/scripts/stage2_audit14/check_mxfp8_forced_parity.py \
    --endpoint "mlr_gpu0=http://127.0.0.1:8796/v1|${MXFP8_DIR}" \
    --endpoint "mlr_gpu1=http://127.0.0.1:8798/v1|${MXFP8_DIR}" \
    --output "${EVAL_DIR}/mlr_worker_parity.json"

echo "[$(date -u +%FT%TZ)] === STEP 4: Matched @3072 Standalone real-20 (GPU 0, 3 seeds) + GSM8K-100 (GPU 1) ==="
docker run --rm --network host --privileged \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -v /home/keith/venvs:/home/keith/venvs:ro \
  -w /workspace -e PYTHONPATH=/workspace \
  halo:blackwell-1.3.0 python3 /workspace/scripts/eval_ml_scientist.py \
    --model "${MXFP8_DIR}" \
    --base-url "http://127.0.0.1:8796/v1" \
    --training-config /workspace/configs/ml_scientist_gh_sdpg_smoke.yaml \
    --suite real \
    --manifest /home/keith/halo-scratch/eval_datasets/real_world/manifest.json \
    --seeds 3 \
    --eval-seed-base 42 \
    --max-turns 12 \
    --temperature 0.6 \
    --top-p 0.95 \
    --max-tokens 3072 \
    --sandbox-backend local_venv \
    --sandbox-python /home/keith/venvs/ml_sandbox/bin/python \
    --python-timeout 30 \
    --max-workers 4 \
    --output "${EVAL_DIR}/real20_t3072/summary.json" \
    --trajectories-out "${EVAL_DIR}/real20_t3072/summary.trajectories.jsonl" \
  > "${EVAL_DIR}/real20_t3072/eval.log" 2>&1 &
P1=$!

docker run --rm --network host \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -w /workspace -e PYTHONPATH=/workspace -e HF_HOME=/home/keith/halo-scratch/hf \
  halo:blackwell-1.3.0 python3 /home/keith/halo-scratch/scripts/eval_general_capabilities.py \
    --model "${MXFP8_DIR}" --base-url http://127.0.0.1:8798/v1 --gsm8k-n 100 \
    --output "${EVAL_DIR}/general_canary.json" > "${EVAL_DIR}/general_canary.log" 2>&1 &
P2=$!

RC1=0; RC2=0
wait "$P1" || RC1=$?
wait "$P2" || RC2=$?
echo "[$(date -u +%FT%TZ)] Eval DONE: real20_t3072 rc=${RC1}, general_canary rc=${RC2}"
[ "$RC1" -eq 0 ] && [ "$RC2" -eq 0 ]

chmod -R a+rX "${EVAL_DIR}" 2>/dev/null || true
echo "[$(date -u +%FT%TZ)] === CHRONOLOGICAL MLR-${MODE} + MXFP8 EXPORT + MATCHED @3072 EVAL COMPLETE! ==="
