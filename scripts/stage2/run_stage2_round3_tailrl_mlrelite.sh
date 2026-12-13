#!/usr/bin/env bash
# Stage-2 Round-3 Local wrx90 Architecture A Runner (Overnight Standalone Push on MLR-Elite MXFP8):
#   - 2x local Blackwell MXFP8 vLLM replicas (:8792 GPU 0, :8793 GPU 1) with --enable-sleep-mode (level=1)
#   - 2x DP2 FSDP2 ZeRO-3 Attention-Only LoopNull-Stiefel r=16 TailRL + Live White Circle v5 Veto Gate
#   - Strictly unseen 896-task Tier-2/3 curriculum (0 overlap with Round-2, real-20, or blind-31)
#   - 32 steps (~8h) -> finishes cleanly ~7:30 AM ET Fri Dec 11
set -euo pipefail

MODEL_DIR="/home/keith/halo-scratch/models/Inkling-2-Mini-stage2_mlr_elite_exact_s128_r16_fsdp2_mxfp8"
ADAPTER_DIR="/home/keith/halo-scratch/adapters-local-round3-tailrl-mlrelite"
CONFIG_YAML="/home/keith/halo-scratch/configs/ml_scientist_stage2_round3_tailrl_wcv5_on_mlrelite_32.yaml"
VLLM_IMAGE="vllm/vllm-openai:inkling-2-mini@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
VLLM_CACHE="/home/keith/halo-scratch/cache/vllm"
MASTER_PORT=29574

mkdir -p "${ADAPTER_DIR}" "${VLLM_CACHE}"

cleanup() {
  echo "[$(date -u +%FT%TZ)] Cleaning up local time-shared vLLM containers..."
  docker rm -f vllm-rl-gpu0 vllm-rl-gpu1 >/dev/null 2>&1 || true
}
trap cleanup EXIT

docker rm -f vllm-rl-gpu0 vllm-rl-gpu1 >/dev/null 2>&1 || true

start_vllm() {
  local name="$1"
  local gpu="$2"
  local port="$3"
  echo "[$(date -u +%FT%TZ)] Launching ${name} on GPU ${gpu} (127.0.0.1:${port}, sleep-mode enabled)..."
  docker run -d --name "${name}" \
    --gpus "\"device=${gpu}\"" \
    --network host \
    --ipc=host \
    -v "${MODEL_DIR}:${MODEL_DIR}:ro" \
    -v "${ADAPTER_DIR}:${ADAPTER_DIR}:ro" \
    -v "${VLLM_CACHE}:/root/.cache/vllm" \
    -e VLLM_CACHE_ROOT=/root/.cache/vllm \
    -e VLLM_ALLOW_RUNTIME_LORA_UPDATING=True \
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
    -e VLLM_SERVER_DEV_MODE=1 \
    "${VLLM_IMAGE}" \
    "${MODEL_DIR}" \
    --host 127.0.0.1 \
    --port "${port}" \
    --tensor-parallel-size 1 \
    --gpu-memory-utilization 0.80 \
    --max-model-len 32768 \
    --enable-sleep-mode \
    --enable-lora \
    --max-lora-rank 64 \
    --max-loras 4 \
    --max-cpu-loras 4 \
    --return-tokens-as-token-ids \
    --logprobs-mode processed_logprobs \
    --enable-prefix-caching \
    --enable-auto-tool-choice \
    --tool-call-parser inkling \
    --reasoning-parser inkling >/dev/null
}

start_vllm vllm-rl-gpu0 0 8792
start_vllm vllm-rl-gpu1 1 8793

wait_health() {
  local name="$1"
  local port="$2"
  for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[$(date -u +%FT%TZ)] ${name} (:${port}) READY after $((i*3))s!"
      return 0
    fi
    if ! docker ps --filter "name=^${name}$" --format '{{.Names}}' | grep -q "^${name}$"; then
      echo "ERROR: ${name} exited prematurely!" >&2
      docker logs --tail 80 "${name}" >&2 || true
      return 1
    fi
    sleep 3
  done
  echo "ERROR: ${name} timed out waiting for /health" >&2
  docker logs --tail 80 "${name}" >&2 || true
  return 1
}

wait_health vllm-rl-gpu0 8792
wait_health vllm-rl-gpu1 8793

echo "[$(date -u +%FT%TZ)] Putting both local vLLM replicas into level=1 sleep before DP2 trainer init..."
curl -sf -X POST "http://127.0.0.1:8792/sleep?level=1" >/dev/null
curl -sf -X POST "http://127.0.0.1:8793/sleep?level=1" >/dev/null
echo "  GPU0 is_sleeping: $(curl -sf http://127.0.0.1:8792/is_sleeping)"
echo "  GPU1 is_sleeping: $(curl -sf http://127.0.0.1:8793/is_sleeping)"
nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader

echo "[$(date -u +%FT%TZ)] Launching DP2 FSDP2 Round-3 TailRL + Live White Circle v5 on MLR-Elite (32 steps)..."
docker run --rm --gpus all --network host --ipc=host --privileged \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  --env-file /home/keith/halo-private/.env \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -v /home/keith/venvs:/home/keith/venvs:ro \
  -w /workspace \
  -e PYTHONPATH=/workspace \
  -e HF_HOME=/home/keith/halo-scratch/hf \
  -e WANDB_MODE=online \
  -e TORCH_NCCL_ASYNC_ERROR_HANDLING=1 \
  -e DIST_NCCL_TIMEOUT_MINUTES=60 \
  -e WHITECIRCLE_MAX_EVENTS_PER_REQUEST=12 \
  -e WHITECIRCLE_CHUNK_DELAY_S=0.35 \
  halo:blackwell-1.3.0 \
  torchrun --nproc_per_node=2 --master_port="${MASTER_PORT}" \
    /workspace/scripts/training/grpo_environmental_gh_sdpg.py \
    "${CONFIG_YAML}" \
    "$@"
