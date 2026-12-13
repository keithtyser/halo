#!/usr/bin/env bash
set -euo pipefail

VLLM_IMG="vllm/vllm-openai:inkling-2-mini@sha256:c2dc759f5984f69c1e2418c6af7c26eb756f5ed2a8934c768ae1253645d1449e"
MLR_ELITE="/home/keith/halo-scratch/models/Inkling-2-Mini-stage2_mlr_elite_exact_s128_r16_fsdp2_mxfp8"
BASE_MODEL="/home/keith/halo-scratch/models/Inkling-2-Mini"
SCRIPT="/home/keith/halo-scratch/scripts/stage2_audit14/eval_pure_inkling_tts.py"
LOG_MASTER="/home/keith/halo-scratch/logs/overnight_tts_k6_and_base.log"

mkdir -p /home/keith/halo-scratch/logs
mkdir -p /home/keith/halo-scratch/evals/pure_inkling_tts_mlrelite_k6_t24
mkdir -p /home/keith/halo-scratch/evals/pure_inkling_tts_base_k6_t24

wait_vllm() {
  local name="$1"; local port="$2"
  for i in $(seq 1 180); do
    if ! docker ps --format '{{.Names}}' | grep -qx "$name"; then
      echo "[$(date -u +%FT%TZ)] ERROR: $name exited early!"
      docker logs --tail 40 "$name" || true
      exit 1
    fi
    if curl -fsS "http://127.0.0.1:${port}/health" >/dev/null 2>&1; then
      echo "[$(date -u +%FT%TZ)] $name (:${port}) READY after $((i*5))s"
      return 0
    fi
    sleep 5
  done
  echo "[$(date -u +%FT%TZ)] ERROR: $name timed out waiting for health"
  exit 1
}

start_vllm_pair() {
  local model_dir="$1"
  docker rm -f vllm-tts-gpu0 vllm-tts-gpu1 >/dev/null 2>&1 || true
  docker run -d --name vllm-tts-gpu0 --gpus '"device=0"' --network host --ipc=host \
    -v /home/keith/halo-scratch:/home/keith/halo-scratch:ro \
    -v /home/keith/halo-scratch/vllm-cache:/root/.cache/vllm \
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
    "$VLLM_IMG" \
    "$model_dir" --host 127.0.0.1 --port 8796 \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.88 --max-model-len 65536 \
    --enable-prefix-caching --enable-auto-tool-choice \
    --tool-call-parser inkling --reasoning-parser inkling >/dev/null

  docker run -d --name vllm-tts-gpu1 --gpus '"device=1"' --network host --ipc=host \
    -v /home/keith/halo-scratch:/home/keith/halo-scratch:ro \
    -v /home/keith/halo-scratch/vllm-cache:/root/.cache/vllm \
    -e VLLM_ENFORCE_STRICT_TOOL_CALLING=0 \
    "$VLLM_IMG" \
    "$model_dir" --host 127.0.0.1 --port 8798 \
    --tensor-parallel-size 1 --gpu-memory-utilization 0.88 --max-model-len 65536 \
    --enable-prefix-caching --enable-auto-tool-choice \
    --tool-call-parser inkling --reasoning-parser inkling >/dev/null

  wait_vllm vllm-tts-gpu0 8796
  wait_vllm vllm-tts-gpu1 8798
}

echo "[$(date -u +%FT%TZ)] === STAGE A: MLR-Elite K=6 (24 turns, 120 eps, Live WC-v5) ==="
if ! curl -fsS "http://127.0.0.1:8796/health" >/dev/null 2>&1 || ! curl -fsS "http://127.0.0.1:8798/health" >/dev/null 2>&1; then
  start_vllm_pair "$MLR_ELITE"
fi

docker rm -f pure-inkling-tts-k6 >/dev/null 2>&1 || true
docker run --rm --name pure-inkling-tts-k6 --network host --privileged \
  --env-file /home/keith/halo-private/.env \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -v /home/keith/venvs:/home/keith/venvs:ro \
  -w /workspace -e PYTHONPATH=/workspace \
  -e WHITECIRCLE_MAX_EVENTS_PER_REQUEST=12 \
  -e WHITECIRCLE_CHUNK_DELAY_S=0.35 \
  halo:blackwell-1.3.0 python3 -u "$SCRIPT" \
    --model "$MLR_ELITE" \
    --base-urls "http://127.0.0.1:8796/v1,http://127.0.0.1:8798/v1" \
    --output-dir /home/keith/halo-scratch/evals/pure_inkling_tts_mlrelite_k6_t24 \
    --max-turns 24 --branches 6 --python-timeout 45 --workers-per-gpu 6 \
  > /home/keith/halo-scratch/evals/pure_inkling_tts_mlrelite_k6_t24/run.log 2>&1

echo "[$(date -u +%FT%TZ)] === STAGE A COMPLETE ==="
tail -n 35 /home/keith/halo-scratch/evals/pure_inkling_tts_mlrelite_k6_t24/run.log

echo "[$(date -u +%FT%TZ)] === STAGE B: Swapping vLLM to Inkling-2-Mini BASE ==="
start_vllm_pair "$BASE_MODEL"

echo "[$(date -u +%FT%TZ)] === STAGE B: Matched Inkling-2-Mini BASE K=6 (24 turns, 120 eps, Live WC-v5) ==="
docker rm -f pure-inkling-tts-base-k6 >/dev/null 2>&1 || true
docker run --rm --name pure-inkling-tts-base-k6 --network host --privileged \
  --env-file /home/keith/halo-private/.env \
  -v /home/keith/halo-private:/workspace \
  -v /home/keith/halo-scratch:/home/keith/halo-scratch \
  -v /home/keith/venvs:/home/keith/venvs:ro \
  -w /workspace -e PYTHONPATH=/workspace \
  -e WHITECIRCLE_MAX_EVENTS_PER_REQUEST=12 \
  -e WHITECIRCLE_CHUNK_DELAY_S=0.35 \
  halo:blackwell-1.3.0 python3 -u "$SCRIPT" \
    --model "$BASE_MODEL" \
    --base-urls "http://127.0.0.1:8796/v1,http://127.0.0.1:8798/v1" \
    --output-dir /home/keith/halo-scratch/evals/pure_inkling_tts_base_k6_t24 \
    --max-turns 24 --branches 6 --python-timeout 45 --workers-per-gpu 6 \
  > /home/keith/halo-scratch/evals/pure_inkling_tts_base_k6_t24/run.log 2>&1

echo "[$(date -u +%FT%TZ)] === STAGE B COMPLETE ==="
tail -n 35 /home/keith/halo-scratch/evals/pure_inkling_tts_base_k6_t24/run.log
echo "[$(date -u +%FT%TZ)] === ALL OVERNIGHT STAGES A + B DONE ==="
