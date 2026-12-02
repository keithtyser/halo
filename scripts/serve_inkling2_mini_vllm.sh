#!/usr/bin/env bash
# Start/stop upstream vllm/vllm-openai:inkling-2-mini for Inkling-2-Mini GRPO rollout_adapter_sync.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:inkling-2-mini}"
CONTAINER_NAME="${CONTAINER_NAME:-halo-inkling2-mini-vllm}"
HALO_SCRATCH="${HALO_SCRATCH:-/home/keith/halo-scratch}"
HALO_SCRATCH="${HALO_SCRATCH%/}"
VLLM_MODEL="${VLLM_MODEL:-${HALO_SCRATCH}/models/Inkling-2-Mini}"
VLLM_MODEL="${VLLM_MODEL%/}"
VLLM_PORT="${VLLM_PORT:-8100}"
VLLM_HOST="${VLLM_HOST:-127.0.0.1}"
VLLM_CUDA_DEVICES="${VLLM_CUDA_DEVICES:-1}"
VLLM_TP="${VLLM_TP:-1}"
VLLM_GPU_MEM="${VLLM_GPU_MEM:-0.85}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-32768}"
VLLM_MAX_LORA_RANK="${VLLM_MAX_LORA_RANK:-32}"
VLLM_MAX_LORAS="${VLLM_MAX_LORAS:-4}"
VLLM_MAX_CPU_LORAS="${VLLM_MAX_CPU_LORAS:-4}"
VLLM_LOGPROBS_MODE="${VLLM_LOGPROBS_MODE:-processed_logprobs}"
VLLM_CACHE_DIR="${VLLM_CACHE_DIR:-${HALO_SCRATCH}/vllm-cache}"
VLLM_ADAPTER_DIR="${VLLM_ADAPTER_DIR:-${HALO_SCRATCH}/adapters-vllm-${VLLM_PORT}}"
HF_HOME="${HF_HOME:-${HALO_SCRATCH}/hf}"
VLLM_SERVED_MODEL_NAME="${VLLM_SERVED_MODEL_NAME:-}"
VLLM_EXTRA_ARGS="${VLLM_EXTRA_ARGS:-}"
VLLM_WAIT_READY="${VLLM_WAIT_READY:-1}"
VLLM_WAIT_TIMEOUT="${VLLM_WAIT_TIMEOUT:-300}"
VLLM_ENABLE_DSPARK="${VLLM_ENABLE_DSPARK:-0}"
VLLM_PATCH_DIR="${VLLM_PATCH_DIR:-${SCRIPT_DIR}/vllm_patches}"

HEALTH_HOST="${VLLM_HOST}"
if [[ "${HEALTH_HOST}" == "0.0.0.0" || "${HEALTH_HOST}" == "::" ]]; then
  HEALTH_HOST="127.0.0.1"
fi
HEALTH_URL="http://${HEALTH_HOST}:${VLLM_PORT}/health"

usage() {
  cat <<USAGE
Usage: $(basename "$0") <start|stop|restart|status|health|logs> [extra args...]

Manages the vllm/vllm-openai:inkling-2-mini rollout server for Inkling-2-Mini adapter sync.

Configurable environment variables (defaults):
  VLLM_IMAGE             ${VLLM_IMAGE}
  CONTAINER_NAME         ${CONTAINER_NAME}
  HALO_SCRATCH           ${HALO_SCRATCH}
  VLLM_MODEL             ${VLLM_MODEL}
  VLLM_PORT              ${VLLM_PORT}
  VLLM_HOST              ${VLLM_HOST} (loopback-only by default to isolate dev/adapter endpoints)
  VLLM_CUDA_DEVICES      ${VLLM_CUDA_DEVICES}
  VLLM_TP                ${VLLM_TP}
  VLLM_GPU_MEM           ${VLLM_GPU_MEM}
  VLLM_MAX_MODEL_LEN     ${VLLM_MAX_MODEL_LEN}
  VLLM_MAX_LORA_RANK     ${VLLM_MAX_LORA_RANK}
  VLLM_MAX_LORAS         ${VLLM_MAX_LORAS}
  VLLM_MAX_CPU_LORAS     ${VLLM_MAX_CPU_LORAS}
  VLLM_LOGPROBS_MODE     ${VLLM_LOGPROBS_MODE}
  VLLM_CACHE_DIR         ${VLLM_CACHE_DIR}
  VLLM_ADAPTER_DIR       ${VLLM_ADAPTER_DIR}
  HF_HOME                ${HF_HOME}
  VLLM_SERVED_MODEL_NAME (unset -> uses VLLM_MODEL so served_base matches --model_name_or_path)
  VLLM_EXTRA_ARGS        (additional flags appended to vllm serve)
  VLLM_WAIT_READY        ${VLLM_WAIT_READY} (1=wait for /health on start, 0=return immediately)
  VLLM_WAIT_TIMEOUT      ${VLLM_WAIT_TIMEOUT} (seconds)
USAGE
}

container_state() {
  local state
  if state="$(docker inspect --format '{{.State.Status}}' "${CONTAINER_NAME}" 2>/dev/null)" && [[ -n "${state}" ]]; then
    printf '%s\n' "${state}"
  else
    printf 'absent\n'
  fi
}

is_healthy() {
  curl -sf --max-time 3 "${HEALTH_URL}" >/dev/null 2>&1
}

verify_running_container() {
  local running_image running_image_id expected_image_id
  running_image="$(docker inspect --format '{{.Config.Image}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
  running_image_id="$(docker inspect --format '{{.Image}}' "${CONTAINER_NAME}" 2>/dev/null || true)"
  expected_image_id="$(docker image inspect --format '{{.Id}}' "${VLLM_IMAGE}" 2>/dev/null || true)"

  local running_model="" running_port="" running_dspark="0"
  local args=()
  mapfile -t args < <(docker inspect --format '{{range .Args}}{{println .}}{{end}}' "${CONTAINER_NAME}" 2>/dev/null || true)

  local i=0
  if (( ${#args[@]} > 0 )) && [[ "${args[0]}" == "serve" ]]; then
    i=1
  fi
  if (( i < ${#args[@]} )) && [[ "${args[$i]}" != -* ]]; then
    running_model="${args[$i]}"
    ((i += 1))
  fi
  while (( i < ${#args[@]} )); do
    local arg="${args[$i]}"
    case "${arg}" in
      --model)
        if (( i + 1 < ${#args[@]} )); then
          running_model="${args[$((i + 1))]}"
          ((i += 1))
        fi
        ;;
      --model=*)
        running_model="${arg#--model=}"
        ;;
      --port)
        if (( i + 1 < ${#args[@]} )); then
          running_port="${args[$((i + 1))]}"
          ((i += 1))
        fi
        ;;
      --port=*)
        running_port="${arg#--port=}"
        ;;
      --speculative-config|--speculative-config=*)
        running_dspark="1"
        ;;
    esac
    ((i += 1))
  done
  running_model="${running_model%/}"

  local mismatches=()
  if [[ "${running_dspark}" != "${VLLM_ENABLE_DSPARK}" ]]; then
    mismatches+=("dspark=${running_dspark} (expected ${VLLM_ENABLE_DSPARK})")
  fi
  if [[ "${running_image}" != "${VLLM_IMAGE}" ]] && { [[ -z "${expected_image_id}" ]] || [[ "${running_image_id}" != "${expected_image_id}" ]]; }; then
    mismatches+=("image (running=${running_image:-<unknown>}, expected=${VLLM_IMAGE})")
  fi
  if [[ "${running_model}" != "${VLLM_MODEL}" ]]; then
    mismatches+=("model (running=${running_model:-<unknown>}, expected=${VLLM_MODEL})")
  fi
  if [[ "${running_port}" != "${VLLM_PORT}" ]]; then
    mismatches+=("port (running=${running_port:-<unknown>}, expected=${VLLM_PORT})")
  fi

  if (( ${#mismatches[@]} > 0 )); then
    echo "ERROR: running container ${CONTAINER_NAME} does not match requested configuration: ${mismatches[*]}. Run '$0 restart' to recreate it." >&2
    return 1
  fi

  if is_healthy; then
    echo "Container ${CONTAINER_NAME} is already running and healthy (image=${VLLM_IMAGE}, model=${VLLM_MODEL}, url=http://${HEALTH_HOST}:${VLLM_PORT})."
    return 0
  fi

  if [[ "${VLLM_WAIT_READY}" == "1" ]]; then
    wait_ready
    return $?
  fi

  echo "ERROR: container ${CONTAINER_NAME} is running with matching config, but ${HEALTH_URL} is not healthy yet. Check '$0 status' or '$0 logs --tail 50'." >&2
  return 1
}

wait_ready() {
  local deadline=$((SECONDS + VLLM_WAIT_TIMEOUT))
  echo "Waiting for ${CONTAINER_NAME} at ${HEALTH_URL} (timeout ${VLLM_WAIT_TIMEOUT}s)..."
  while (( SECONDS < deadline )); do
    local state
    state="$(container_state)"
    if [[ "${state}" != "running" ]]; then
      echo "ERROR: container ${CONTAINER_NAME} exited (state=${state}). Last logs:" >&2
      docker logs --tail 50 "${CONTAINER_NAME}" >&2 || true
      return 1
    fi
    if is_healthy; then
      echo "Ready: ${CONTAINER_NAME} serving ${VLLM_MODEL} on http://${HEALTH_HOST}:${VLLM_PORT} (GPU ${VLLM_CUDA_DEVICES})"
      echo "Adapter dir: ${VLLM_ADAPTER_DIR}"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: timed out after ${VLLM_WAIT_TIMEOUT}s waiting for ${HEALTH_URL}. Last logs:" >&2
  docker logs --tail 50 "${CONTAINER_NAME}" >&2 || true
  return 1
}

cmd_start() {
  local state
  state="$(container_state)"
  if [[ "${state}" == "running" ]]; then
    verify_running_container
    return $?
  fi
  if [[ "${state}" != "absent" ]]; then
    docker rm -f "${CONTAINER_NAME}" >/dev/null
  fi

  if [[ "${VLLM_MODEL}" == /* && ! -d "${VLLM_MODEL}" ]]; then
    echo "ERROR: local model directory not found: ${VLLM_MODEL}" >&2
    return 1
  fi

  mkdir -p "${VLLM_CACHE_DIR}" "${VLLM_ADAPTER_DIR}" "${HF_HOME}"

  local docker_args=(
    run -d
    --name "${CONTAINER_NAME}"
    --gpus all
    --ipc=host
    --network=host
    -e "CUDA_VISIBLE_DEVICES=${VLLM_CUDA_DEVICES}"
    -e "VLLM_ALLOW_RUNTIME_LORA_UPDATING=True"
    -e "VLLM_ENFORCE_STRICT_TOOL_CALLING=0"
    -e "VLLM_SERVER_DEV_MODE=1"
    -e "VLLM_CACHE_ROOT=/root/.cache/vllm"
    -e "HF_HOME=/root/.cache/huggingface"
    -v "${HALO_SCRATCH}:${HALO_SCRATCH}"
    -v "${VLLM_CACHE_DIR}:/root/.cache/vllm"
    -v "${HF_HOME}:/root/.cache/huggingface"
  )

  if [[ -n "${HF_TOKEN:-}" ]]; then
    docker_args+=(-e "HF_TOKEN=${HF_TOKEN}")
  fi
  if [[ "${VLLM_ADAPTER_DIR}" != "${HALO_SCRATCH}"/* && "${VLLM_ADAPTER_DIR}" != "${HALO_SCRATCH}" ]]; then
    docker_args+=(-v "${VLLM_ADAPTER_DIR}:${VLLM_ADAPTER_DIR}")
  fi
  if [[ "${VLLM_MODEL}" == /* && "${VLLM_MODEL}" != "${HALO_SCRATCH}"/* && "${VLLM_MODEL}" != "${HALO_SCRATCH}" ]]; then
    docker_args+=(-v "${VLLM_MODEL}:${VLLM_MODEL}:ro")
  fi
  if [[ -d "${REPO_ROOT}/jinja-templates" ]]; then
    docker_args+=(-v "${REPO_ROOT}/jinja-templates:/jinja-templates:ro")
  fi
  if [[ "${VLLM_ENABLE_DSPARK}" == "1" ]]; then
    docker_args+=(
      -v "${VLLM_PATCH_DIR}:/opt/halo_vllm_patches:ro"
      -e "PYTHONPATH=/opt/halo_vllm_patches"
      -e "ENABLE_DSPARK_SM120_PATCH=1"
    )
  fi

  local serve_args=(
    "${VLLM_MODEL}"
    --host "${VLLM_HOST}"
    --port "${VLLM_PORT}"
    --tensor-parallel-size "${VLLM_TP}"
    --gpu-memory-utilization "${VLLM_GPU_MEM}"
    --max-model-len "${VLLM_MAX_MODEL_LEN}"
    --enable-lora
    --max-lora-rank "${VLLM_MAX_LORA_RANK}"
    --max-loras "${VLLM_MAX_LORAS}"
    --max-cpu-loras "${VLLM_MAX_CPU_LORAS}"
    --return-tokens-as-token-ids
    --logprobs-mode "${VLLM_LOGPROBS_MODE}"
    --enable-prefix-caching
    --enable-auto-tool-choice
    --tool-call-parser inkling
    --reasoning-parser inkling
  )

  if [[ "${VLLM_ENABLE_DSPARK}" == "1" ]]; then
    serve_args+=(--speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"probabilistic"}')
  fi
  if [[ -n "${VLLM_SERVED_MODEL_NAME}" ]]; then
    serve_args+=(--served-model-name "${VLLM_SERVED_MODEL_NAME}")
  fi
  if [[ -n "${VLLM_EXTRA_ARGS}" ]]; then
    local extra_args=()
    read -r -a extra_args <<< "${VLLM_EXTRA_ARGS}"
    serve_args+=("${extra_args[@]}")
  fi
  if (( $# > 0 )); then
    serve_args+=("$@")
  fi

  echo "Starting ${CONTAINER_NAME} (${VLLM_IMAGE}) on GPU ${VLLM_CUDA_DEVICES}, ${VLLM_HOST}:${VLLM_PORT}..."
  docker "${docker_args[@]}" "${VLLM_IMAGE}" "${serve_args[@]}" >/dev/null

  if [[ "${VLLM_WAIT_READY}" == "1" ]]; then
    wait_ready
  else
    echo "Started ${CONTAINER_NAME} (VLLM_WAIT_READY=0); check with '$0 status' or '$0 logs -f'."
  fi
}

cmd_stop() {
  local state
  state="$(container_state)"
  if [[ "${state}" == "absent" ]]; then
    echo "Container ${CONTAINER_NAME} is not present."
    return 0
  fi
  echo "Stopping ${CONTAINER_NAME} (state=${state})..."
  docker rm -f "${CONTAINER_NAME}" >/dev/null
  echo "Stopped and removed ${CONTAINER_NAME}."
}

cmd_status() {
  local state
  state="$(container_state)"
  echo "container=${CONTAINER_NAME} state=${state} url=http://${HEALTH_HOST}:${VLLM_PORT} gpu=${VLLM_CUDA_DEVICES}"
  if [[ "${state}" == "running" ]]; then
    if is_healthy; then
      echo "health=ok (${HEALTH_URL})"
      return 0
    fi
    echo "health=not-ready (${HEALTH_URL})"
    return 1
  fi
  return 1
}

cmd_health() {
  if is_healthy; then
    echo "ok"
    return 0
  fi
  echo "unhealthy" >&2
  return 1
}

cmd_logs() {
  docker logs "$@" "${CONTAINER_NAME}"
}

case "${1:-}" in
  start)
    shift
    cmd_start "$@"
    ;;
  stop)
    cmd_stop
    ;;
  restart)
    shift
    cmd_stop
    cmd_start "$@"
    ;;
  status)
    cmd_status
    ;;
  health)
    cmd_health
    ;;
  logs)
    shift
    cmd_logs "$@"
    ;;
  -h|--help|"")
    usage
    [[ -n "${1:-}" ]]
    ;;
  *)
    echo "Unknown command: $1" >&2
    usage >&2
    exit 2
    ;;
esac
