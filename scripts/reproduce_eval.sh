#!/usr/bin/env bash
# Single-command judge reproduction script for Halo Competition (ft-inkling).
# Zero API tokens and zero pip installs required on the public Halo image.
#
# Usage:
#   bash scripts/reproduce_eval.sh --model thinkingmachines/Inkling-2-Mini --seeds 3 --out-dir /tmp/eval_base
#   bash scripts/reproduce_eval.sh --model keithtyser/inkling-2-mini-mlr-elite --seeds 3 --out-dir /tmp/eval_mlr_elite
set -euo pipefail

MODEL="keithtyser/inkling-2-mini-mlr-elite"
SEEDS=3
MAX_TURNS=12
MAX_TOKENS=3072
PORT=8796
OUT_DIR="/tmp/halo_eval_repro"
EVAL_REPO="keithtyser/halo-eval-benchmarks"
EVAL_REVISION="main"
SANDBOX_BACKEND="local_venv"
ALLOW_UNSAFE_SANDBOX=0
SANDBOX_PYTHON=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --seeds) SEEDS="$2"; shift 2 ;;
    --max-turns) MAX_TURNS="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --eval-revision) EVAL_REVISION="$2"; shift 2 ;;
    --sandbox-backend) SANDBOX_BACKEND="$2"; shift 2 ;;
    --sandbox-python) SANDBOX_PYTHON="$2"; shift 2 ;;
    --allow-unsafe-sandbox) ALLOW_UNSAFE_SANDBOX=1; shift 1 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "${OUT_DIR}"
DATA_CACHE="${OUT_DIR}/eval_data_cache"

if [[ "${SANDBOX_BACKEND}" == "local_venv" ]]; then
  if ! command -v bwrap >/dev/null 2>&1 || ! bwrap --ro-bind / / --unshare-net -- true >/dev/null 2>&1; then
    if [[ "${ALLOW_UNSAFE_SANDBOX}" -eq 1 ]]; then
      echo "WARNING: bwrap isolation unavailable; falling back to local_venv_unsafe because --allow-unsafe-sandbox was set." >&2
      SANDBOX_BACKEND="local_venv_unsafe"
    else
      echo "ERROR: Bubblewrap (bwrap) namespace isolation is required for safe host-label confinement (y_test.npy)." >&2
      echo "Run inside a container with bwrap enabled, or pass --allow-unsafe-sandbox for trusted local smoke tests only." >&2
      exit 1
    fi
  fi
fi

if [[ -z "${SANDBOX_PYTHON}" ]]; then
  if [[ -x "/opt/ml_sandbox/bin/python" ]]; then
    SANDBOX_PYTHON="/opt/ml_sandbox/bin/python"
  elif [[ -x "/home/keith/venvs/ml_sandbox/bin/python" ]]; then
    SANDBOX_PYTHON="/home/keith/venvs/ml_sandbox/bin/python"
  else
    SANDBOX_PYTHON="$(command -v python3)"
  fi
fi

echo "[0/4] Verifying ML packages in sandbox Python (${SANDBOX_PYTHON})..."
"${SANDBOX_PYTHON}" -c "import numpy, scipy, pandas, sklearn, lightgbm, xgboost, catboost" || {
  echo "ERROR: Required tabular ML packages missing in ${SANDBOX_PYTHON}. Pass --sandbox-python <path>." >&2
  exit 1
}

echo "[1/4] Downloading public real-20 benchmark from https://huggingface.co/datasets/${EVAL_REPO} (rev=${EVAL_REVISION}, anonymous)..."
python3 - <<PY
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="${EVAL_REPO}",
    repo_type="dataset",
    revision="${EVAL_REVISION}",
    allow_patterns=["real_world_20/*"],
    local_dir="${DATA_CACHE}",
    token=False,
)
PY
MANIFEST="${DATA_CACHE}/real_world_20/manifest.json"
test -f "${MANIFEST}"

VLLM_PID=""
cleanup() {
  if [[ -n "${VLLM_PID}" ]] && kill -0 "${VLLM_PID}" 2>/dev/null; then
    kill "${VLLM_PID}" 2>/dev/null || true
    wait "${VLLM_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[2/4] Launching local vLLM server for ${MODEL} on 127.0.0.1:${PORT} (max_model_len=49152, gpu_mem=0.85)..."
if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
  echo "ERROR: Port ${PORT} is already in use. Pass --port <free_port>." >&2
  exit 1
fi
VLLM_ENFORCE_STRICT_TOOL_CALLING=0 vllm serve "${MODEL}" \
  --host 127.0.0.1 --port "${PORT}" \
  --tensor-parallel-size 1 --gpu-memory-utilization 0.85 --max-model-len 49152 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser inkling --reasoning-parser inkling \
  > "${OUT_DIR}/vllm.log" 2>&1 &
VLLM_PID=$!

for i in $(seq 1 240); do
  if ! kill -0 "${VLLM_PID}" 2>/dev/null; then
    echo "vLLM exited early. Log tail:" >&2
    tail -n 40 "${OUT_DIR}/vllm.log" >&2 || true
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "vLLM ready after $((i*3))s."
    break
  fi
  sleep 3
done
curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null
python3 - "${PORT}" "${MODEL}" <<'PY'
import json, sys, urllib.request
port, expected = sys.argv[1], sys.argv[2]
data = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=10).read().decode())
ids = [m.get("id") for m in data.get("data", [])]
assert expected in ids, f"Served model mismatch: expected {expected!r}, got {ids!r}"
print(f"Verified served model identity: {expected}")
PY

echo "[3/4] Running matched ${SEEDS}-seed evaluation on locked real-20 (${MAX_TURNS} turns, max_tokens=${MAX_TOKENS}, sandbox=${SANDBOX_BACKEND})..."
PYTHONPATH="${REPO_ROOT}" python3 "${REPO_ROOT}/scripts/eval_ml_scientist.py" \
  --model "${MODEL}" \
  --base-url "http://127.0.0.1:${PORT}/v1" \
  --suite real \
  --manifest "${MANIFEST}" \
  --seeds "${SEEDS}" \
  --eval-seed-base 42 \
  --max-turns "${MAX_TURNS}" \
  --temperature 0.6 \
  --top-p 0.95 \
  --max-tokens "${MAX_TOKENS}" \
  --sandbox-backend "${SANDBOX_BACKEND}" \
  --sandbox-python "${SANDBOX_PYTHON}" \
  --python-timeout 30 \
  --max-workers 4 \
  --output "${OUT_DIR}/summary.json" \
  --trajectories-out "${OUT_DIR}/trajectories.jsonl"

echo "[4/4] Verifying complete episode coverage and zero infrastructure faults..."
python3 - "${OUT_DIR}/summary.json" "${SEEDS}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1], encoding="utf-8"))
seeds = int(sys.argv[2])
s = r["overall"]
expected_eps = 20 * seeds
assert r["num_tasks"] == 20, f"Expected 20 tasks, got {r['num_tasks']}"
assert r["eval_seed_base"] == 42, f"Expected eval_seed_base=42, got {r['eval_seed_base']}"
assert s["num_seeds"] == seeds, f"Expected {seeds} seeds, got {s['num_seeds']}"
assert s["num_episodes"] == expected_eps, f"Expected {expected_eps} episodes, got {s['num_episodes']}"
assert s["scored_episode_count"] == expected_eps, f"Expected {expected_eps} scored episodes, got {s['scored_episode_count']}"
assert s["infra_error_count"] == 0, f"Non-zero infra errors: {s['infra_error_count']}"
assert len(r["by_task"]) == 20, f"Expected 20 by_task entries, got {len(r['by_task'])}"
assert all(len(t["mean_skill_reward"]["per_seed"]) == seeds for t in r["by_task"].values())
print(
    f"VERIFIED COMPLETE ({expected_eps}/{expected_eps} episodes, 0 infra faults): "
    f"mean_skill_reward={s['mean_skill_reward']['mean']:.4f}, "
    f"valid_rate={s['valid_submission_rate']['mean']*100:.1f}%"
)
PY
echo "Done. Summary written to ${OUT_DIR}/summary.json"
