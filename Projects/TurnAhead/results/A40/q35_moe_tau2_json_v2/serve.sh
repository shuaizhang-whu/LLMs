#!/usr/bin/env bash
# User launches this script in tmux vllm; no model is loaded by prepare-only.
set -euo pipefail
source "/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_airline_retail_v1/runtime/scripts/qwen35_env.sh"
cd "$SPORK_CODEX_ROOT"
export SPORK_EXPERIMENT_PROFILE=qwen35_moe_airline_retail
case "${1:?origin or methods}" in
origin) spec=() ;;
methods) spec=(--speculative-config '{"method":"ngram","num_speculative_tokens":20,"prompt_lookup_max":20,"prompt_lookup_min":2}') ;;
*) exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES="$SPORK_Q35_DEVICES"
export CUDA_HOME="$SPORK_CODEX_ENV"
export CUDA_PATH="$CUDA_HOME"
export FLASHINFER_NVCC="$CUDA_HOME/bin/nvcc"
export NVCC_PREPEND_FLAGS="-I$SPORK_CODEX_ENV/lib/python3.12/site-packages/nvidia/curand/include"
export LD_LIBRARY_PATH="$SPORK_CODEX_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PATH="$SPORK_CODEX_ENV/bin:$PATH"
export VLLM_USE_V2_MODEL_RUNNER=0
# Native vLLM 0.29 rejects GDN batch invariance. The explicit reference profile
# installs reviewed worker-local arithmetic and still requires online gates.
export VLLM_BATCH_INVARIANT="$SPORK_Q35_BATCH_INVARIANT"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
"$SPORK_CODEX_ENV/bin/python" - "$SPORK_CHECK_PORT" "$SPORK_Q35_DEVICES" "$SPORK_Q35_TP" <<'PY'
import socket, subprocess, sys
devices = sys.argv[2].split(",")
if len(set(devices)) != len(devices) or len(devices) != int(sys.argv[3]):
    raise SystemExit("Visible GPU count must equal TP size, without duplicate devices")
with socket.socket() as sock:
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("127.0.0.1", int(sys.argv[1])))
result = subprocess.check_output(["nvidia-smi", "--id=" + sys.argv[2],
    "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"], text=True)
if any(int(row.split(",")[1]) > 2048 for row in result.splitlines()):
    raise SystemExit("Selected GPUs are occupied; choose free SPORK_Q35_DEVICES and matching SPORK_Q35_TP")
print("Selected GPUs:", result.strip())
PY
CUDA_VISIBLE_DEVICES='' "$SPORK_CODEX_ENV/bin/python" scripts/check_qwen35_experiment.py --local
mkdir -p "/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_tau2_json_v2/server_logs"
SPORK_Q35_LOG="$(mktemp "/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_tau2_json_v2/server_logs/server_${SPORK_Q35_PORT}_$(date +%Y%m%d_%H%M%S)_XXXXXX.log")"
printf 'Server log: %s\n' "$SPORK_Q35_LOG"
SPORK_Q35_ENGINE_EXTRA=()
if [[ "$SPORK_Q35_REFERENCE_GDN" == 1 ]]; then
    SPORK_Q35_ENGINE_EXTRA=(--enforce-eager --compilation-config '{"mode":0,"cudagraph_mode":0}')
fi
"$SPORK_CODEX_ENV/bin/python" launch_vllm_spork_http.py \
  --model "$SPORK_CODEX_MODEL" --served-model-name "$SPORK_CODEX_MODEL" \
  --host 127.0.0.1 --port "$SPORK_CHECK_PORT" --tensor-parallel-size "$SPORK_Q35_TP" \
  --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization 0.92 \
  --disable-custom-all-reduce --language-model-only --generation-config vllm \
  --hf-overrides "{\"head_dtype\":\"$SPORK_Q35_HEAD_DTYPE\"}" \
  --enable-prefix-caching --mamba-cache-mode align --mamba-ssm-cache-dtype float32 \
  --trust-remote-code --max-logprobs 20 --max-num-seqs 4 \
  --max-num-batched-tokens "$SPORK_Q35_BATCH_TOKENS" \
  --block-size "$SPORK_Q35_BLOCK_SIZE" --no-async-scheduling \
  "${spec[@]}" \
  "${SPORK_Q35_ENGINE_EXTRA[@]}" \
  2>&1 | tee "$SPORK_Q35_LOG"
