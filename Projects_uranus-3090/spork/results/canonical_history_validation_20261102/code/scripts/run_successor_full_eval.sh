#!/usr/bin/env bash
# User-launched full evaluation in tmux train; both methods share one server.
# Run the Qwen3-32B server first, after all shards and four idle GPUs are ready.
set -euo pipefail
SPORK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$SPORK_ROOT"
SPORK_OUTPUT=${1:?Usage: bash scripts/run_successor_full_eval.sh results/NEW_OUTPUT}
SPORK_PYTHON=${SPORK_PYTHON:-python}
SPORK_FULL_MODEL=${SPORK_FULL_MODEL:-Qwen3-32B}
# Development comparisons did not establish a worthwhile benefit from the
# extra admission probes. Keep the simpler successor as the default candidate.
SPORK_SUCCESSOR_MODE=${SPORK_SUCCESSOR_MODE:-successor}
SPORK_FULL_MODEL_PATH=${SPORK_FULL_MODEL_PATH:-$SPORK_ROOT/../../Models/$SPORK_FULL_MODEL}
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p results
SPORK_FULL_LOG=$(mktemp "$SPORK_ROOT/results/successor_full_launch_XXXXXX.log")
printf 'Launch log: %s\n' "$SPORK_FULL_LOG"
"$SPORK_PYTHON" scripts/run_successor_smoke.py \
  --output "$SPORK_OUTPUT" --model "$SPORK_FULL_MODEL" --model-path "$SPORK_FULL_MODEL_PATH" \
  --model-url "${SPORK_MODEL_URL:-http://127.0.0.1:8016/v1}" \
  --split all --tasks-per-domain 999 --max-turns 8 \
  --modes spork "$SPORK_SUCCESSOR_MODE" \
  --repetitions "${SPORK_FULL_REPETITIONS:-2}" \
  --successor-token-budget "${SPORK_SUCCESSOR_TOKEN_BUDGET:-1024}" \
  2>&1 | tee "$SPORK_FULL_LOG"
