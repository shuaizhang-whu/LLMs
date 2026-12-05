#!/usr/bin/env bash
# User-launched in tmux train after the Qwen3.5 service is ready.
# 2 training tasks x 2 methods x 2 repetitions, at most 2 turns per run.
set -euo pipefail
SPORK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$SPORK_ROOT"
SPORK_OUTPUT=${1:?Usage: bash scripts/run_successor_qwen35_compat.sh results/NEW_COMPAT_OUTPUT}
SPORK_PREPARE=${2:-}
if [[ -n "$SPORK_PREPARE" && "$SPORK_PREPARE" != --prepare-only ]]; then
  printf 'Unknown argument: %s\n' "$SPORK_PREPARE" >&2
  exit 2
fi
SPORK_ARGS=()
if [[ "$SPORK_PREPARE" == --prepare-only ]]; then
  SPORK_ARGS+=(--prepare-only)
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p results
SPORK_COMPAT_LOG=$(mktemp "$SPORK_ROOT/results/successor_qwen35_compat_launch_XXXXXX.log")
printf 'Compatibility log: %s\n' "$SPORK_COMPAT_LOG"
"${SPORK_PYTHON:-python}" scripts/run_successor_smoke.py \
  --output "$SPORK_OUTPUT" --model Qwen3.5-9B \
  --model-path "$SPORK_ROOT/../../Models/Qwen3.5-9B" \
  --model-url "${SPORK_MODEL_URL:-http://127.0.0.1:8016/v1}" \
  --split train --tasks airline:6 retail:65 --max-turns 2 \
  --modes spork successor --repetitions 2 --successor-token-budget 1024 \
  --non-invariant-diagnostic "${SPORK_ARGS[@]}" \
  2>&1 | tee "$SPORK_COMPAT_LOG"
