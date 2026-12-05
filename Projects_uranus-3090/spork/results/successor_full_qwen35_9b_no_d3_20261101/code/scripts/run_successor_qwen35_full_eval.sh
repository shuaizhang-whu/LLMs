#!/usr/bin/env bash
# Run in tmux train against Qwen3.5-9B with SPORK_SPECULATION=off.
# 155 tasks x 2 methods x 2 repetitions = 620 runs. Both arms use D1/D2,
# without D3 or native token speculation. Batch invariance is unavailable.
set -euo pipefail
SPORK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$SPORK_ROOT"
SPORK_OUTPUT=${1:?Usage: bash scripts/run_successor_qwen35_full_eval.sh results/NEW_OUTPUT [--prepare-only|--analyze-only]}
SPORK_ACTION=${2:-}
if (( $# > 2 )) || [[ -n "$SPORK_ACTION" && "$SPORK_ACTION" != --prepare-only && "$SPORK_ACTION" != --analyze-only ]]; then
  printf 'Expected only output directory and optional --prepare-only or --analyze-only\n' >&2
  exit 2
fi
SPORK_ARGS=()
if [[ -n "$SPORK_ACTION" ]]; then
  SPORK_ARGS+=("$SPORK_ACTION")
fi
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
export HF_HUB_OFFLINE=1
mkdir -p results
SPORK_FULL_LOG=$(mktemp "$SPORK_ROOT/results/successor_qwen35_full_launch_XXXXXX.log")
printf 'Launch log: %s\n' "$SPORK_FULL_LOG"
printf 'Qwen3.5-9B: SPORK D1/D2 vs D1/D2 + successor; D3 off; 620 scheduled runs.\n'
"${SPORK_PYTHON:-python}" scripts/run_successor_smoke.py \
  --output "$SPORK_OUTPUT" --model Qwen3.5-9B \
  --model-path "$SPORK_ROOT/../../Models/Qwen3.5-9B" \
  --model-url "${SPORK_MODEL_URL:-http://127.0.0.1:8016/v1}" \
  --split all --tasks-per-domain 999 --max-turns 8 \
  --modes spork successor --repetitions 2 --successor-token-budget 1024 \
  --max-tokens 8192 --context-window 40960 --tool-floor-s 2 --seed 42 \
  --non-invariant-evaluation --d3 off --trajectory-mismatch record \
  "${SPORK_ARGS[@]}" 2>&1 | tee "$SPORK_FULL_LOG"
