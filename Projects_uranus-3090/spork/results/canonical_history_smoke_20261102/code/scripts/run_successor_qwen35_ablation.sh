#!/usr/bin/env bash
# Reuse the idle Qwen3.5-9B no-drafter service. All GPU work runs in tmux train.
# smoke: 2 explicitly chosen training tasks x 5 methods x 1 = 10 runs.
# validation: all 23 original validation tasks x 5 methods x 2 = 230 runs.
set -euo pipefail
SPORK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$SPORK_ROOT"
SPORK_PHASE=${1:?Specify smoke or validation}
SPORK_OUTPUT=${2:?Specify a new results directory}
SPORK_ACTION=${3:-}
SPORK_EXTRA=()
case "$SPORK_PHASE" in
  smoke) SPORK_EXTRA+=(--split train --tasks airline:18 retail:65 --repetitions 1) ;;
  validation) SPORK_EXTRA+=(--split validation --tasks-per-domain 999 --repetitions 2) ;;
  *) printf 'Unknown phase: %s\n' "$SPORK_PHASE" >&2; exit 2 ;;
esac
if [[ -n "$SPORK_ACTION" ]]; then
  if [[ "$SPORK_ACTION" != --prepare-only && "$SPORK_ACTION" != --analyze-only ]]; then
    printf 'Unknown argument: %s\n' "$SPORK_ACTION" >&2; exit 2
  fi
  SPORK_EXTRA+=("$SPORK_ACTION")
fi
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
mkdir -p results
SPORK_LOG=$(mktemp "$SPORK_ROOT/results/successor_ablation_${SPORK_PHASE}_XXXXXX.log")
printf 'Launch log: %s\n' "$SPORK_LOG"
"${SPORK_PYTHON:-python}" scripts/run_successor_smoke.py \
  --output "$SPORK_OUTPUT" --model Qwen3.5-9B \
  --model-path "$SPORK_ROOT/../../Models/Qwen3.5-9B" \
  --model-url "${SPORK_MODEL_URL:-http://127.0.0.1:8016/v1}" \
  --max-turns 8 --max-tokens 8192 --context-window 40960 --tool-floor-s 2 --seed 42 \
  --modes spork canonical_off canonical_spork canonical_successor canonical_successor_free \
  --reference-mode canonical_spork --primary-mode canonical_successor \
  --successor-token-budget 1024 --non-invariant-evaluation --d3 off --trajectory-mismatch record \
  "${SPORK_EXTRA[@]}" 2>&1 | tee "$SPORK_LOG"
