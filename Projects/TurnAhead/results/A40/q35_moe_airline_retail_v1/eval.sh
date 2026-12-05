#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
args=()
if [[ ${1:-prepare} != prepare ]]; then args=(--run --external-phase "$1"); fi
CUDA_VISIBLE_DEVICES='' "$SPORK_CODEX_ENV/bin/python" -u scripts/run_successor_full_eval.py --model-family qwen35 --model "$SPORK_CODEX_MODEL" --output "$D/main" --serving-mode standard --base-url http://127.0.0.1:8035/v1 --seed 42 --configs Origin,spork,raw --max-turns 8 --max-tokens 8192 --tool-floor 2 --repetitions 2 "${args[@]}" 2>&1 | tee -a "$D/eval.log"
