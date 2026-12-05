#!/usr/bin/env bash
# Qwen3-32B external benchmarks, A40 TP=2. No GPU work in prepare.
set -euo pipefail
export SPORK_CODEX_ENV="${SPORK_CODEX_ENV:-/data/zhangs/anaconda3/envs/spork}"
source "$(dirname -- "${BASH_SOURCE[0]}")/codex_env.sh"
cd "$SPORK_CODEX_ROOT"
workspace=$(dirname "$(dirname "$SPORK_CODEX_ROOT")")
export SPORK_CODEX_MODEL="$workspace/Models/Qwen3-32B" SPORK_CHECK_PORT=8033
export SPORK_EXPERIMENT_PROFILE=external_qwen32
export SPORK_SERVE_DEVICES=4,5 SPORK_SERVE_TP=2 SPORK_GPU_MEMORY_UTILIZATION=0.92
data="$workspace/Datasets/turnahead_external"
if [[ ${1:-} == serve && $# == 2 ]]; then
    case "$2" in
        origin) export SPORK_TOKEN_SPECULATION=off ;;
        methods) export SPORK_TOKEN_SPECULATION=ngram ;;
        *) exit 2 ;;
    esac
    compat="$SPORK_CODEX_ENV/.cuda-compat/usr/local/cuda-13.0/compat"
    export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}" LIBRARY_PATH="$compat:${LIBRARY_PATH:-}"
    export JE_ARROW_MALLOC_CONF=background_thread:false PYTHONFAULTHANDLER=1
    exec bash scripts/serve_qwen32_eval.sh invariant
fi
export PYTHONPATH="$PYTHONPATH:$data/bfcl:$data/metrics:$data"
export CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=42 TZ=UTC
if [[ $# -lt 1 || $# -gt 2 || ! ${1:-} =~ ^(bfcl|hotpotqa)$ ]]; then
    echo "Usage: $0 serve origin|methods OR bfcl|hotpotqa [prepare|origin|methods]" >&2
    exit 2
fi
case "${2:-prepare}" in
    prepare) args=() ;;
    origin|methods) args=(--run --external-phase "$2") ;;
    *) exit 2 ;;
esac
out="$SPORK_CODEX_ROOT/results/A40/external_qwen32_${1}_v1"
mkdir -p "$(dirname "$out")"
"$SPORK_CODEX_ENV/bin/python" -u scripts/run_successor_full_eval.py \
    --workload "$1" --configs Origin,spork,raw --output "$out" --model "$SPORK_CODEX_MODEL" \
    --base-url "http://127.0.0.1:$SPORK_CHECK_PORT/v1" --max-turns 8 --max-tokens 8192 \
    --seed 42 --repetitions 1 --tool-floor 2 --serving-mode invariant "${args[@]}" 2>&1 | tee -a "$out.launch.log"
