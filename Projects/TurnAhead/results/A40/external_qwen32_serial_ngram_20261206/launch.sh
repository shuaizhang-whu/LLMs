#!/bin/bash
set -euo pipefail
root=/data/zhangs/LLMs/Projects/TurnAhead
out=$(cd "$(dirname "$0")" && pwd)
cd "$root"
case "$1" in
 bfcl) export SPORK_SERVE_DEVICES=4,5 SPORK_CHECK_PORT=8033 ;;
 hotpotqa) export SPORK_SERVE_DEVICES=6,7 SPORK_CHECK_PORT=8034 ;;
 *) exit 2 ;;
esac
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork SPORK_CODEX_MODEL=/data/zhangs/LLMs/Models/Qwen3-32B
source scripts/codex_env.sh
export SPORK_SERVE_TP=2 SPORK_GPU_MEMORY_UTILIZATION=0.92 SPORK_EXPERIMENT_PROFILE=external_qwen32 SPORK_TOKEN_SPECULATION=ngram
if [[ $2 == serve ]]; then
    compat="$SPORK_CODEX_ENV/.cuda-compat/usr/local/cuda-13.0/compat"
    export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}" LIBRARY_PATH="$compat:${LIBRARY_PATH:-}" JE_ARROW_MALLOC_CONF=background_thread:false PYTHONFAULTHANDLER=1
    exec bash scripts/serve_qwen32_eval.sh invariant
fi
data=/data/zhangs/LLMs/Datasets/turnahead_external
export PYTHONPATH="$PYTHONPATH:$data/bfcl:$data/metrics:$data" CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=42 TZ=UTC
url="http://127.0.0.1:$SPORK_CHECK_PORT"
args=()
if [[ $2 == run ]]; then
    until curl --noproxy '*' -fs --max-time 4 "$url/health" >/dev/null; do sleep 4; done
    args+=(--run --external-phase nospec)
fi
"$SPORK_CODEX_ENV/bin/python" -u scripts/run_successor_full_eval.py --workload "$1" --configs nospec --serving-mode invariant --base-url "$url/v1" --output "$out/$1" --model "$SPORK_CODEX_MODEL" --seed 42 --repetitions 1 --tool-floor 2 --max-turns 8 --max-tokens 8192 "${args[@]}"
