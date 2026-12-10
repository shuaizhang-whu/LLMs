#!/usr/bin/env bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
root=/data/zhangs/LLMs/Projects/TurnAhead
case "$2" in
  spork45) export RESUME_ARM=spork; export SPORK_Q35_PORT=8034 SPORK_Q35_DEVICES=4,5; configs=spork,raw ;;
  turnahead67) export RESUME_ARM=raw; export SPORK_Q35_PORT=8035 SPORK_Q35_DEVICES=6,7; configs=spork,raw ;;
  *) exit 2 ;;
esac
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork
export SPORK_Q35_MODEL=/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B
export SPORK_Q35_TP=2 SPORK_Q35_REFERENCE_GDN=0 SPORK_Q35_HEAD_DTYPE=model
source "$root/scripts/qwen35_env.sh"
compat="$SPORK_CODEX_ENV/.cuda-compat/usr/local/cuda-13.0/compat"
export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}" LIBRARY_PATH="$compat:${LIBRARY_PATH:-}" JE_ARROW_MALLOC_CONF=background_thread:false
cd "$root"
if [[ $1 == serve ]]; then
    exec bash "$d/serve.sh" origin
fi
args=(--model-family qwen35-json --model "$SPORK_Q35_MODEL" --configs "$configs" --serving-mode standard --base-url "http://127.0.0.1:$SPORK_Q35_PORT/v1" --seed 42 --max-turns 8 --max-tokens 8192 --tool-floor 2 --repetitions 2 --output "$d/$2")
if [[ $1 == eval ]]; then
    until curl --noproxy '*' --max-time 3 -fs "http://127.0.0.1:$SPORK_Q35_PORT/health" >/dev/null; do sleep 5; done
    args+=(--run)
fi
set -o pipefail
CUDA_VISIBLE_DEVICES='' "$SPORK_CODEX_ENV/bin/python" -u "$d/resume_arm.py" "${args[@]}" 2>&1 | tee -a "$d/$2.$1.log"
