#!/usr/bin/env bash
set -euo pipefail
runtime=$(cd "$(dirname "$0")/../runtime" && pwd)
out=$(dirname "$runtime")
export SPORK_GAIA_SERVE_ROOT=/data/zhangs/LLMs/Projects/TurnAhead
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork SPORK_CODEX_MODEL=/data/zhangs/LLMs/Models/Qwen3-32B
source "$SPORK_GAIA_SERVE_ROOT/scripts/codex_env.sh"
export PYTHONPATH="$runtime:$PYTHONPATH" CUDA_VISIBLE_DEVICES='' PYTHONHASHSEED=42 TZ=UTC
case "$1" in
  origin)  configs=Origin; export SPORK_SERVE_DEVICES=4,5; port=8033 ;;
  nospec)  configs=nospec; export SPORK_SERVE_DEVICES=4,5; port=8033 ;;
  methods) configs=spork,raw; export SPORK_SERVE_DEVICES=6,7; port=8034 ;;
  *) exit 2 ;;
esac
export SPORK_GAIA_DATASET="$(cat "$out/dataset.path")"
target="$out/$1"
if [[ ${GAIA_PILOT:-0} == 1 ]]; then
    target="$out/recovery_1207/pilot/$1"
    export SPORK_SERVE_DEVICES=6,7
    port=8034
    set -- "$@" --task-ids "$(cat "$out/pilot.ids")"
fi
export SPORK_GAIA_TOOL_LOG="$target.tools.jsonl"
cd "$runtime"
exec "$SPORK_CODEX_ENV/bin/python" -u scripts/run_successor_full_eval.py --workload gaia --configs "$configs" --serving-mode invariant --model "$SPORK_CODEX_MODEL" --external-phase "$1" --output "$target" --base-url "http://127.0.0.1:$port/v1" --seed 42 --repetitions 1 --max-turns 8 --max-tokens 8192 --tool-floor 0 "${@:2}"
