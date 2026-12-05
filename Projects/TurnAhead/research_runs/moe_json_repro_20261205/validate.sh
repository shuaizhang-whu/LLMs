#!/usr/bin/env bash
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
cd "$project"
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork
export SPORK_Q35_MODEL=/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B
export SPORK_Q35_DEVICES=6,7 SPORK_Q35_PORT=8035 SPORK_Q35_HEAD_DTYPE=model
source scripts/qwen35_env.sh
base="http://127.0.0.1:$SPORK_Q35_PORT"
run_dir=$(dirname "$0")
if [[ ${1:-} == --run ]]; then
    until curl --noproxy '*' -fs "$base/health" >/dev/null; do sleep 5; done
fi
CUDA_VISIBLE_DEVICES='' "$SPORK_CODEX_ENV/bin/python" -u scripts/run_successor_full_eval.py \
    --model-family qwen35-json --model "$SPORK_Q35_MODEL" --configs Origin,spork,raw \
    --serving-mode standard --base-url "$base/v1" --task-ids retail:11,airline:19,airline:12,airline:18 \
    --output "$run_dir/check_runtime_schema" "$@"
