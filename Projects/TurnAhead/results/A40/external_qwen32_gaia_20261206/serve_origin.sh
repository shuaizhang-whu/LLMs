#!/usr/bin/env bash
set -euo pipefail
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork SPORK_CODEX_MODEL=/data/zhangs/LLMs/Models/Qwen3-32B
export SPORK_SERVE_DEVICES=4,5 SPORK_SERVE_TP=2 SPORK_CHECK_PORT=8033 SPORK_GPU_MEMORY_UTILIZATION=0.92 SPORK_EXPERIMENT_PROFILE=external_qwen32 SPORK_TOKEN_SPECULATION=off
compat="$SPORK_CODEX_ENV/.cuda-compat/usr/local/cuda-13.0/compat"
export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}" LIBRARY_PATH="$compat:${LIBRARY_PATH:-}" JE_ARROW_MALLOC_CONF=background_thread:false PYTHONFAULTHANDLER=1
exec bash /data/zhangs/LLMs/Projects/TurnAhead/scripts/serve_qwen32_eval.sh invariant
