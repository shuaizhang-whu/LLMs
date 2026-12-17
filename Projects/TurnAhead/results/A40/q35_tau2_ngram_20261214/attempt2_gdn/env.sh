#!/usr/bin/env bash
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
work=$(pwd -P)
root=$(cd ../../.. && pwd -P)
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork
export SPORK_CODEX_MODEL=/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B
export SPORK_CHECK_PORT=8068
source "$root/scripts/codex_env.sh"
export CUDA_VISIBLE_DEVICES='' JE_ARROW_MALLOC_CONF=background_thread:false PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$root/scripts:$PYTHONPATH"
python="$SPORK_CODEX_ENV/bin/python"
