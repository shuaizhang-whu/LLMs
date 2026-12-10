#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
source /data/zhangs/LLMs/Projects/TurnAhead/scripts/codex_env.sh
export PYTHONPATH="$PWD/runtime:$PYTHONPATH" CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
exec /data/zhangs/anaconda3/envs/spork/bin/python -u run_after_pilot_67.py >> methods67.queue.log 2>&1
