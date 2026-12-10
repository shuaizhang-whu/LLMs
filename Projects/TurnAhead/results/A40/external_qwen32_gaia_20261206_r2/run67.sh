#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
source /data/zhangs/LLMs/Projects/TurnAhead/scripts/codex_env.sh
export PYTHONPATH="$PWD/runtime:$PYTHONPATH" CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
export https_proxy=http://127.0.0.1:17897 http_proxy=http://127.0.0.1:17897 HTTP_PROXY=http://127.0.0.1:17897 HTTPS_PROXY=http://127.0.0.1:17897
py=/data/zhangs/anaconda3/envs/spork/bin/python
"$py" stage_data.py
GAIA_PILOT=1 bash runtime/scripts/run_gaia_queue_arm.sh nospec --run
"$py" run_after_pilot_67.py
bash release.sh hotpotqa-ngram
