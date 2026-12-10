#!/bin/bash
set -eu
umask 077
cd "$(dirname "$0")/.."
source /data/zhangs/LLMs/Projects/TurnAhead/scripts/codex_env.sh
export PYTHONPATH="$PWD/runtime:$PYTHONPATH" CUDA_VISIBLE_DEVICES='' TZ=Asia/Shanghai
if grep -qx PASS recovery_1207/direct.log; then
    unset HTTPS_PROXY HTTP_PROXY http_proxy https_proxy ALL_PROXY all_proxy
    echo "Direct Exa and Jina connectivity verified; using direct HTTPS."
else
    grep -qx PASS recovery_1207/17897.log
    export https_proxy=http://127.0.0.1:17897
    export http_proxy="$https_proxy" HTTPS_PROXY="$https_proxy" HTTP_PROXY="$https_proxy"
    echo "Using verified local proxy 17897."
fi
exec /data/zhangs/anaconda3/envs/spork/bin/python -u recovery_1207/resume.py
