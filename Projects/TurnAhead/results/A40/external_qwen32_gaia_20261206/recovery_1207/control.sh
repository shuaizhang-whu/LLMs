set -eu
source /data/zhangs/LLMs/Projects/TurnAhead/scripts/codex_env.sh
export PYTHONPATH="$PWD/runtime:$PYTHONPATH"
export https_proxy="http://127.0.0.1:$1"
export http_proxy="$https_proxy" HTTP_PROXY="$https_proxy" HTTPS_PROXY="$https_proxy"
exec /data/zhangs/anaconda3/envs/spork/bin/python /tmp/gaia67_control_check_20261206.py
