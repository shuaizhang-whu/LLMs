#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
work=$(pwd -P)
root=$(cd ../../.. && pwd -P)
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork SPORK_CODEX_MODEL=/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B
source "$root/scripts/codex_env.sh"
export CUDA_VISIBLE_DEVICES='' JE_ARROW_MALLOC_CONF=background_thread:false
python="$SPORK_CODEX_ENV/bin/python"
runner="$root/scripts/run_q35_tau2_paired.py"
"$python" -u "$runner" --stage formal --output "$work/formal"
until curl --noproxy '*' --max-time 4 -fs http://127.0.0.1:8067/health >/dev/null; do
    if ! kill -0 "$(cat "$work/server.pid")" 2>/dev/null; then
        echo "The experiment service exited before becoming ready" >&2
        exit 1
    fi
    sleep 5
done
"$python" -u "$runner" --stage smoke --output "$work/smoke" --run
exec "$python" -u "$runner" --stage formal --output "$work/formal" --run
