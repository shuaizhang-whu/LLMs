#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo "Preparing Qwen3.5 serial/SPORK/TurnAhead with server n-gram at $(date -Is)"
"$python" -u study.py
echo "Waiting for vLLM on GPU 6/7 at $(date -Is)"
while ! curl --noproxy '*' -fs --max-time 5 http://127.0.0.1:8068/health >/dev/null; do
    kill -0 "$(cat server.pid)" || exit 1
    sleep 6
done
test "$(cat server.pid)" = "$(tmux display-message -p -t vllm:q35-ngram67 '#{pane_pid}')"
grep -m 1 'Initializing a V1 LLM engine' server.log > engine_config.log
grep -qi 'ngram' engine_config.log
echo "vLLM ready at $(date -Is)"
"$python" -u replay_step.py attempt2_gdn/smoke/records/retail_20_r0_serial.json | tee replay-step.log
"$python" -u study.py --run
"$python" -u release.py >> release.log 2>&1 || echo "Check release.log for GPU status"
"$python" -u report.py
