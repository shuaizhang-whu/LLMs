#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
trap 'echo "Queue failed on line $LINENO at $(date -Is)" | tee FAILED' ERR
base="../q35_tau2_serial_4096_20261214"
echo "Checking frozen plans $(date -Is)"
"$python" -u study.py
if [[ ! -f previous_released.json ]]; then
    echo "Waiting for original serial 310 runs $(date -Is)"
    until grep -q '^Completed 310 records at ' "$base/train.log"; do
        if ! kill -0 467563 2>/dev/null; then
            echo "Serial exited without completion" | tee FAILED
            exit 1
        fi
        sleep 15
    done
    echo "Verifying serial records and recycling its service $(date -Is)"
    "$python" -u release.py previous
fi
if [[ ! -f released.json ]]; then
    if ! tmux list-windows -t vllm -F '#{window_name}' | grep -Fxq q35-budget67; then
        tmux new-window -d -t vllm: -n q35-budget67 -c "$work" 'exec bash serve.sh >>server.log 2>&1'
        sleep 3
    fi
    echo "Waiting for new vLLM $(date -Is)"
    until curl --max-time 5 -fs http://127.0.0.1:8067/health >/dev/null; do
        kill -0 "$(cat server.pid)"
        sleep 5
    done
    test "$(tmux display-message -p -t vllm:q35-budget67 '#{pane_pid}')" = "$(cat server.pid)"
    grep -q 'speculative_config=None' server.log
    echo "Running three-method evaluation $(date -Is)"
    "$python" -u study.py --run
    "$python" -u release.py current
fi
"$python" -u report.py
echo "Budget study complete $(date -Is)"
