#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "$0")/env.sh"
echo "Preparing the diagnostic and paired sweep at $(date -Is)"
"$python" -u study.py
echo "Waiting for vLLM on GPU 6,7 at $(date -Is)"
while ! curl --noproxy '*' -fs --max-time 5 http://127.0.0.1:8067/health >/dev/null ; do
    kill -0 "$(cat "$work/server.pid")" || exit 1
    sleep 5
done
if [[ "$(tmux display-message -p -t vllm:q35-floor67 '#{pane_pid}')" != "$(cat "$work/server.pid")" ]]; then
    echo "vLLM pane changed" >&2
    exit 1
fi
echo "vLLM ready at $(date -Is)"
"$python" -u study.py --run
"$python" -u finish.py >> finish.log 2>&1 || echo "Check finish.log for service status"
"$python" -u report.py
