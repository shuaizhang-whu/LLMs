#!/usr/bin/env bash
set -eu -o pipefail
source "$(dirname "$0")/../../common.sh" 45
dir="$root/local_repro/airline_ofat"
out="$dir/prefix_history"
"$client_python" "$out/build_inputs.py"
while [[ ! -e "$dir/45/reduce/complete" ]]; do
    tmux list-windows -t train -F '#W' | grep -Fxq airline45 || { echo 'preceding run stopped'; exit 1; }
    sleep 5
done
if curl --noproxy '*' -fsS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then exit 1; fi
tmux new-window -d -t vllm -n 'air_history' "export AIRLINE_SERVICE_OUTPUT='$out'; exec bash '$dir/service.sh' 45 batch >'$out/server.log' 2>&1"
until curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
    tmux list-windows -t vllm -F '#W' | grep -Fxq air_history || { echo 'service stopped'; exit 1; }
    sleep 4
done
pid=$(cat "$out/server.pid")
trap 'kill -TERM "$pid" 2>/dev/null || true' EXIT
"$client_python" "$root/local_repro/audit.py" service "$port" "$out/verified"
"$client_python" "$out/probe.py" "$port"
