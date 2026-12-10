#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
until curl --noproxy '*' --max-time 3 -fs "http://127.0.0.1:$port/health" >/dev/null; do
    if ! tmux list-windows -t vllm -F '#{window_name}' | grep -Fxq "spork19-$1"; then echo "Server window exited; inspect serve log"; exit 1; fi
    sleep 3
done
bash local_repro/eval.sh "$1" precheck |& tee local_repro/logs/precheck-"$1".log
"$client_python" local_repro/audit.py precheck "$1" | tee local_repro/logs/gate-"$1".log
touch local_repro/logs/ready-"$1"
until [[ -f local_repro/logs/ready-45 && -f local_repro/logs/ready-67 ]]; do sleep 2; done
bash local_repro/eval.sh "$1" formal |& tee local_repro/logs/formal-"$1".log
