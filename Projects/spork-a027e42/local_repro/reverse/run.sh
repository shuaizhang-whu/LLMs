#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" "$1"
until curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; do
    tmux list-windows -t vllm -F '#{window_name}' | grep -Fxq "spork19-$1" || exit 1
    sleep 3
done
bash local_repro/eval.sh "$1" precheck_reverse |& tee local_repro/reverse/precheck-"$1".log
"$client_python" local_repro/audit.py precheck "$1" precheck_reverse | tee local_repro/reverse/gate-"$1".log
touch local_repro/reverse/ready-"$1"
until [[ -f local_repro/reverse/ready-45 && -f local_repro/reverse/ready-67 ]]; do sleep 2; done
bash local_repro/eval.sh "$1" reverse |& tee local_repro/reverse/formal-"$1".log
