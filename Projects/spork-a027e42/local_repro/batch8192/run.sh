#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" "$1"
until curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; do
    tmux list-windows -t vllm -F '#{window_name}' | grep -Fxq "spork19-$1" || exit 1
    sleep 3
done
bash local_repro/eval.sh "$1" precheck_batch8192 |& tee local_repro/batch8192/precheck-"$1".log
"$client_python" local_repro/audit.py precheck "$1" precheck_batch8192 | tee local_repro/batch8192/gate-"$1".log
touch local_repro/batch8192/ready-"$1"
until [[ -f local_repro/batch8192/ready-45 && -f local_repro/batch8192/ready-67 ]]; do sleep 2; done
bash local_repro/eval.sh "$1" batch8192 |& tee local_repro/batch8192/formal-"$1".log
