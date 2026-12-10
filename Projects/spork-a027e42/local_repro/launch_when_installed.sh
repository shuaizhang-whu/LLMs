#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
until [[ -s local_repro/server-packages.txt ]]; do
    tmux list-windows -t train -F '#{window_name}' | grep -Fxq 'spork19-install' || { echo 'Install window exited before package freeze'; exit 1; }
    sleep 3
done
for lane in 45 67; do
    tmux new-window -d -t vllm: -n "spork19-$lane" "cd '$PWD' && set -o pipefail && bash local_repro/serve.sh $lane 2>&1 | tee local_repro/logs/serve-$lane.log"
done
for lane in 45 67; do
    tmux new-window -d -t train: -n "spork19-$lane" "cd '$PWD' && bash local_repro/run_after_ready.sh $lane"
done
tmux new-window -d -t train: -n spork19-monitor "cd '$PWD' && bash local_repro/monitor.sh"
