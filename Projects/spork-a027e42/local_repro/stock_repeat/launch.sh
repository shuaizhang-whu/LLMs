#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
until ! tmux list-windows -t vllm -F '#{window_name}' | grep -Eq '^spork19-(45|67)$'; do sleep 2; done
until nvidia-smi -i 4,5,6,7 --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{busy=1} END{exit busy}'; do sleep 2; done
for lane in 45 67; do
    tmux new-window -d -t vllm: -n "spork19-$lane" "cd '$PWD' && set -o pipefail && bash local_repro/stock/serve.sh $lane 2>&1 | tee local_repro/stock_repeat/serve-$lane.log"
done
for lane in 45 67; do
    tmux new-window -d -t train: -n "spork19-$lane" "cd '$PWD' && bash local_repro/stock_repeat/run.sh $lane"
done
