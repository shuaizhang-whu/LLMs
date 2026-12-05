#!/usr/bin/env bash
# Owns the vllm service for the two benchmark phases; run in tmux train.
set -euo pipefail
cd "$(dirname -- "${BASH_SOURCE[0]}")/.."
run_dir=${1:?Supply the run log directory}
start_phase=${2:-origin}
case "$start_phase" in origin) phases=(origin methods) ;; methods) phases=(methods) ;; *) exit 2 ;; esac
exec > >(tee -a "$run_dir/queue.log") 2>&1
note() { echo "[$(TZ=Asia/Shanghai date '+%F %T %Z')] $*"; }
trap 'note "Queue exited with status $?."' EXIT
for phase in "${phases[@]}"; do
    note "Starting $phase on GPU 4,5"
    if tmux has-session -t =vllm 2>/dev/null; then
        note 'vllm is already occupied'
        exit 1
    fi
    pane=$(tmux new-session -d -P -F '#{pane_id}' -s vllm -n "$phase" -c "$PWD" "exec bash scripts/run_external_qwen32.sh serve $phase")
    while ! curl --noproxy '*' --max-time 4 -fsS -o /dev/null http://127.0.0.1:8033/health 2>/dev/null; do
        tmux list-panes -t =vllm -F '#{pane_id} #{pane_dead}' 2>/dev/null | grep -Fxq "$pane 0" || { note "Service exited during startup"; exit 1; }
        sleep 5
    done
    note "Port 8033 is ready"
    for bench in bfcl hotpotqa; do
        note "$phase $bench started"
        bash scripts/run_external_qwen32.sh "$bench" "$phase"
        /data/zhangs/anaconda3/envs/spork/bin/python - "$bench" "$phase" <<'PY'
from pathlib import Path
import json, sys
bench, phase = sys.argv[1:]
p = Path("results/A40") / f"external_qwen32_{bench}_v1"
t = json.loads((p / "summary.json").read_text())["splits"]["all"]["totals"]
arms = ["Origin"] if phase == "origin" else ["spork", "raw"]
for arm in arms:
    if t[arm]["recorded"] != 200:
        raise RuntimeError(f"{bench} {arm} has only {t[arm]['recorded']} records")
    print(bench, arm, t[arm], flush=True)
PY
        note "$phase $bench completed"
    done
    note "Stopping owned $phase service in pane $pane"
    if [[ $(tmux display-message -p -t "$pane" '#{pane_in_mode}') == 1 ]]; then
        tmux send-keys -t "$pane" -X cancel
    fi
    tmux send-keys -t "$pane" C-c
    while tmux list-panes -a -F '#{pane_id} #{pane_dead}' | grep -Fxq "$pane 0"; do sleep 3; done
    # Worker CUDA contexts can outlive the API parent briefly.
    while [[ $(nvidia-smi -i 4,5 --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -1) -gt 2048 ]]; do sleep 5; done
done
note "All 1200 scheduled runs completed"
