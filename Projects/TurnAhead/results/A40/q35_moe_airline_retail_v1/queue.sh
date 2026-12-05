#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
d=$PWD
exec > >(tee -a "$d/queue.log" /dev/tty) 2>&1
trap 'echo "Queue exit $?, $(date -Is)"' EXIT
for phase in origin methods; do
    echo "$(date -Is) Starting $phase"
    pane=$(tmux -L turnahead67 new-session -d -P -F '#{pane_id}' -s vllm -n "moe-$phase" -c "$d" "exec bash serve.sh $phase")
    until curl --noproxy '*' --max-time 5 -fsS http://127.0.0.1:8035/health >/dev/null 2>&1; do
        tmux -L turnahead67 list-panes -a -F '#{pane_id} #{pane_dead}' | grep -Fxq "$pane 0" || exit 1
        sleep 5
    done
    if [[ $phase == origin ]]; then
        tmux -L turnahead67 new-window -d -t train: -n moe-monitor -c "$d" "exec /data/zhangs/anaconda3/envs/spork/bin/python -u post.py >> '$d/post.jsonl' 2>&1"
    fi
    bash "$d/eval.sh" "$phase"
    python - "$phase" <<'PY'
import json,sys
from pathlib import Path
s=json.loads(Path('main/summary.json').read_text())['splits']['all']['totals']
assert all(s[a]['recorded']==310 for a in (['Origin'] if sys.argv[1]=='origin' else ['raw','spork']))
PY
    if [[ $(tmux -L turnahead67 display -p -t "$pane" '#{pane_in_mode}') == 1 ]]; then tmux -L turnahead67 send-keys -t "$pane" -X cancel; fi
    tmux -L turnahead67 send-keys -t "$pane" C-c
    while tmux -L turnahead67 list-panes -a -F '#{pane_id} #{pane_dead}' | grep -Fxq "$pane 0"; do sleep 3; done
    until nvidia-smi -i 6,7 --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048 {busy=1} END {exit busy}'; do sleep 5; done
done
