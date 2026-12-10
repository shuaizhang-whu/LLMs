#!/usr/bin/env bash
set -euo pipefail
out=$(cd "$(dirname "$0")" && pwd)
root=/data/zhangs/LLMs/Projects/TurnAhead
d="$root/results/A40/external_qwen32_serial_ngram_20261206"
arm="$out/runtime/scripts/run_gaia_queue_arm.sh"
lane=$1
case "$lane" in
  bfcl) port=8033 ;;
  hotpotqa) port=8034 ;;
  *) exit 2 ;;
esac
echo "Waiting for verified GAIA schedules and completed $lane"
until [[ -f "$out/plans.ready" ]] && python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$d/$lane/summary.json" 2>/dev/null; do sleep 30; done
wait_health() {
    for ((tick=0; tick<180; tick++)); do
        curl --noproxy '*' -fs --max-time 3 "http://127.0.0.1:$port/health" >/dev/null && return 0
        sleep 15
    done
    echo "Service on $port failed to become ready" >&2
    return 1
}
eval_phase() {
    bash "$arm" "$1" --run 2>&1 | tee -a "$out/$1.eval.log"
    python -c 'import json,sys; sys.exit(not json.load(open(sys.argv[1]))["complete"])' "$out/$1/summary.json"
}
if ! curl --noproxy '*' -fs --max-time 3 "http://127.0.0.1:$port/health" >/dev/null; then
    tmux new-window -d -P -F '#{pane_id}' -t vllm -n "gaia-$lane-ngram" "bash $d/launch.sh $lane serve 2>&1 | tee -a $out/$lane.ngram.service.log"
fi
wait_health
if [[ $lane == hotpotqa ]]; then
    eval_phase methods
    exit
fi
eval_phase nospec
# Stop only our evaluated n-gram service, and only when the same process still owns this port.
pid=$(python - "$out/nospec/server_sessions" <<'PY'
import json,sys
from pathlib import Path
p=next(p for p in sorted(Path(sys.argv[1]).glob("*.json")) if not p.stem.endswith("_end"))
c=json.loads(p.read_text())["status"]["server_config"]
print(c["pid"] if "pid" in c else "")
PY
)
# The tmux pane start command is unique to this run. Confirm the listening PID is its descendant.
python "$out/stop_own_service.py" "$d" "$out" "$port" "$pid"
for ((tick=0; tick<120; tick++)); do
    used=$(nvidia-smi -i 4,5 --query-gpu=memory.used --format=csv,noheader,nounits | sort -nr | head -1)
    if ((used < 2048)); then break; fi
    sleep 2
done
tmux new-window -d -t vllm -n gaia-origin "bash $out/serve_origin.sh 2>&1 | tee -a $out/origin.service.log"
wait_health
eval_phase origin
