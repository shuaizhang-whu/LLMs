#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
arms=(Origin nospec)
if [[ ${1:-} == nospec ]]; then arms=(nospec); fi
for arm in "${arms[@]}"; do
  if [[ $arm == nospec ]]; then
    tmux new-session -d -s vllm -c "$PWD" "bash ./serve.sh nospec"
  fi
  until curl -fsS --noproxy '*' http://127.0.0.1:8032/health >/dev/null 2>&1; do
    tmux has-session -t =vllm || exit 1
    sleep 10
  done
  log=$(ls -t runtime/results/server_eval* |head -1)
  engine=$(grep -m1 'Initializing a V1 LLM engine' "$log")
  if [[ $arm == Origin ]]; then
    [[ "$engine" == *'speculative_config=None,'* ]]
  else
    [[ "$engine" == *"SpeculativeConfig(method='ngram'"* ]]
  fi
  pane=$(tmux display-message -p -t vllm: '#{pane_id}')
  echo "$arm $log"
  bash evaluate.sh "$arm" --run
  if [[ $(tmux display-message -p -t "$pane" "#{pane_in_mode}") == 1 ]]; then tmux send-keys -t "$pane" -X cancel; fi
  tmux send-keys -t "$pane" C-c
  while tmux has-session -t =vllm 2>/dev/null; do sleep 3; done
done
python - <<'PY'
import json
from pathlib import Path
report={}
for arm in ('Origin','nospec'):
    data=json.loads((Path(arm)/'summary.json').read_text())
    assert data['complete'] and data['recorded']==155
    report[arm]=data['splits']['all']['totals']['nospec']
Path('means.json').write_text(json.dumps(report,indent=2))
print(report)
PY
