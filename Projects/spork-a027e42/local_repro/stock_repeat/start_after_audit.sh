#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
until [[ -s local_repro/results/comparison_stock.json && -s local_repro/results/model_fingerprint.json ]]; do sleep 7; done
/data/zhangs/anaconda3/envs/spork/bin/python - <<'PY'
import json
import urllib.request
import re
from pathlib import Path
f=json.loads(Path('local_repro/results/model_fingerprint.json').read_text())
assert f['matched'] == len(f['files']), 'Investigate checkpoint mismatch before confirmation'
opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
for port in (8044,8046):
    with opener.open(f'http://127.0.0.1:{port}/metrics',timeout=4) as response:
        s=response.read().decode()
    for kind in ('running','waiting'):
        counts=re.findall(r'^vllm:num_requests_'+kind+r'\{[^}]+\}\s+([0-9.]+)',s,re.M)
        assert counts and all(float(c)==0 for c in counts), (port,kind,counts)
PY
for lane in 45 67; do tmux send-keys -t "vllm:spork19-$lane" C-c; done
bash local_repro/stock_repeat/launch.sh
tmux new-window -d -t train: -n spork19-monitor "cd '$PWD' && bash local_repro/stock_repeat/monitor.sh"
tmux new-window -d -t train: -n spork19-report "cd '$PWD' && bash local_repro/stock_repeat/finish.sh"
