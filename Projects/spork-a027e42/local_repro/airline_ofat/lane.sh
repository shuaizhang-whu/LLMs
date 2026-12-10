#!/usr/bin/env bash
set -eu -o pipefail
source "$(dirname "$0")/../common.sh" "$1"
dir="$root/local_repro/airline_ofat"
export AIRLINE_LANE="$1" CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
configs=baseline,d1_d2
cells=(stock batch reduce)
if [[ "$1" == 67 ]]; then configs=d1_d2,baseline; cells=(reduce batch stock); fi
for cell in "${cells[@]}"; do
    base="$dir/$1/$cell"
    if [[ "${2:-}" == attach && "$cell" == "${cells[0]}" ]]; then
        pid=$(cat "$base/server.pid")
        [[ ! -e "$base/verified" && -r /proc/$pid/cmdline ]]
        tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fxq vllm.entrypoints.openai.api_server
    else
        mkdir "$base"
        if curl --noproxy '*' -fsS --connect-timeout 2 "http://127.0.0.1:$port/version" >/dev/null 2>&1; then echo "Port $port busy"; exit 1; fi
        tmux new-window -d -t vllm -n "airline$1" "exec bash '$dir/service.sh' '$1' '$cell' >'$base/server.log' 2>&1"
    fi
    until curl --noproxy '*' -fsS --max-time 3 "http://127.0.0.1:$port/health" >/dev/null 2>&1; do
        tmux list-windows -t vllm -F '#W' | grep -Fxq "airline$1" || { echo "service failed at $base"; exit 1; }
        sleep 4
    done
    pid=$(cat "$base/server.pid")
    cleanup() {
        if [[ -r /proc/$pid/cmdline ]] && tr '\0' '\n' < "/proc/$pid/cmdline" | grep -Fxq vllm.entrypoints.openai.api_server; then kill -TERM "$pid" 2>/dev/null || true; fi
    }
    trap cleanup EXIT
    "$client_python" local_repro/audit.py service "$port" "$base/verified"
    budget=2048
    if [[ "$cell" == batch ]]; then budget=4096; fi
    for stage in smoke timed; do
        export AIRLINE_STAGE="$stage"
        "$client_python" -u "$dir/subset.py" --benchmark tau2 --model-url "http://127.0.0.1:$port/v1" --model-name qwen35-a3b --tokenizer-path "$renderer" --configs "$configs" --enable-thinking --n 43 --seed 42 --tau2-floor 2 --max-turns 8 --max-tokens 32768 --d2-max-retries 5 --d2-confidence-threshold .90 --d2-retry-token-step 50 --d2-probe-max-tokens 160 --warmup-requests 0 --server-tag "A40-$1-$cell" --server-tp 2 --server-max-model-len 40960 --server-max-num-batched-tokens "$budget" --server-parser-mode 'client JSON' --results-root "$base/$stage" > "$base/$stage.log" 2>&1
        "$client_python" - "$base/$stage" "$stage" "$1" <<'PY'
import sys,json
from pathlib import Path
base,stage,lane=sys.argv[1:]
ids=json.loads(Path('local_repro/plan.json').read_text())['tasks']
expected={'retail:11'} if stage=='smoke' else {k for k in (ids[:78] if lane=='45' else ids[78:]) if k.startswith('airline:')}
for arm in ('baseline','d1_d2'):
    rows=[json.loads(p.read_text()) for p in Path(base).glob(f'*/{arm}/*.json')]
    assert len(rows)==len(expected) and {f"{r['domain']}:{r['task_id']}" for r in rows}==expected
    assert all(r['turns'] and all('error' not in t for t in r['turns']) for r in rows)
PY
    done
    cleanup
    for ((attempt=0; attempt<100; attempt++)); do
        if ! nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{busy=1} END{exit !busy}'; then break; fi
        sleep 2
    done
    trap - EXIT
    date -Is > "$base/complete"
done
