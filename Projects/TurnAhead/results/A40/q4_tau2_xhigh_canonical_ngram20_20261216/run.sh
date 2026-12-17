#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
echo "Preparing Qwen4 xhigh canonical history on the original 155 tasks at $(date -Is)"
"$python" -u study.py
echo "Waiting for the Qwen4 endpoint on cards 6/7 at $(date -Is)"
while ! curl --noproxy '*' --max-time 4 -fs http://127.0.0.1:8067/health >/dev/null; do
    test "$(cat server.pid)" = "$(tmux display-message -p -t vllm:q4-ng20-67 '#{pane_pid}')" || exit 1
    sleep 10
done
test "$(cat server.pid)" = "$(tmux display-message -p -t vllm:q4-ng20-67 '#{pane_pid}')"
grep -E 'Initialized PLE embedding .*weight_device=cpu' server.log | tail -n 2
grep -m1 "speculative_config=SpeculativeConfig(method='ngram'.*num_spec_tokens=20)" server.log > engine_config.log
grep -m1 "'prompt_lookup_max': 20, 'prompt_lookup_min': 2" server.log >> engine_config.log
echo "Running ngram-20 smoke then formal at $(date -Is)"
rc=0
"$python" -u study.py --run || rc=$?
if [[ ! -s formal/complete.json ]]; then exit "$rc"; fi
"$python" -u release.py >> release.log 2>&1 || echo "Check release.log for GPU status"
"$python" -u report.py
exit "$rc"
