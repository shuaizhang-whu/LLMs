#!/bin/bash
set -eu
case "$1" in
hotpotqa-ngram) expected="/external_qwen32_serial_ngram_20261206/launch.sh hotpotqa serve";;
gaia-origin) expected="$PWD/serve_origin.sh";;
*) exit 2;;
esac
pane=$(tmux display-message -p -t "vllm:$1" '#{pane_id}')
command=$(tmux display-message -p -t "$pane" '#{pane_start_command}')
[[ "$command" == *"$expected"* ]]
tmux send-keys -t "$pane" C-c
