#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
export CUDA_VISIBLE_DEVICES=''
arm=$1
shift
ids=$("$SPORK_CODEX_ENV/bin/python" -c 'import json,sys;print(",".join(t["group_id"] for t in json.load(open(sys.argv[1]))["tasks"]))' "$R/run_plan.json")
"$SPORK_CODEX_ENV/bin/python" -u scripts/run_successor_full_eval.py --scope all --task-ids "$ids" --configs nospec --task-split /data/zhangs/LLMs/Projects/TurnAhead/prefix_data/datasets/controller_stage3_20261008_213013_wi87e7du/task_split.json --serving-mode invariant --seed 42 --max-turns 8 --max-tokens 8192 --tool-floor 2 --repetitions 1 --output "$R/$arm" --model "$SPORK_CODEX_MODEL" --base-url http://127.0.0.1:8032/v1 "$@" 2>&1 | tee -a "$R/$arm.launch.log"
