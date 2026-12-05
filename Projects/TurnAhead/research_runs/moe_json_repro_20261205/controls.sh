#!/usr/bin/env bash
set -euo pipefail
cd /data/zhangs/LLMs/Projects/TurnAhead
out="$PWD/research_runs/moe_json_repro_20261205"
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
source scripts/codex_env.sh
"$SPORK_CODEX_ENV/bin/python" -u "$out/xml_replay.py" > "$out/xml_replay.log" 2>&1
"$SPORK_CODEX_ENV/bin/python" -u "$out/reference_check.py" > "$out/upstream.log" 2>&1
