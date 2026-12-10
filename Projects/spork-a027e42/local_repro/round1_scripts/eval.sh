#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
phase=${2:?precheck or formal}
case "$phase" in
precheck) lo=$("$client_python" -c 'import json; print(json.load(open("local_repro/plan.json"))["precheck_index"])'); hi=$((lo+1));;
formal) ;;
*) exit 2 ;;
esac
destination="$root/local_repro/results/$phase/$1"
if [[ -d "$destination" ]]; then echo "Output already exists: $destination"; exit 1; fi
export CUDA_VISIBLE_DEVICES=''
"$client_python" local_repro/audit.py service "$port" "$destination"
exec "$client_python" -u spork_unified_eval.py --benchmark tau2 --model-url "http://127.0.0.1:$port/v1" \
  --model-name qwen35-a3b --tokenizer-path "$renderer" --configs baseline,d1_d2 --enable-thinking --n 155 --start "$lo" --end "$hi" \
  --seed 42 --tau2-floor 2 --max-turns 8 --max-tokens 32768 --d2-max-retries 5 --d2-confidence-threshold 0.90 \
  --d2-retry-token-step 50 --d2-probe-max-tokens 160 --warmup-requests 0 \
  --server-tag "A40-$1-vllm0191-plain" --server-tp 2 --server-max-model-len 40960 --server-max-num-batched-tokens 4096 \
  --server-parser-mode 'client JSON' --results-root "$destination"
