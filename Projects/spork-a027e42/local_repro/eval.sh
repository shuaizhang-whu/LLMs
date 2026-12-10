#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
phase=${2:?precheck or formal}
configs=baseline,d1_d2
batch_tokens=4096
case "$phase" in
precheck|precheck_reverse|precheck_batch8192|precheck_stock|precheck_stock_repeat) lo=$("$client_python" -c 'import json; print(json.load(open("local_repro/plan.json"))["precheck_index"])'); hi=$((lo+1));;
formal) ;;
reverse) configs=d1_d2,baseline ;;
stock_repeat) if [[ "$1" == 45 ]]; then configs=d1_d2,baseline; fi ;;
batch8192|stock) if [[ "$1" == 67 ]]; then configs=d1_d2,baseline; fi ;;
*) exit 2 ;;
esac
if [[ "$phase" == *batch8192 ]]; then batch_tokens=8192; fi
if [[ "$phase" == *stock* ]]; then
    folder=${phase#precheck_}
    server_log="local_repro/$folder/serve-$1.log"
    grep -q 'enable_prefix_caching=True' "$server_log"
    batch_tokens=$("$client_python" -c 'import re,sys; s=open(sys.argv[1]).read(); print(re.search(r"compile_ranges_endpoints.+?\[(\d+)\]",s)[1])' "$server_log")
fi
destination="$root/local_repro/results/$phase/$1"
if [[ -d "$destination" ]]; then echo "Output already exists: $destination"; exit 1; fi
export CUDA_VISIBLE_DEVICES=''
"$client_python" local_repro/audit.py service "$port" "$destination"
exec "$client_python" -u spork_unified_eval.py --benchmark tau2 --model-url "http://127.0.0.1:$port/v1" \
  --model-name qwen35-a3b --tokenizer-path "$renderer" --configs "$configs" --enable-thinking --n 155 --start "$lo" --end "$hi" \
  --seed 42 --tau2-floor 2 --max-turns 8 --max-tokens 32768 --d2-max-retries 5 --d2-confidence-threshold 0.90 \
  --d2-retry-token-step 50 --d2-probe-max-tokens 160 --warmup-requests 0 \
  --server-tag "A40-$1-vllm0191-plain" --server-tp 2 --server-max-model-len 40960 --server-max-num-batched-tokens "$batch_tokens" \
  --server-parser-mode 'client JSON' --results-root "$destination"
