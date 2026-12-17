#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./gpu_env.sh
if [[ -n "$(nvidia-smi -i 6,7 --query-compute-apps=pid --format=csv,noheader)" ]] || [[ -n "$(ss -Hltn 'sport = :8067')" ]]; then
    echo "GPU 6/7 or port 8067 occupied" >&2
    exit 1
fi
test -s engine.json
echo "$$" > server.pid
exec "$envroot/bin/python" -m vllm.entrypoints.openai.api_server \
    --model /data/zhangs/LLMs/Models/Qwen4-35B-A3B --served-model-name qwen4-35b-a3b \
    --host 127.0.0.1 --port 8067 --tensor-parallel-size 2 --dtype bfloat16 \
    --max-model-len 40960 --gpu-memory-utilization 0.92 --language-model-only \
    --disable-custom-all-reduce --enable-prefix-caching --kv-cache-dtype bfloat16 \
    --attention-config '{"indexer_kv_dtype":"bf16"}' \
    --engram-config '{"cpu_offload":true,"dp_shared_memory":false}' \
    --generation-config vllm --trust-remote-code --max-logprobs 20 --max-num-seqs 16 \
    --max-num-batched-tokens 4096 --no-enable-flashinfer-autotune --no-async-scheduling \
    --speculative-config '{"method":"ngram","num_speculative_tokens":20,"prompt_lookup_max":20,"prompt_lookup_min":2}' \
    --safetensors-load-strategy prefetch --safetensors-prefetch-num-threads 2 \
    --compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}'
