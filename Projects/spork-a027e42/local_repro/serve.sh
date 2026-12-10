#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/common.sh"
batch_tokens=${2:-4096}
if nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{busy=1} END {exit !busy}'; then
    echo "GPU $cards occupied"; exit 1
fi
export CUDA_VISIBLE_DEVICES="$cards" CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
export PATH="$server_env/bin:$CUDA_HOME/bin:$PATH"
# Use the A40 host driver and CUDA 12.8, isolated from the old CUDA 13 service.
export LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_CUDA_ARCH_LIST=8.6 CUDAARCHS=86-real
export MAX_JOBS=3 TORCHINDUCTOR_COMPILE_THREADS=2
exec "$server_env/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$weights" --served-model-name qwen35-a3b --host 127.0.0.1 --port "$port" \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization .92 \
  --language-model-only --disable-custom-all-reduce --enable-prefix-caching --mamba-cache-mode align \
  --generation-config vllm --trust-remote-code --max-logprobs 20 --max-num-seqs 16 --max-num-batched-tokens "$batch_tokens"
