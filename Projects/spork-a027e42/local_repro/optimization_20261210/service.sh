#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 67
work="$root/local_repro/optimization_20261210"
case "$1" in
67) cards=6,7; port=8067 ;;
01) cards=0,1; port=8061 ;;
45) cards=4,5; port=8065 ;;
*) exit 2 ;;
esac
if nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{busy=1} END {exit !busy}'; then echo "GPU pair $cards occupied"; exit 1; fi
export CUDA_VISIBLE_DEVICES="$cards" CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
export PATH="$server_env/bin:$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TORCH_CUDA_ARCH_LIST=8.6 CUDAARCHS=86-real
export MAX_JOBS=3 TORCHINDUCTOR_COMPILE_THREADS=2
echo "$$" > "$work/server-$1.pid"
exec "$server_env/bin/python" -m vllm.entrypoints.openai.api_server \
  --model "$weights" --served-model-name qwen35-a3b --host 127.0.0.1 --port "$port" \
  --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization .92 \
  --language-model-only --disable-custom-all-reduce --enable-prefix-caching --mamba-cache-mode align \
  --generation-config vllm --trust-remote-code --max-logprobs 20 --max-num-seqs 16 --max-num-batched-tokens 4096
