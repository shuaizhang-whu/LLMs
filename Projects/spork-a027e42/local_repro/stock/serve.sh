#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" "$1"
if nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{busy=1} END{exit !busy}'; then
    echo "GPU $cards occupied"; exit 1
fi
export CUDA_VISIBLE_DEVICES="$cards" CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
export PATH="$server_env/bin:$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TORCH_CUDA_ARCH_LIST=8.6 CUDAARCHS=86-real
export MAX_JOBS=3 TORCHINDUCTOR_COMPILE_THREADS=2
export MODEL_PATH="$weights" TP=2 PORT="$port" GPU_UTIL=.85 MAX_LEN=40960
python3() {
    "$server_env/bin/python" "$@" --served-model-name qwen35-a3b --host 127.0.0.1 --enable-prefix-caching
}
source "$root/launch_vllm_qwen.sh"
