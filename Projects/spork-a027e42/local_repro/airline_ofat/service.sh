#!/usr/bin/env bash
set -eu -o pipefail
source "$(dirname "$0")/../common.sh" "$1"
base="${AIRLINE_SERVICE_OUTPUT:-$root/local_repro/airline_ofat/$1/$2}"
if nvidia-smi -i "$cards" --query-gpu=memory.used --format=csv,noheader,nounits | awk '$1>2048{busy=1} END{exit !busy}'; then echo "GPU $cards occupied"; exit 1; fi
export CUDA_VISIBLE_DEVICES="$cards" CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
export PATH="$server_env/bin:$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export VLLM_WORKER_MULTIPROC_METHOD=spawn TORCH_CUDA_ARCH_LIST=8.6 CUDAARCHS=86-real
export MAX_JOBS=3 TORCHINDUCTOR_COMPILE_THREADS=2
extra=()
case "$2" in
stock) ;;
batch) extra+=(--max-num-batched-tokens 4096);;
reduce) extra+=(--disable-custom-all-reduce);;
*) exit 2;;
esac
echo "$$" > "$base/server.pid"
exec "$server_env/bin/python" -m vllm.entrypoints.openai.api_server --model "$weights" --served-model-name qwen35-a3b --host 127.0.0.1 --port "$port" --tensor-parallel-size 2 --dtype bfloat16 --max-model-len 40960 --gpu-memory-utilization .85 --trust-remote-code --max-logprobs 20 --enable-prefix-caching "${extra[@]}"
