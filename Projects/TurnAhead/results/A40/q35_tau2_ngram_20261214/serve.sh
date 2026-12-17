#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export CUDA_VISIBLE_DEVICES=6,7
if [[ -n "$(nvidia-smi -i 6,7 --query-compute-apps=pid --format=csv,noheader)" ]] || [[ -n "$(ss -Hltn 'sport = :8068')" ]]; then
    echo "GPU 6/7 or port 8068 is occupied" >&2
    exit 1
fi
export CUDA_HOME=/usr/local/cuda-12.8 CUDA_PATH=/usr/local/cuda-12.8
envroot=/data/zhangs/LLMs/environments/spork-vllm0191
export PYTHONPATH="$PWD/overlay${PYTHONPATH:+:$PYTHONPATH}" PYTHONDONTWRITEBYTECODE=1
echo 'a6b77c51c0f2497a6a659140b07139de0b860c45cac0d25d9ae36d0dee118da9  overlay/vllm/v1/core/single_type_kv_cache_manager.py' | sha256sum -c -
echo 'vLLM 0.19.1 + upstream #39562, run-local MambaManager backport'
echo '4970e579e6fb369cf5f6c76397c1e69796bb7ebd3b3bfad56839f43ca4291253  overlay/vllm/v1/worker/mamba_utils.py' | sha256sum -c -
echo 'GDN align: materialize the accepted state for non-draft steps'
export PATH="$envroot/bin:$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn TORCH_CUDA_ARCH_LIST=8.6 CUDAARCHS=86-real
export MAX_JOBS=3 TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
echo "$$" > server.pid
exec "$envroot/bin/python" -m vllm.entrypoints.openai.api_server \
    --model /data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B --served-model-name qwen35-a3b \
    --host 127.0.0.1 --port 8068 --tensor-parallel-size 2 --dtype bfloat16 \
    --max-model-len 40960 --gpu-memory-utilization .92 --language-model-only \
    --disable-custom-all-reduce --enable-prefix-caching --mamba-cache-mode align \
    --generation-config vllm --trust-remote-code --max-logprobs 20 --max-num-seqs 16 \
    --max-num-batched-tokens 4096 --no-async-scheduling \
    --speculative-config '{"method":"ngram","num_speculative_tokens":20,"prompt_lookup_max":20,"prompt_lookup_min":2}'
