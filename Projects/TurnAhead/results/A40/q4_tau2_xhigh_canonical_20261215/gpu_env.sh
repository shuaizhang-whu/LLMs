#!/usr/bin/env bash
envroot=/data/zhangs/LLMs/environments/q4-vllm0350
export CUDA_HOME=/data/zhangs/anaconda3/envs/spork CUDA_PATH=/data/zhangs/anaconda3/envs/spork
compat="$CUDA_HOME/.cuda-compat/usr/local/cuda-13.0/compat"
export PATH="$envroot/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$compat" LIBRARY_PATH="$compat"
export FLASHINFER_NVCC="$CUDA_HOME/bin/nvcc"
# The conda CUDA compiler lacks the cuRAND headers provided by this venv.
export CPATH="$envroot/lib/python3.12/site-packages/nvidia/cu13/include${CPATH:+:$CPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export TORCH_CUDA_ARCH_LIST=8.6 CUDAARCHS=86-real FLASHINFER_CUDA_ARCH_LIST=8.6
export MAX_JOBS=3 TORCHINDUCTOR_COMPILE_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=6,7
unset PYTHONPATH
