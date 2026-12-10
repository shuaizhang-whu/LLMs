root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
export SPORK_REPO_ROOT="$root" SPORK_TAU2_ROOT=/data/zhangs/LLMs/Projects/spork/tau2-bench
export TAU2_DATA_DIR="$SPORK_TAU2_ROOT/data"
export PYTHONPATH="$root:$SPORK_TAU2_ROOT/src"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export LITELLM_LOCAL_MODEL_COST_MAP=True JE_ARROW_MALLOC_CONF=background_thread:false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
server_env=/data/zhangs/LLMs/environments/spork-vllm0191
client_python=/data/zhangs/anaconda3/envs/spork/bin/python
weights=/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B
renderer=/data/zhangs/LLMs/Models/Qwen3-4B
case "${1:-}" in
45) cards=4,5; port=8044; lo=0; hi=78 ;;
67) cards=6,7; port=8046; lo=78; hi=155 ;;
*) echo "Specify GPU pair 45 or 67" >&2; exit 2 ;;
esac
