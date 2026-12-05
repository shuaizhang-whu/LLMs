R=/data/zhangs/LLMs/Projects/TurnAhead/results/A40/qwen32_origin_nospec_v1
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork SPORK_CODEX_MODEL=/data/zhangs/LLMs/Models/Qwen3-32B
export SPORK_CHECK_PORT=8032 SPORK_SERVE_DEVICES=4,5 SPORK_SERVE_TP=2
source "$R/runtime/scripts/codex_env.sh"
cd "$R/runtime"
compat="$SPORK_CODEX_ENV/.cuda-compat/usr/local/cuda-13.0/compat"
export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}" LIBRARY_PATH="$compat:${LIBRARY_PATH:-}"
export JE_ARROW_MALLOC_CONF=background_thread:false PYTHONFAULTHANDLER=1
