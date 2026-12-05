D=/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_airline_retail_v1
export SPORK_CODEX_ENV=/data/zhangs/anaconda3/envs/spork
export SPORK_Q35_MODEL=/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B
export SPORK_Q35_PORT=8035 SPORK_Q35_DEVICES=6,7 SPORK_Q35_TP=2 SPORK_Q35_REFERENCE_GDN=0 SPORK_Q35_HEAD_DTYPE=model
source "$D/runtime/scripts/qwen35_env.sh"
compat="$SPORK_CODEX_ENV/.cuda-compat/usr/local/cuda-13.0/compat"
export LD_LIBRARY_PATH="$compat:${LD_LIBRARY_PATH:-}" LIBRARY_PATH="$compat:${LIBRARY_PATH:-}" JE_ARROW_MALLOC_CONF=background_thread:false
export SPORK_EXPERIMENT_PROFILE=qwen35_moe_airline_retail
cd "$D/runtime"
