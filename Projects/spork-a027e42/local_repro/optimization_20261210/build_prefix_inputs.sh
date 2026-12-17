set -euo pipefail
work=$(cd "$(dirname "$0")" && pwd)
source "$work/../common.sh" 67
export CUDA_VISIBLE_DEVICES=''
exec "$client_python" "$work/prefix_inputs.py" > "$work/prefix_inputs.log" 2>&1
