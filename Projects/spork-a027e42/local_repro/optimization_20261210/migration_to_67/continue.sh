#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../../common.sh" 67
export CUDA_VISIBLE_DEVICES=''
exec "$client_python" -u "$here/continue.py" >> "$here/controller.log" 2>&1
