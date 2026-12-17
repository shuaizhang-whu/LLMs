#!/usr/bin/env bash
set -eu
work=$(cd "$(dirname "$0")" && pwd)
source "$work/../common.sh" 67
export CUDA_VISIBLE_DEVICES=''
exec "$client_python" -u "$work/verify.py" > "$work/verify.log" 2>&1
