#!/bin/bash
set -eu
source "$(dirname "$0")/env.sh"
export ARM="$1"
exec bash scripts/serve_qwen32_eval.sh invariant
