#!/bin/bash
set -euo pipefail
source "$(dirname "$0")/env.sh"
exec bash scripts/serve_qwen35_9b.sh "$1"
