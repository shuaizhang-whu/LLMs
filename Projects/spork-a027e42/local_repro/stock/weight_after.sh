#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../common.sh" 45
until [[ -f local_repro/results/comparison_stock.json ]]; do sleep 10; done
exec ionice -c3 nice -n 15 "$client_python" -u local_repro/check_weights.py
