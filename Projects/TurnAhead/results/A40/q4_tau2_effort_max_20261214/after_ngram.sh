#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Waiting for the Qwen3.5 n-gram run to finish and release GPU 6/7"
until [[ -s /data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_tau2_ngram_20261214/released.json ]]; do sleep 30; done
exec bash start.sh
