#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
echo "Waiting for the verified isolated CUDA environment. See finish-engine.log"
while [[ ! -s env-ready.json ]]; do
    tmux list-windows -t train -F '#W' | grep -Fxq 'q4-bootstrap' || { echo "Check finish-engine.log"; exit 1; }
    sleep 8
done
echo "Starting the BF16 endpoint at $(date -Is)"
exec bash serve.sh
