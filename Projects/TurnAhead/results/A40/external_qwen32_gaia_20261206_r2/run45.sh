#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
export https_proxy=http://127.0.0.1:17897 http_proxy=http://127.0.0.1:17897 HTTP_PROXY=http://127.0.0.1:17897 HTTPS_PROXY=http://127.0.0.1:17897
until [[ -f gate67.json ]]; do
    if ! tmux list-windows -t train -F '#{window_name}' | grep -Fxq gaia-67-r2; then
        echo "GPU 6/7 preflight exited before writing gate67.json"; exit 1
    fi
    sleep 15
done
python -c 'import sys,json;sys.exit(not json.load(open("gate67.json"))["passed"])'
bash queue.sh bfcl
bash release.sh gaia-origin
