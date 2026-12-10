#!/usr/bin/env bash
set -euo pipefail
envdir=/data/zhangs/LLMs/environments/spork-vllm0191
export UV_CACHE_DIR="$envdir/.uv-cache" UV_LINK_MODE=hardlink UV_HTTP_TIMEOUT=180
export NO_PROXY=localhost,127.0.0.1,pypi.org,files.pythonhosted.org
export no_proxy="$NO_PROXY"
"$envdir/bin/uv" pip install --python "$envdir/bin/python" --index-url https://pypi.org/simple 'vllm==0.19.1' 'transformers==5.5.4'
"$envdir/bin/uv" pip freeze --python "$envdir/bin/python" > "$(dirname "$0")/server-packages.txt"
