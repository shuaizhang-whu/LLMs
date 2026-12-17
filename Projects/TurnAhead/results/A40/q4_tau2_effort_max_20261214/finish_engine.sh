#!/usr/bin/env bash
# Complete the isolated installation once the initial uv job has exited.
set -euo pipefail
cd "$(dirname "$0")"
source gpu_env.sh
export CUDA_VISIBLE_DEVICES='' UV_CACHE_DIR="$envroot-cache" UV_HTTP_TIMEOUT=180
tools="$envroot-tools"
uv="$tools/bin/uv"
py="$envroot/bin/python"
wheel="$tools/vllm-0.35.0rc1.dev933+gf0bbc81ec-cp311-abi3-manylinux_2_28_x86_64.whl"
date -Is
echo "Waiting for the initial bootstrap to finish"
while kill -0 1875142 2>/dev/null || kill -0 1854137 2>/dev/null; do sleep 15; done
extras=()
if [[ ! -s engine.json ]]; then
    echo "Using TUNA range downloads verified against the PyPI hashes"
    while kill -0 2181459 2>/dev/null; do sleep 12; done
    for pkg in torch nvidia-cudnn-cu13; do
        path="$tools/wheels/$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["file"])' "$pkg-wheel.json")"
        hash=$("$py" -c 'import json,sys;print(json.load(open(sys.argv[1]))["sha256"])' "$pkg-wheel.json")
        echo "$hash  $path" | sha256sum -c -
        extras+=("$path")
    done
fi
# All other wheels, including nightly-only meteorjson, have been cached already.
"$uv" pip install --python "$py" --offline --index-url https://pypi.org/simple "$wheel" tiktoken 'meteorjson==3.13.0' "${extras[@]}"
"$uv" pip freeze --python "$py" > server-packages.txt
"$uv" pip check --python "$py" |& tee server-deps-final.log
"$py" - <<'PY'
from importlib.metadata import version,distribution
import json
from pathlib import Path
import torch, vllm, meteorjson
assert 'Qwen4MoeForConditionalGeneration' in Path(distribution('vllm').locate_file('vllm/model_executor/models/registry.py')).read_text()
data={d:version(d) for d in ("vllm","torch","triton","transformers","flashinfer-python","meteorjson")}
assert data["vllm"]=="0.35.0rc1.dev933+gf0bbc81ec"
assert data["torch"].startswith("2.14.")
print(data)
Path("engine.json").write_text(json.dumps(data,indent=2)+"\n")
Path("env-ready.json").write_text(json.dumps(data,indent=2)+"\n")
PY
date -Is
