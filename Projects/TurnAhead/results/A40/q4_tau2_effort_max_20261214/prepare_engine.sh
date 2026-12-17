#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
envroot=/data/zhangs/LLMs/environments/q4-vllm0350
tools=$envroot-tools
wheel="$tools/vllm-0.35.0rc1.dev933+gf0bbc81ec-cp311-abi3-manylinux_2_28_x86_64.whl"
export UV_CACHE_DIR="$envroot-cache" UV_HTTP_TIMEOUT=300
# Stable 0.35.0 supplies the CUDA 13 and torch 2.14 stack. The official nightly
# adds the qwen4_moe checkpoint and config mappings missing in the stable build.
while kill -0 1852686 2>/dev/null || kill -0 1854032 2>/dev/null; do sleep 8; done
test -s "$wheel"
"$envroot/bin/python" -c 'import importlib.metadata as m; print("CUDA bootstrap",m.version("torch"),m.version("vllm")); assert m.version("torch").startswith("2.14.")'
"$tools/bin/uv" pip install --python "$envroot/bin/python" --no-deps "$wheel"
"$tools/bin/uv" pip freeze --python "$envroot/bin/python" > server-packages.txt
"$tools/bin/uv" pip check --python "$envroot/bin/python" > server-deps.log 2>&1 || cat server-deps.log
"$envroot/bin/python" - <<'PY'
from importlib.metadata import version,distribution
import json
from pathlib import Path
assert 'Qwen4MoeForConditionalGeneration' in Path(distribution('vllm').locate_file('vllm/model_executor/models/registry.py')).read_text()
data = {d:version(d) for d in ("vllm","torch","triton","transformers","flashinfer-python")}
print(data)
Path("engine.json").write_text(json.dumps(data,indent=2)+"\n")
PY
date
