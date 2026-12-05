#!/usr/bin/env bash
# Run inside the vllm tmux session. Example: bash scripts/serve_successor.sh Qwen3-4B 4
set -euo pipefail
SPORK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$SPORK_ROOT"
SPORK_PYTHON=${SPORK_PYTHON:-python}
SPORK_ENV=$("$SPORK_PYTHON" -c 'import sys; print(sys.prefix)')
export PATH="$SPORK_ENV/bin:$PATH"
export PYTHONPATH="$SPORK_ROOT${PYTHONPATH:+:$PYTHONPATH}"
SPORK_MODEL=${1:-Qwen3-4B}
export CUDA_VISIBLE_DEVICES=${2:?Specify idle GPU indices, e.g. 4 or 0,1,2,3}
SPORK_PREFLIGHT_ONLY=${3:-}
if [[ -n "$SPORK_PREFLIGHT_ONLY" && "$SPORK_PREFLIGHT_ONLY" != --preflight-only ]]; then
  printf 'Unknown argument: %s\n' "$SPORK_PREFLIGHT_ONLY" >&2
  exit 2
fi
SPORK_BATCH_INVARIANT=${SPORK_BATCH_INVARIANT:-1}
if [[ "$SPORK_BATCH_INVARIANT" != 0 && "$SPORK_BATCH_INVARIANT" != 1 ]]; then
  printf 'SPORK_BATCH_INVARIANT must be 0 or 1\n' >&2
  exit 2
fi
SPORK_SPECULATION=${SPORK_SPECULATION:-ngram}
if [[ "$SPORK_SPECULATION" != ngram && "$SPORK_SPECULATION" != off ]]; then
  printf 'SPORK_SPECULATION must be ngram or off\n' >&2
  exit 2
fi
SPORK_PORT=${SPORK_PORT:-8016}
SPORK_CONTEXT=${SPORK_CONTEXT:-40960}
SPORK_MODEL_PATH=${SPORK_MODEL_PATH:-$SPORK_ROOT/../../Models/$SPORK_MODEL}
SPORK_MODEL_PATH=$(realpath "$SPORK_MODEL_PATH")
SPORK_TP=$("$SPORK_PYTHON" -c 'import os; print(len(os.environ["CUDA_VISIBLE_DEVICES"].split(",")))')
export CUDA_HOME="$SPORK_ENV"
export CUDA_PATH="$CUDA_HOME"
export FLASHINFER_NVCC="$CUDA_HOME/bin/nvcc"
export NVCC_PREPEND_FLAGS="-I$SPORK_ENV/lib/python3.12/site-packages/nvidia/curand/include"
export LD_LIBRARY_PATH="$SPORK_ENV/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Conda's compiler uses its own sysroot. CUDA driver stubs are for linking
# only; never put this directory in LD_LIBRARY_PATH at runtime.
if [[ -f "$SPORK_ENV/targets/x86_64-linux/lib/stubs/libcuda.so" ]]; then
  export LIBRARY_PATH="$SPORK_ENV/targets/x86_64-linux/lib/stubs${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_BATCH_INVARIANT="$SPORK_BATCH_INVARIANT"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
"$SPORK_PYTHON" - "$SPORK_MODEL_PATH" "$SPORK_PORT" <<'PY'
import json, os, socket, struct, subprocess, sys
from pathlib import Path
from importlib.metadata import version
if not version('vllm').startswith('0.29.'):
    raise SystemExit('This launcher requires vLLM 0.29.x')
root = Path(sys.argv[1])
config = json.loads((root / 'config.json').read_text())
text_config = config.get('text_config', config)
if ('linear_attention' in text_config.get('layer_types', [])
        and config.get('model_type', '').startswith(('qwen3_5', 'qwen3_next'))
        and os.environ['VLLM_BATCH_INVARIANT'] == '1'):
    raise SystemExit('Qwen GDN attention does not support batch invariance in this vLLM 0.29 setup. '
                     'Use SPORK_BATCH_INVARIANT=0 with the separate Qwen3.5 evaluation; '
                     'do not resume an experiment that requires batch invariance on that server.')
index = json.loads((root / 'model.safetensors.index.json').read_text())
for name in sorted(set(index['weight_map'].values())):
    p = root / name
    if not p.is_file():
        raise SystemExit(f'Missing weight shard: {p}')
    with p.open('rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        header = json.loads(f.read(n))
    expected = 8 + n + max(v['data_offsets'][1] for k,v in header.items() if k != '__metadata__')
    if p.stat().st_size != expected:
        raise SystemExit(f'Incomplete weight shard: {p}')
with socket.socket() as s:
    s.bind(('127.0.0.1', int(sys.argv[2])))
selected = {int(i) for i in os.environ['CUDA_VISIBLE_DEVICES'].split(',')}
rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                               '--format=csv,noheader,nounits'], text=True)
seen = set()
for row in rows.splitlines():
    idx, mem, util = (int(x.strip()) for x in row.split(','))
    if idx in selected:
        seen.add(idx)
        if mem > 1024 or util > 5:
            raise SystemExit(f'GPU {idx} is busy: {mem} MiB, utilization {util}%')
if seen != selected:
    raise SystemExit('Unknown GPU index')
print(f'Preflight passed: {root.name}, GPUs {sorted(selected)}, vLLM {version("vllm")}, '
      f'batch_invariant={os.environ["VLLM_BATCH_INVARIANT"]}', flush=True)
PY
if [[ "$SPORK_PREFLIGHT_ONLY" == --preflight-only ]]; then
  exit 0
fi
mkdir -p results
SPORK_SERVER_LOG=${SPORK_SERVER_LOG:-$(mktemp "$SPORK_ROOT/results/server_successor_XXXXXX.log")}
printf 'Server log: %s\n' "$SPORK_SERVER_LOG"
SPORK_MODEL_EXTRA=()
SPORK_SPECULATION_ARGS=()
if [[ "$SPORK_SPECULATION" == ngram ]]; then
  SPORK_SPECULATION_ARGS+=(--speculative-config '{"method":"ngram","num_speculative_tokens":20,"prompt_lookup_max":20,"prompt_lookup_min":2}')
fi
if [[ "$SPORK_MODEL" == Qwen3.5-* ]]; then
  # This experiment is text-only. Qwen3.5 uses hybrid recurrent attention;
  # vLLM's supported prefix-cache mode for this architecture is align.
  SPORK_MODEL_EXTRA+=(--language-model-only --mamba-cache-mode align)
fi
"$SPORK_PYTHON" launch_vllm_spork_http.py \
  --model "$SPORK_MODEL_PATH" --served-model-name "$SPORK_MODEL" \
  --host 127.0.0.1 --port "$SPORK_PORT" --tensor-parallel-size "$SPORK_TP" \
  --dtype bfloat16 --max-model-len "$SPORK_CONTEXT" --gpu-memory-utilization 0.85 \
  --trust-remote-code --max-logprobs 20 --max-num-seqs 4 \
  --max-num-batched-tokens 2048 --no-async-scheduling \
  "${SPORK_SPECULATION_ARGS[@]}" \
  "${SPORK_MODEL_EXTRA[@]}" \
  2>&1 | tee "$SPORK_SERVER_LOG"
