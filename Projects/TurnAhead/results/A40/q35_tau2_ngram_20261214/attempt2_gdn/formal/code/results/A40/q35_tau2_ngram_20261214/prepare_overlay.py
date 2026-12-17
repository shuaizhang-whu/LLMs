"""Run-local backport of vLLM PR #39562. Keep the shared vLLM tree read-only."""
from pathlib import Path
from hashlib import sha256
import subprocess

here = Path(__file__).resolve().parent
root = Path("/data/zhangs/LLMs/environments/spork-vllm0191/lib/python3.12/site-packages/vllm")
target = here / 'overlay' / 'vllm'
patch = (here / 'upstream.patch').read_bytes()
assert sha256(patch).hexdigest() == "ad27b81cff46c162a225164c3e79c354d6aac2591362e1a6dad3b35f6a8e5634"
name = 'single_type_kv_cache_manager.py'
src = (root / 'v1' / 'core' / name).read_bytes()
assert sha256(src).hexdigest() == "df7a8b8f5655c9cc15fedecb7de6b44a271d28aeae117f83ee2aa8016a2f612e"
for directory, skip in (('.', 'v1'), ('v1', 'core'), ('v1/core', name)):
    folder = target / directory
    folder.mkdir(exist_ok=True, parents=True)
    for path in (root / directory).iterdir():
        if path.name in (skip, '__pycache__'):
            continue
        link = folder / path.name
        if not link.is_symlink():
            link.symlink_to(path)
        assert link.resolve() == path.resolve()
out = target / 'v1' / 'core' / name
if not out.exists():
    with out.open('xb') as f:
        f.write(src)
    diff = patch[patch.index(b"diff --git a/vllm/v1/core/"):]
    subprocess.run(['patch','--batch','--fuzz=0','--no-backup-if-mismatch','-p1'],
                   input=diff, check=True, cwd=target.parent)
assert not out.is_symlink()
assert out.read_text().count("if num_required_blocks <= len(req_blocks):") == 1
print("vLLM 0.19.1 + PR #39562:", out, sha256(out.read_bytes()).hexdigest())
