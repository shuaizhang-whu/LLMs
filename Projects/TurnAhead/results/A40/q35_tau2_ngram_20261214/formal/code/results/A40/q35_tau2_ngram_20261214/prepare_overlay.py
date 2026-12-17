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
for directory, skip in (('.', ('v1',)), ('v1', ('core','worker')), ('v1/core', (name,)),
                        ('v1/worker', ('mamba_utils.py',))):
    folder = target / directory
    folder.mkdir(exist_ok=True, parents=True)
    for path in (root / directory).iterdir():
        if path.name in skip or path.name == '__pycache__':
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

# In align mode, transitions from a multi-token acceptance to a decode
# with no draft must materialize the last accepted GDN state in slot 0.
# On the next non-draft forward v0.19.1 never passes the acceptance count.
worker = Path("v1/worker/mamba_utils.py")
vanilla = (root / worker).read_bytes()
assert sha256(vanilla).hexdigest() == "f2b4192646ccc9c4fb2862d464e94550c6ebb9cf63aa778c303dabbc98048f07"
old = "        if prev_state_idx != -1 and prev_state_idx != curr_state_idx:"
new = """        # Non-draft GDN reads offset zero. Use the existing align copy
        # for both the SSM slot and the conv slice, including mixed batches.
        restore_accepted = (
            input_batch.num_accepted_tokens_cpu[i] > 1
            and not scheduler_output.scheduled_spec_decode_tokens.get(req_id)
        )
        if prev_state_idx != -1 and (prev_state_idx != curr_state_idx or restore_accepted):"""
assert vanilla.decode().count(old) == 1
updated = vanilla.decode().replace(old, new)
assert not (target / worker).is_symlink()
if not (target / worker).exists():
    with (target / worker).open('x') as f:
        f.write(updated)
assert (target / worker).read_text() == updated
print("GDN align state restore:", target / worker, sha256(updated.encode()).hexdigest())
