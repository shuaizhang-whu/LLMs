"""Read the local checkpoint and match it against the author's published fingerprint."""
import hashlib
import json
import subprocess
from pathlib import Path

from audit import HERE, ROOT, dump

revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','origin/main'],text=True).strip()
rel = 'docs/validation/20261031-gpu/model-fingerprints.json'
author = json.loads(subprocess.check_output(['git','-C',str(ROOT),'show',revision+':'+rel]))['Qwen3.5-35B-A3B']
root=Path('/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B')
refs=dict(author['config_and_tokenizer_sha256'])
refs.update({k:v['sha256'] for k,v in author['weights']['files'].items()})
files={}
for name,expected in refs.items():
    with (root/name).open('rb') as reader:
        actual=hashlib.file_digest(reader,'sha256').hexdigest()
    files[name]=dict(sha256=actual,expected_sha256=expected,match=actual==expected)
    print(name,'match' if actual==expected else 'DIFFERENT',flush=True)
dump(HERE/'results'/'model_fingerprint.json',dict(reference_commit=revision,reference_file=rel,
      author_upstream_revision=author['upstream_revision'],matched=sum(r['match'] for r in files.values()),files=files))
