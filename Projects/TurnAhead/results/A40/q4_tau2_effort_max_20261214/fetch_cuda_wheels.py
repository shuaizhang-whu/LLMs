"""Fetch the two large CUDA bootstrap wheels in resumable ranges, verified against PyPI."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen, Request

out = Path('/data/zhangs/LLMs/environments/q4-vllm0350-tools/wheels')
out.mkdir(exist_ok=True)
size = 8*1024*1024
def fetch(start):
    stop = min(start+size, entry['size'])-1
    part = out / (entry["file"]+f'.{start}')
    if part.exists() and part.stat().st_size == stop-start+1:
        return part
    req = Request(entry["url"].replace("files.pythonhosted.org", "pypi.tuna.tsinghua.edu.cn"),
                  headers={"Range":f"bytes={start}-{stop}"})
    with urlopen(req,timeout=90) as src:
        assert src.status == 206 and src.headers.get("Content-Range") == f"bytes {start}-{stop}/{entry['size']}"
        data = src.read()
        assert len(data)==stop-start+1
        part.write_bytes(data)
    print(entry['file'].split('-')[0],start,stop,flush=True)
    return part
for name in ("torch", "nvidia-cudnn-cu13"):
    entry = json.loads(Path(name+"-wheel.json").read_text())
    wheel = out / entry['file']
    if wheel.is_file() and hashlib.file_digest(wheel.open('rb'),'sha256').hexdigest()==entry['sha256']:
        continue
    with cf.ThreadPoolExecutor(4) as pool:
        parts=list(pool.map(fetch, range(0,entry['size'],size)))
    digest=hashlib.sha256()
    with wheel.with_suffix(".tmp").open('wb') as f:
        for p in parts:
            data=p.read_bytes()
            digest.update(data)
            f.write(data)
    assert digest.hexdigest()==entry['sha256']
    wheel.with_suffix(".tmp").replace(wheel)
    print("verified",wheel,entry["sha256"],flush=True)
    for p in parts:
        p.unlink()
