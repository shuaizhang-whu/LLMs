"""Release our 0/1 server after the last verified measurement on those GPUs."""
import datetime
import json
import os
import re
import signal
import time
import urllib.error
import urllib.request
from pathlib import Path

work=Path(__file__).resolve().parent
arms=("serial","ref","cap2","read","stream","both")
def log(s):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"),s,flush=True)
while not all((work/"runs/full2/01"/arm/"verified.ok").is_file() for arm in arms):
    time.sleep(20)
pid=int((work/"server-01.pid").read_text())
argv=Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
assert b"vllm.entrypoints.openai.api_server" in argv and argv[argv.index(b"--port")+1]==b"8061"
assert b"CUDA_VISIBLE_DEVICES=0,1" in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
for attempt in range(120):
    with urllib.request.urlopen("http://127.0.0.1:8061/metrics",timeout=8) as resp:
        metrics=resp.read().decode()
    values=re.findall(r'^vllm:num_requests_(?:running|waiting)\{[^}]*\}\s+([\d.eE+-]+)',metrics,re.M)
    if values and not any(float(v) for v in values):
        break
    time.sleep(5)
else:
    raise RuntimeError("The 0/1 service has active requests; inspect before release.")
log(f"Verified full2/01 for six arms; gracefully stopping our idle vLLM PID {pid}.")
os.kill(pid,signal.SIGTERM)
while Path(f"/proc/{pid}").exists():
    time.sleep(2)
log("Our 0/1 API process stopped.")
(work/"gpu01_released.json").write_text(json.dumps(dict(pid=pid,time=datetime.datetime.now().astimezone().isoformat()),indent=2)+"\n")
