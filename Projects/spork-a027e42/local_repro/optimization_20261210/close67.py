import datetime
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request

w=Path(__file__).resolve().parent
assert json.loads((w/"final_metrics.json").read_text())["n_total"]==1860 and (w/"migration_to_67/complete.json").is_file()
pid=int((w/"server-67.pid").read_text())
p=Path(f"/proc/{pid}")
assert p.stat().st_uid==os.getuid()
args=(p/"cmdline").read_bytes().split(b"\0")
assert b"vllm.entrypoints.openai.api_server" in args and args[args.index(b"--port")+1]==b"8067"
assert b"CUDA_VISIBLE_DEVICES=6,7" in (p/"environ").read_bytes().split(b"\0")
workers={int(x) for x in re.findall(r"\(Worker_TP\d+ pid=(\d+)\)",(w/"server-67.log").read_text())}
assert len(workers)==2
with urllib.request.urlopen("http://127.0.0.1:8067/metrics",timeout=5) as resp:
    metrics=resp.read().decode()
values=re.findall(r'^vllm:num_requests_(?:running|waiting)\{[^}]*\}\s+([\d.eE+-]+)',metrics,re.M)
assert len(values)>=2 and all(float(v)==0 for v in values)
(w/"monitor.stop").touch()
for i in range(40):
    windows=subprocess.check_output(["tmux","list-windows","-t","train","-F","#{window_name}"],text=True).splitlines()
    if "opt_watch" not in windows:
        break
    time.sleep(1)
final=json.loads((w/"monitor.jsonl").read_text().splitlines()[-1])
assert not final["errors"] and sum(v for k,v in final["completed"].items() if k.startswith("full"))==1860
os.kill(pid,signal.SIGTERM)
for _ in range(60):
    output=subprocess.check_output(["nvidia-smi","-i","6,7","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    active={int(x) for x in output.splitlines() if x.strip().isdigit()}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8067/health",timeout=1) as response:
            listening=True
    except urllib.error.HTTPError:
        listening=True
    except OSError:
        listening=False
    if not listening and not workers.intersection(active):
        break
    time.sleep(1)
else:
    raise RuntimeError("Graceful stop requested; recheck own workers and socket.")
row=dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
         api_pid=pid,worker_pids=sorted(workers),port=8067,port_closed=True,
         our_remaining_compute_pids=sorted(workers.intersection(active)),completed=1860)
(w/"gpu67_released.json").write_text(json.dumps(row,indent=2)+"\n")
print(json.dumps(row),flush=True)
