"""Wait for this evaluation, verify its sealed outputs, then return its two GPUs."""
import datetime
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request

work = Path(__file__).resolve().parent
progress = work/"formal/progress.json"
while not (progress.exists() and json.loads(progress.read_text())["done"] == 1240):
    time.sleep(30)
subprocess.run([sys.executable,str(work/"report.py")],check=True)
pid = int((work/"server.pid").read_text())
proc = Path(f"/proc/{pid}")
args = [value.decode() for value in (proc/"cmdline").read_bytes().split(b"\0") if value]
env = (proc/"environ").read_bytes().split(b"\0")
pane = subprocess.check_output(["tmux","display-message","-p","-t","vllm:ta35_67","#{pane_pid}"],text=True).strip()
if (str(pid) != pane or "vllm.entrypoints.openai.api_server" not in args or
        args[args.index("--port")+1] != "8067" or b"CUDA_VISIBLE_DEVICES=6,7" not in env):
    raise RuntimeError("Service identity no longer matches the recorded launch")
workers = {int(v) for v in re.findall(r"Worker_TP[01] pid=(\d+)", (work/"server.log").read_text())}
for _ in range(15):
    with urllib.request.urlopen("http://127.0.0.1:8067/metrics",timeout=3) as reply:
        gauges = [float(line.rsplit(" ",1)[-1]) for line in reply.read().decode().splitlines()
                  if line.startswith(("vllm:num_requests_running{","vllm:num_requests_waiting{"))]
    if gauges and not any(gauges):
        break
    time.sleep(2)
else:
    raise RuntimeError("The experiment endpoint still has active work")
os.kill(pid,signal.SIGTERM)
for _ in range(60):
    active = subprocess.check_output(["nvidia-smi","-i","6,7","--query-compute-apps=pid",
                                      "--format=csv,noheader,nounits"],text=True)
    our_workers = workers & {int(p) for p in active.split() if p.isdigit()}
    with socket.socket() as sock:
        sock.settimeout(.5)
        port_closed = sock.connect_ex(("127.0.0.1",8067)) != 0
    if port_closed and not our_workers:
        break
    time.sleep(2)
else:
    raise RuntimeError("vLLM shutdown has not completed")
record = dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),api_pid=pid,
              worker_pids=sorted(workers),port_closed=port_closed,remaining_own_gpu_pids=sorted(our_workers),
              results=1240)
(work/"released.json").write_text(json.dumps(record,indent=2)+"\n")
print(record,flush=True)
