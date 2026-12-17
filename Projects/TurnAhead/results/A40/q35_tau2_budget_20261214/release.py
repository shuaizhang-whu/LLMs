"""Return the two study GPUs only after all stages finish on our own endpoint."""
import datetime
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
import urllib.request

import fcntl
import sys
from spork_core.evaluation_artifacts import read_completed, record_path
here = Path(__file__).resolve().parent
previous = sys.argv[1]=="previous"
work = here.parent/"q35_tau2_serial_4096_20261214" if previous else here
lock = (here.parents[1]/"controller_online_8067.lock").open("a+")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
if previous:
    path = work/"formal"
    plan = json.loads((path/"manifest.json").read_text())
    if len(plan["schedule"]) != 310 or any(read_completed(record_path(path,item),item) is None for item in plan["schedule"]):
        raise RuntimeError("Serial evaluation incomplete")
else:
    for stage,expected in (("smoke",3),("formal",930),("control8k",18)):
        if json.loads((work/stage/"complete.json").read_text())["count"] != expected:
            raise RuntimeError(f"{stage} incomplete")
pid = int((work/"server.pid").read_text())
proc = Path(f"/proc/{pid}")
args = [value.decode() for value in (proc/"cmdline").read_bytes().split(b"\0") if value]
env = (proc/"environ").read_bytes().split(b"\0")
pane = int(subprocess.check_output(["tmux","display-message","-p","-t",
           "vllm:0.0" if previous else "vllm:q35-budget67","#{pane_pid}"],text=True))
if previous:
    assert pid == 462672 and proc.joinpath("status").read_text().split("PPid:")[1].split()[0] == str(pane)
else:
    assert pid == pane
if (proc.joinpath("cwd").resolve()!=work or "vllm.entrypoints.openai.api_server" not in args or
        args[args.index("--port")+1] != "8067" or b"CUDA_VISIBLE_DEVICES=6,7" not in env or
        args[args.index("--max-model-len")+1] != ("40960" if previous else "131072") or
        args[args.index("--model")+1] != "/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B"):
    raise RuntimeError("Service identity no longer matches recorded launch")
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
              formal=310 if previous else 930)
(here/("previous_released.json" if previous else "released.json")).write_text(json.dumps(record,indent=2)+"\n")
print(record,flush=True)
