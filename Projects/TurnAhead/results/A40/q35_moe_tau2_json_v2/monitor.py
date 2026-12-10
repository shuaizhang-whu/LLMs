import collections
import json
import re
import subprocess
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

root = Path(__file__).resolve().parent
lanes = {"origin45": 8034, "methods67": 8035}
seen = {name: {} for name in lanes}
tz = ZoneInfo("Asia/Shanghai")
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def logtext(name):
    path = root / (name + ".eval.log")
    return path.read_text(errors="replace") if path.exists() else ""

def collect(name, port):
    try:
        with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            health = response.status
    except OSError as exc:
        health = str(exc)
    for seal in (root / name / "records").glob("*.json.seal"):
        if seal.name not in seen[name]:
            record = json.loads(seal.with_suffix("").read_text())
            seen[name][seal.name] = (record["config"], record["errors"], record["turn_limit_reached"])
    counts = collections.Counter()
    errors = collections.Counter()
    causes = collections.Counter()
    caps = collections.Counter()
    for arm, issue, cap in seen[name].values():
        counts[arm] += 1
        errors[arm] += bool(issue)
        causes.update(issue)
        caps[arm] += bool(cap)
    lines = logtext(name).splitlines()
    return dict(health=health, sealed=dict(counts), errors=dict(errors), causes=dict(causes),
                turn_limits=dict(caps), current=next((s for s in reversed(lines) if re.match(r"^\[\d+/", s)), ""),
                progress=next((s for s in reversed(lines) if s.startswith("进度 ")), ""))

while not all(re.search(r"^\[\d+/", logtext(name), re.M) for name in lanes):
    time.sleep(3)
start = time.monotonic()
with (root / "monitor_2h.jsonl").open("x", buffering=1) as f:
    for i in range(13):
        time.sleep(max(0, start + i * 600 - time.monotonic()))
        row = dict(check=i, elapsed_s=round(time.monotonic()-start, 2),
                   beijing=datetime.now(tz).isoformat(timespec="seconds"))
        row["lanes"] = {k:collect(k, v) for k,v in lanes.items()}
        row["tmux"] = subprocess.check_output(["tmux","list-panes","-a","-F","#{session_name}:#{window_name} #{pane_pid} #{pane_current_command}"],text=True).splitlines()
        row["gpus"] = subprocess.check_output(["nvidia-smi","-i","4,5,6,7","--query-gpu=index,memory.used,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines()
        line = json.dumps(row, ensure_ascii=False)
        f.write(line+"\n")
        print(line, flush=True)
