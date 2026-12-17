import datetime
import json
import subprocess
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

work = Path(__file__).resolve().parent
def snapshot():
    info = {"time": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}
    released=(work/"gpu01_released.json").exists()
    cards="6,7" if released else "0,1,6,7"
    info["gpus"] = subprocess.check_output(
        ["nvidia-smi", "-i",cards,"--query-gpu=index,memory.used,utilization.gpu,temperature.gpu",
         "--format=csv,noheader,nounits"], text=True).splitlines()
    info["servers"] = {}
    for name, port in [("01",8061),("67",8067)]:
        if name=="01" and released:
            info["servers"][name]="released"
            continue
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=3) as resp:
                state = resp.status
        except OSError as exc:
            state = str(exc)
        info["servers"][name] = state
    counts = Counter()
    errors = []
    for file in (work/"runs").glob("*/*/*/tau2_*/*/*.json"):
        parts = file.relative_to(work/"runs").parts
        counts["/".join(parts[:3])] += 1
        try:
            data = json.loads(file.read_text())
        except (ValueError, FileNotFoundError):
            continue
        if any(turn.get("error") or any(p.get("probe_error") for p in turn.get("probes",[]))
               for turn in data["turns"]):
            errors.append("/".join(parts))
    info["completed"] = counts
    info["errors"] = errors
    info["windows"] = subprocess.check_output(["tmux","list-windows","-a","-F","#{session_name}:#{window_name}"], text=True).splitlines()
    return info

if __name__ == "__main__":
    previous=work/"monitor.jsonl"
    if previous.exists() and previous.stat().st_size:
        stamp=json.loads(previous.read_text().splitlines()[-1])["time"]
        elapsed=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(stamp)).total_seconds()
        start=time.monotonic()+max(0,600-elapsed)
    else:
        start=time.monotonic()
    tick = 0
    while True:
        pending = start + 600*tick - time.monotonic()
        if pending > 0 and not (work/"monitor.stop").exists():
            time.sleep(min(pending,20))
            continue
        row = snapshot()
        print(json.dumps(row, ensure_ascii=False),flush=True)
        with (work/"monitor.jsonl").open("a") as f:
            print(json.dumps(row, ensure_ascii=False),file=f)
        if (work/"monitor.stop").exists():
            break
        tick += 1
