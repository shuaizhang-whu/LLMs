"""Save a ten-minute status snapshot while the paired task schedule runs."""
import datetime
import json
from pathlib import Path
import subprocess
import time

work = Path(__file__).resolve().parent
while True:
    counts = {stage:len(list((work/stage/"records").glob("*.seal"))) for stage in ("smoke","formal")}
    progress = work/"formal/progress.json"
    window = subprocess.run(["tmux","list-windows","-t","train","-F","#W"],capture_output=True,text=True)
    running = "ta35_67" in window.stdout.splitlines()
    gpu = subprocess.run(["nvidia-smi","-i","6,7","--query-gpu=index,memory.used,utilization.gpu",
                          "--format=csv,noheader,nounits"],capture_output=True,text=True)
    row = dict(time=datetime.datetime.now().astimezone().isoformat(timespec="seconds"),counts=counts,
               train_active=running,gpus=gpu.stdout.splitlines(),
               progress=json.loads(progress.read_text()) if progress.exists() else None)
    with (work/"monitor.jsonl").open("a") as log:
        print(json.dumps(row,ensure_ascii=False),file=log)
    if counts["formal"] == 1240 or not running:
        break
    time.sleep(600)
