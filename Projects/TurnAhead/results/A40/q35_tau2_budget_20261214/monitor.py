"""Time-bounded local log collector for this queue only. It never stops a workload."""
import json,datetime,time
from pathlib import Path
now = lambda: datetime.datetime.now().astimezone().isoformat(timespec="seconds")
base = Path("../q35_tau2_serial_4096_20261214")
t0=time.time()
end=t0+36000
Path("watch_until").write_text(str(int(end)))
while True:
    rec=dict(time=now())
    for name,folder in [("serial",base/"formal"),("smoke",Path("smoke")),("formal",Path("formal")),("control8k",Path("control8k"))]:
        progress=folder/"progress.json"
        if progress.exists():
            row=json.loads(progress.read_text())
            rec[name]=row["done"]
            rec["eta"]=row["eta"]
    rec["failed"]=Path("FAILED").exists()
    rec["released"]=Path("released.json").exists()
    rec["report"]=Path("metrics.json").exists()
    if not rec["released"]:
        for key,log in [("train",Path("train.log")),("service",Path("server.log") if Path("previous_released.json").exists() else base/"server.log")]:
            if log.exists():
                rec[key+"_age_s"]=int(time.time()-log.stat().st_mtime)
    print(json.dumps(rec),flush=True)
    if time.time()>=end:
        break
    time.sleep(min(60,max(end-time.time(),0)))
