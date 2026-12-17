"""Sample at start, then every 30 minutes for ten hours. Never start or stop a GPU job."""
from collections import Counter
from datetime import datetime, timedelta
import json, os, re, subprocess, time, urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

W = Path(__file__).resolve().parent
zone = ZoneInfo("Asia/Shanghai")
now = lambda: datetime.now(zone)
path = W / "monitor_10h.jsonl"
def load(p):
    return json.loads(p.read_text()) if p.is_file() else {}
def run(*cmd):
    return subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=15).stdout.strip()
def tail(p):
    if not p.exists():
        return ""
    with p.open("rb") as stream:
        stream.seek(max(0,p.stat().st_size-12000))
        return stream.read().decode(errors='replace').strip()
def sample():
    panes=run("tmux","list-panes","-a","-F","#S:#W #{pane_pid} #{pane_current_command}").splitlines()
    sv=tail(W/"server.log")
    tr=tail(W/"train.log")
    formal=load(W/"formal/progress.json")
    seals=list((W/"formal/records").glob("*.json.seal"))
    by_method=Counter(p.name.split('_')[-1].split('.')[0] for p in seals)
    rows={}
    if (W/"train.log").exists():
        for line in (W/"train.log").read_text(errors="replace").splitlines():
            if line.startswith('{"done":') and '"total": 930,' in line and line.endswith('}'):
                item=json.loads(line)
                rows[item['done']]=item
    err=Counter(r['arm'] for r in rows.values() if r['errors'])
    stage=("complete" if (W/"formal/complete.json").is_file() else
           "formal" if formal or (W/"smoke/complete.json").exists() else
           "preflight" if "Preflight" in tr or "Starting smoke" in tr else "initializing")
    if stage!="complete" and not any(s.startswith("vllm:q4-xhigh67 ") for s in panes):
        stage="service_stopped"
    elif stage!="complete" and not any(s.startswith("train:q4-xhigh67 ") for s in panes):
        stage="evaluator_missing"
    state=dict(stage=stage,effort="xhigh",run=W.name,tmux=[p for p in panes if "q4-" in p],
        gpu=run("nvidia-smi","-i","6,7","--query-gpu=index,memory.used,utilization.gpu,power.draw","--format=csv,noheader,nounits").splitlines(),
        preflight=load(W/"smoke/progress.json"),progress=formal,formal_sealed=len(seals),
        by_method={m:by_method[m] for m in ("serial","spork","turnahead")},
        errors_by_method=dict(err),train_tail=tr.splitlines()[-1:][0][:480] if tr else "",
        server_tail=sv.splitlines()[-1][:420] if sv else "",
        released=(W/"released.json").exists())
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open("http://127.0.0.1:8067/metrics",timeout=4) as r:
            metrics=r.read().decode().splitlines()
        state["metrics"]={key:int(sum(float(l.split()[1]) for l in metrics if l.startswith("vllm:"+key+"{")))
            for key in ("num_requests_running","num_requests_waiting","spec_decode_num_draft_tokens_total","spec_decode_num_accepted_tokens_total")}
    except OSError as exc:
        state["endpoint"]=str(exc)
    return state

if __name__ == "__main__":
    plan_path=W/"monitor_plan.json"
    if not plan_path.exists():
        start=now().replace(microsecond=0)
        plan_path.write_text(json.dumps({"start":start.isoformat(),"end":(start+timedelta(hours=10)).isoformat(),"interval_s":1800,"checks_after_start":20},indent=2)+"\n")
    start=datetime.fromisoformat(load(plan_path)["start"])
    recorded={json.loads(l)["index"] for l in path.read_text().splitlines()} if path.exists() else set()
    for k in range(21):
        if k in recorded:
            continue
        due=start+timedelta(minutes=30*k)
        if (now()-due).total_seconds()>1800:
            continue
        time.sleep(max(0,(due-now()).total_seconds()))
        snapshot={"index":k,"scheduled":due.isoformat(),"time":now().isoformat(timespec="seconds")}
        try:
            snapshot.update(sample())
        except Exception as exc:
            snapshot["monitor_error"]=repr(exc)
        with path.open("a") as f:
            f.write(json.dumps(snapshot,ensure_ascii=False)+"\n")
        print(snapshot["time"],k,snapshot.get("stage"),snapshot.get("by_method"),"errors",snapshot.get("errors_by_method"),"eta",snapshot.get("progress",{}).get("eta"),snapshot.get("monitor_error",""),flush=True)
