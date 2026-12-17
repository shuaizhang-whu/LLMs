"""Finish the registered assessments on 8067; never start a server or rescore a saved record."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

here=Path(__file__).resolve().parent
work=here.parent
sys.path.insert(0,str(work))
from describe import report

def log(message):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"),message,flush=True)

def read(path):
    return json.loads(path.read_bytes())

def validate_record(r,arm):
    assert r["config"]==("baseline" if arm=="serial" else "d1_d2") and r["wall_s"]>0
    assert len(r["turns"])==r["n_turns"] and r["turns"] and r.get("tau2_success")
    for t in r["turns"]:
        assert not t.get("error") and all(not p.get("probe_error") for p in t.get("probes",[]))
        if t.get("spec_used"):
            assert t["hit_args_exact"] and t["gate_match"]
        if arm=="cap2":
            assert len(t.get("probes",[]))<=2

def check_frozen(q):
    file=here/"checkpoint.json"
    assert hashlib.sha256(file.read_bytes()).hexdigest()==q["checkpoint_sha256"]
    cp=read(file)
    intended=read(work/"ids.json")
    all_ids=set(intended["01"]["full"]+intended["67"]["full"])
    assert len(all_ids)==155
    for arm,g in cp["groups"].items():
        assert not g["incomplete_files"],g
        for k,entry in g["completed"].items():
            raw=(work/entry["file"]).read_bytes()
            assert hashlib.sha256(raw).hexdigest()==entry["sha256"]
            r=json.loads(raw)
            assert f"{r['domain']}:{r['task_id']}"==k
            validate_record(r,arm)
        for stage in ("full1","full2"):
            prior=(list(g["completed"])+intended["67"]["full"]) if stage=="full1" else []
            todo=[k for j in q["jobs"] if (j["stage"],j["arm"])==(stage,arm) for k in j["ids"]]
            assert len(prior+todo)==155 and set(prior+todo)==all_ids,(stage,arm)
    return sum(len(g["completed"]) for g in cp["groups"].values())

def seen(stage,arm):
    store={}
    for p in (work/"runs"/stage).glob(f"*/{arm}/tau2_*/*/*.json"):
        r=read(p)
        validate_record(r,arm)
        k=f"{r['domain']}:{r['task_id']}"
        assert k not in store, (k,p,store.get(k))
        store[k]=str(p)
    return store

def run_job(job,i):
    stage,arm=job["stage"],job["arm"]
    present=seen(stage,arm)
    pending=[k for k in job["ids"] if k not in present]
    if not pending:
        log(f"Already complete {stage}/{job['logical_lane']}/{arm}")
        return
    actual=dict(job,ids=pending)
    base=job["result_lane"]
    part=1
    while (work/"runs"/stage/actual["result_lane"]/arm).exists():
        part+=1
        actual["result_lane"]=f"{base}_part{part}"
    spec=here/"jobs"/f"{i:02}_{stage}_{actual['result_lane']}_{arm}.json"
    spec.parent.mkdir(exist_ok=True)
    spec.write_text(json.dumps(actual,indent=2)+"\n")
    log(f"Starting {spec.stem}: {len(pending)} tasks on physical 6/7")
    with (here/(spec.stem+".log")).open("a",buffering=1) as output:
        subprocess.run([sys.executable,"-u",str(work/"single_arm.py"),stage,"67",arm,"8067",str(spec)],
                       stdout=output,stderr=subprocess.STDOUT,check=True)
    assert not set(job["ids"]).difference(seen(stage,arm))
    log(f"Finished {spec.stem}")

def save_report(stages):
    data=report(stages)
    file=work/("report_"+"_".join(stages)+".json")
    file.write_text(json.dumps(data,indent=2)+"\n")
    log(f"Saved {file.name}")
    for arm,row in data["all"]["arms"].items():
        log(f"{arm}: {row['n']} observations, P95 {row['p95']:.3f}, mean {row['mean']:.3f}, ACTION {row['action']}/{row['action_denom']}, errors {row['errors']}")

def main():
    queue=read(here/"queue.json")
    count=check_frozen(queue)
    (here/"checkpoint_verified.json").write_text(json.dumps(dict(verified_records=count,scheduled_from_01=714,queue_verified=True))+"\n")
    log(f"Verified {count} saved records and coverage. Waiting for the ongoing full1/67 measurements.")
    complete=work/"runs/full1/67"
    while not all((complete/arm/"verified.ok").exists() for arm in queue["arm_order"]):
        windows=subprocess.check_output(["tmux","list-windows","-t","train","-F","#{window_name}"],text=True).splitlines()
        if "opt67" not in windows:
            raise RuntimeError("Original full1/67 pane exited before its six arms were complete.")
        time.sleep(20)
    # The original shell writes its last log line after the final verified marker.
    while "opt67" in subprocess.check_output(["tmux","list-windows","-t","train","-F","#{window_name}"],text=True).splitlines():
        time.sleep(2)
    subprocess.run(["tmux","rename-window","-t",os.environ["TMUX_PANE"],"opt67"],check=True)
    for i,j in enumerate(queue["jobs"],1):
        run_job(j,i)
        if i==4:
            save_report(["full1"])
    save_report(["full2"])
    save_report(["full1","full2"])
    (here/"complete.json").write_text(json.dumps(dict(time=datetime.datetime.now().astimezone().isoformat(),
                    records_per_arm=310,physical_gpu_for_all_resumed_runs="6,7"))+"\n")
    log("All registered runs complete.")

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        (here/"failure.txt").write_text(repr(exc)+"\n")
        raise
