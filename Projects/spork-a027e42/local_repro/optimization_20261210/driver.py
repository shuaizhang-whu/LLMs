"""Coordinate registered rounds while each GPU pair has exactly one evaluation client."""
import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

from describe import describe, read_records, report
work=Path(__file__).resolve().parent
lanes=("01","67")
def stamp(msg):
    print(datetime.datetime.now().astimezone().isoformat(timespec="seconds"),msg,flush=True)
def verified(stage,lane,arm):
    return (work/"runs"/stage/lane/arm/"verified.ok").is_file()
def pane_alive(lane):
    cmd=["tmux","list-windows","-t","train","-F","#{window_name}"]
    return "opt"+lane in subprocess.check_output(cmd,text=True).splitlines()
def wait_stage(stage,arms):
    while True:
        missing=[lane for lane in lanes if not all(verified(stage,lane,a) for a in arms)]
        if not missing:
            return
        for lane in missing:
            if not pane_alive(lane):
                raise RuntimeError(f"{stage}/{lane} incomplete; inspect its lane log")
        time.sleep(20)
def launch(stage,first,second):
    for lane,arms in zip(lanes,(first,second)):
        while pane_alive(lane):
            time.sleep(2)
        args=["tmux","new-window","-d","-t","train","-n","opt"+lane,"-c",str(work),
              "bash","lane.sh",lane,stage,*arms]
        subprocess.run(args,check=True)
        stamp(f"Started {stage}/{lane}: {' '.join(arms)}")
def save_report(stages):
    payload=report(stages)
    name="report_"+"_".join(stages)+".json"
    (work/name).write_text(json.dumps(payload,indent=2)+"\n")
    stamp(f"Saved {name}")
    for a,v in payload["all"]["arms"].items():
        stamp(f"{a} n={v['n']} mean={v['mean']:.3f} p95={v['p95']:.3f} ACTION={v['action']}/{v['action_denom']} errors={v['errors']}")
    return payload
def main():
    wait_stage("pilot",("ref","read","stream","both"))
    result=save_report(["pilot"])["all"]["arms"]
    cpu=json.loads((work/"verification.json").read_text())
    valid_stream=bool(result["stream"]["early_stop"] and result["stream"]["reused"] and
                      cpu["gate_replay"]["early_false_reject"]==0)
    valid_read=bool(result["read"]["reused"] and any(
        cpu[d]["author_read_s"]>cpu[d]["candidate_read_s"] and result["read"]["waited_read_excess"][d]["n"]
        for d in ("airline","retail")))
    arms=["serial","ref"]
    if valid_read:
        arms.append("read")
    if valid_stream:
        arms.append("stream")
    if valid_read and valid_stream and result["both"]["early_stop"] and result["both"]["reused"]:
        arms.append("both")
    stamp(f"Qualifying mechanisms: versioned_read={valid_read}, streamed_gate={valid_stream}. Arms={arms}")
    if len(arms)==2:
        raise RuntimeError("No candidate exercised; inspect pilot before starting full rounds.")
    (work/"qualified.json").write_text(json.dumps(dict(arms=arms,valid_read=valid_read,valid_stream=valid_stream),indent=2)+"\n")
    launch("full1",arms,list(reversed(arms)))
    wait_stage("full1",arms)
    save_report(["full1"])
    launch("full2",list(reversed(arms)),arms)
    wait_stage("full2",arms)
    save_report(["full2"])
    save_report(["full1","full2"])
    stamp("All registered measurements verified.")
try:
    main()
except Exception as exc:
    (work/"controller_failure.txt").write_text(str(exc)+"\n")
    raise
