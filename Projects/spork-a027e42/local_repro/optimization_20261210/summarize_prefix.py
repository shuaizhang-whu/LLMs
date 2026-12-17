import json
from statistics import mean, median
from pathlib import Path
work=Path(__file__).resolve().parent
rows=[r for lane in ("01","67") for r in json.loads((work/f"prefix_replay_{lane}.json").read_text())]
out={"arms":{},"per_task":{}}
for kind in ("original","corrected"):
    selected=[r for r in rows if r["kind"]==kind]
    out["arms"][kind]=dict(n=len(selected),unique_tasks=len({r["task"] for r in selected}),
        exact_and_gated=sum(r["used"] for r in selected),wrong_and_gated=sum(r["wasted"] for r in selected),
        p50_s=median(r["wall_s"] for r in selected),mean_s=mean(r["wall_s"] for r in selected),
        prefix_hits_mean=mean(r["prefix_hits"] for r in selected),
        new_tokens=mean(r["usage"]["completion_tokens"] for r in selected))
for task in sorted({r["task"] for r in rows}):
    out["per_task"][task]={
        k:dict(exact_and_gated=sum(r["used"] for r in rows if r["task"]==task and r["kind"]==k),
               wrong_and_gated=sum(r["wasted"] for r in rows if r["task"]==task and r["kind"]==k),
               mean_s=mean(r["wall_s"] for r in rows if r["task"]==task and r["kind"]==k),
               mean_hits=mean(r["prefix_hits"] for r in rows if r["task"]==task and r["kind"]==k))
        for k in ("original","corrected")}
(work/"prefix_replay_comparison.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps(out["arms"]))
