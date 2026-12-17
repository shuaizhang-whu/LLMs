"""Remove only the measured terminal no-tool response from each frozen author trace."""
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

work=Path(__file__).resolve().parent
root=work.parents[2]/"TurnAhead/results/A40/q35_moe_tau2_json_v2"
with (root/"timing_audit_930.csv").open() as f:
    old=defaultdict(dict)
    for row in csv.DictReader(f):
        old[row["task"],int(row["repeat"])][row["arm"]]=row
keys=sorted(k for k,arms in old.items() if not any(v["generation_error"] for v in arms.values()))
names=["old_serial","old_spork","author_serial","author_spork","before_conclusion_serial","before_conclusion_spork"]
matrix={k:[float(old[k][a]["wall_s"]) for a in ("Origin","spork")]+[None]*4 for k in keys}
for i,stage in enumerate(("stock","stock_repeat")):
    for j,arm in enumerate(("baseline","d1_d2")):
        for p in (work.parent/"results"/stage).glob(f"*/*/{arm}/*.json"):
            r=json.loads(p.read_bytes())
            k=f"{r['domain']}:{r['task_id']}",i
            if k in matrix:
                extra=sum(t["turn_end_ms"]/1000 for t in r["turns"] if t.get("mode")=="forced_conclusion")
                matrix[k][2+j]=r["wall_s"]
                matrix[k][4+j]=r["wall_s"]-extra
array=np.array(list(matrix.values()),dtype=float)
def metrics(x):
    p=np.sort(x,axis=0)[int(len(x)*.95)]
    savings=100*(1-p[1::2]/p[::2])
    return [*savings,savings[1]-savings[0],savings[1]-savings[2]]
ids=sorted({k for k,_ in keys})
by_id={k:[i for i,(task,r) in enumerate(keys) if k==task] for k in ids}
domains=[[k for k in ids if k.startswith(d+":")] for d in ("airline","retail")]
rng=np.random.default_rng(42)
draws=[]
for _ in range(5000):
    sampled=[k for group in domains for k in rng.choice(group,size=len(group),replace=True)]
    ix=[i for k in sampled for i in by_id[k]]
    draws.append(metrics(array[ix]))
out=dict(n=len(keys),ids=len(ids),P95=dict(zip(names,np.sort(array,axis=0)[int(.95*len(keys))].tolist())),
         avg=dict(zip(names,np.mean(array,axis=0).tolist())),
         measures=["old_reduction_pct","author_reduction_pct","author_no_terminal_time_pct",
                   "author_minus_old_pp","effect_of_including_terminal_time_pp"],
         estimates=metrics(array),paired_CI95=np.percentile(draws,[2.5,97.5],axis=0).T.tolist())
(work/"termination_sensitivity.json").write_text(json.dumps(out,indent=2)+"\n")
print(out)
