"""Summarize the two-order raw observations with the actual physical GPU pair on each row."""
import hashlib
import json
from pathlib import Path
from statistics import mean
import subprocess

import numpy as np
from describe import read_records, good, p95
w=Path(__file__).resolve().parent
fields=("serial","ref","cap2","read","stream","both")
stages=["full1","full2"]
arms=read_records(stages)
old=json.loads((w/"migration_to_67/checkpoint.json").read_text())
for g in old["groups"].values():
    for ref in g["completed"].values():
        assert hashlib.sha256((w/ref["file"]).read_bytes()).hexdigest()==ref["sha256"]
assert all(len(arms[m])==310 and all(good(r) for r in arms[m].values()) for m in fields)
assert not subprocess.check_output(["git","-C",str(w.parents[1]),"diff","--name-only","HEAD","--","spork_unified_eval.py","spork_core"])
for name,digest in json.loads((w/"source_hashes.json").read_text()).items():
    assert hashlib.sha256((w/"src"/name).read_bytes()).hexdigest()==digest
inputs=json.loads((w.parent/"plan.json").read_text())["inputs"]
for filename,digest in inputs.items():
    assert hashlib.sha256(Path(filename).read_bytes()).hexdigest()==digest,filename
ids=sorted(k for v in json.loads((w/"ids.json").read_text()).values() for k in v["full"])
assert len(set(ids))==155
def paired_physical(ref,method):
    a,b=arms[ref],arms[method]
    keys=sorted(k for k in a if a[k]["lane"]==b[k]["lane"])
    xs=np.array([a[k]["wall_s"] for k in keys]); ys=np.array([b[k]["wall_s"] for k in keys])
    index={t:[i for i,k in enumerate(keys) if k[0]==t] for t in ids}
    take=[[t for t in ids if t.startswith(domain+":") and index[t]] for domain in ("airline","retail")]
    rng=np.random.default_rng(42)
    intervals=[]
    mean_intervals=[]
    for _ in range(5000):
        ix=[j for group in take for t in rng.choice(group,len(group)) for j in index[t]]
        at=int(.95*len(ix))
        xp,yp=xs[ix],ys[ix]
        intervals.append(100*(1-np.partition(yp,at)[at]/np.partition(xp,at)[at]))
        mean_intervals.append(100*(1-yp.mean()/xp.mean()))
    return dict(n=len(keys),unique_tasks=len({k[0] for k in keys}),ref_mean=mean(xs),method_mean=mean(ys),
          ref_p95=p95(xs),method_p95=p95(ys),p95_saving_pct=100*(1-p95(ys)/p95(xs)),
          p95_CI95=np.percentile(intervals,[2.5,97.5]).tolist(),mean_CI95=np.percentile(mean_intervals,[2.5,97.5]).tolist(),mean_saving_pct=100*(1-mean(ys)/mean(xs)),
          ref_action=sum(a[k]["tau2_success"]["reward"] for k in keys),
          method_action=sum(b[k]["tau2_success"]["reward"] for k in keys))
paper=100*(1-49.8/59.4)
r2=json.loads((w/"report_full2.json").read_text())
first=json.loads((w/"report_full1.json").read_text())
both=json.loads((w/"report_full1_full2.json").read_text())
summary={"model":"Qwen3.5-35B-A3B","benchmark":"tau2 43 airline + 112 retail","paper_reduction_pct":paper,
    "n_total":sum(len(data) for data in arms.values()),"verified_input_files":len(inputs),"retained_01_records":222,"new_full_rounds":{},"same_physical_paired":{},"rank_tasks_full2":{}}
for name,s in (("first",first),("second",r2),("pooled",both)):
    data=s["all"]
    summary["new_full_rounds"][name]={}
    for arm in fields:
        metrics=data["arms"][arm]
        row={k:metrics[k] for k in ("n","mean","p95","action","action_denom","errors","probe_errors","tool_errors","format_anomalies","probes","reused","wasted","early_stop","main_decoded_tokens_per_task","overlap_per_task_s","probe_s_per_task","waited_read_excess")}
        if arm!="serial":
            comp=data["paired"]["serial_to_"+arm]
            row.update(vs_serial_p95_pct=comp["p95_saving_pct"],vs_serial_p95_ci=comp["p95_saving_pct_CI95"],
                       vs_serial_mean_pct=comp["mean_saving_pct"],gap_to_paper_pp=paper-comp["p95_saving_pct"])
        if arm not in ("serial","ref"):
            comp=data["paired"]["ref_to_"+arm]
            row.update(vs_ref_p95_pct=comp["p95_saving_pct"],vs_ref_p95_ci=comp["p95_saving_pct_CI95"],
                       vs_ref_mean_pct=comp["mean_saving_pct"],vs_ref_mean_ci=comp["mean_saving_pct_CI95"])
        summary["new_full_rounds"][name][arm]=row
for ref in ("serial","ref"):
    for method in (m for m in fields if m not in ("serial",ref)):
        summary["same_physical_paired"][ref+"_to_"+method]=paired_physical(ref,method)
for m in fields:
    lineup=sorted([k for k in arms[m] if k[1]=="full2"],key=lambda k: arms[m][k]["wall_s"])
    target=lineup[int(.95*len(lineup))]
    summary["rank_tasks_full2"][m]=dict(key=target,all_methods={a:dict(wall_s=arms[a][target]["wall_s"],
        turns=arms[a][target]["n_turns"],decode_tokens=sum(t.get("total_decode_tokens",0) for t in arms[a][target]["turns"]),
        calls=sum(bool(t.get("baseline_has_tool_call")) for t in arms[a][target]["turns"]),
        forced=sum(t.get("mode")=="forced_conclusion" for t in arms[a][target]["turns"])) for a in fields})
(w/"final_metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
print(summary["n_total"],"observations verified.")
