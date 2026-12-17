"""Task-level timing, quality, workload and paired stratified uncertainty."""
import json
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
import numpy as np

work=Path(__file__).resolve().parent
ids=json.loads((work/"ids.json").read_text())
read_tools={d:set(v["eligible_read_tools"]) for d,v in json.loads((work/"verification.json").read_text()).items()
            if "eligible_read_tools" in v}
def read_records(stages):
    arms={}
    physical_by_dir={}
    for stage in stages:
        for f in (work/"runs"/stage).glob("*/*/tau2_*/*/*.json"):
            lane,arm=f.relative_to(work/"runs"/stage).parts[:2]
            task=json.loads(f.read_bytes())
            k=(f"{task['domain']}:{task['task_id']}",stage)
            assert k not in arms.setdefault(arm,{})
            directory=work/"runs"/stage/lane/arm
            if directory not in physical_by_dir:
                manifest=json.loads((directory/"manifest.json").read_text())
                physical_by_dir[directory]=manifest.get("physical_lane",manifest["lane"])
            task["lane"]=physical_by_dir[directory]
            arms[arm][k]=task
    return arms
def p95(a):
    return sorted(a)[int(.95*len(a))]
def invalid_format(r):
    for t in r["turns"]:
        text=t.get("baseline_text","")
        visible=text.rsplit("</think>",1)[-1]
        if ("<think>" in text and "</think>" not in text) or (
            not t.get("baseline_has_tool_call") and any(marker in visible for marker in ("<tool_call>","<function="))):
            return True
    return False
def tool_error(t):
    return bool(re.match(r'^\s*\{\s*["\']error["\']\s*:',t.get("tool_result_preview","")))
def good(r):
    return not any(t.get("error") for t in r["turns"])
def describe(rows):
    wall=[r["wall_s"] for r in rows if good(r)]
    turns=[(r,t) for r in rows for t in r["turns"]]
    probes=[p for r,t in turns for p in t.get("probes",[])]
    excess={}
    for d,names in read_tools.items():
        values=[((t["spec_end_ms"]-t["spec_dispatch_ms"])/1000-t["spec_wall_s"]) for r,t in turns
                if r["domain"]==d and t.get("spec_used") and t.get("baseline_tool_name") in names
                and t["spec_end_ms"]-t["main_end_ms"]>100]
        excess[d]=dict(n=len(values),median_s=median(values) if values else None)
    return dict(n=len(rows),mean=mean(wall) if wall else None,p95=p95(wall) if wall else None,
            errors=sum(not good(r) for r in rows),probe_errors=sum(bool(p.get("probe_error")) for p in probes),
            tool_errors=sum(tool_error(t) for _,t in turns),
            tasks_with_tool_errors=sum(any(tool_error(t) for t in r["turns"]) for r in rows),
            format_anomalies=sum(invalid_format(r) for r in rows),
            action=sum(r["tau2_success"]["reward"]==1 for r in rows if r.get("tau2_success")),
            action_denom=sum(r.get("tau2_success") is not None for r in rows),
            main_decoded_tokens_per_task=sum(t.get("total_decode_tokens",0) for _,t in turns)/len(rows),
            dispatched=sum(bool(t.get("spec_dispatched")) for _,t in turns),
            reused=sum(bool(t.get("spec_used")) for _,t in turns),wasted=sum(bool(t.get("spec_wasted")) for _,t in turns),
            overlap_per_task_s=sum(t.get("real_overlap_ms",0) or 0 for _,t in turns)/1000/len(rows),
            probes=len(probes),probe_s_per_task=sum(p["probe_wall_s"] for p in probes)/len(rows),
            early_stop=dict(Counter(p["early_stop"] for p in probes if p.get("early_stop"))),
            waited_read_excess=excess)
def paired(a,b,keys,bootstrap=False):
    keys=sorted(k for k in keys if good(a[k]) and good(b[k]))
    def effect_subset(keys):
        x,y=([d[k]["wall_s"] for k in keys] for d in (a,b))
        return dict(n=len(keys),ref_p95=p95(x),p95=p95(y),p95_saving_pct=100*(1-p95(y)/p95(x)),
                    mean_saving_pct=100*(1-mean(y)/mean(x)))
    data=effect_subset(keys)
    clean=[k for k in keys if not invalid_format(a[k]) and not invalid_format(b[k])]
    data["format_clean_sensitivity"]=effect_subset(clean) if clean else None
    def trace(d):
        return [(t["baseline_tool_name"],t.get("baseline_tool_args")) for t in d["turns"] if t.get("baseline_has_tool_call")]
    common=[k for k in keys if trace(a[k])==trace(b[k])]
    data["same_tool_sequence"]=effect_subset(common) if common else None
    if bootstrap:
        repeats=sorted({k[1] for k in keys})
        names=sorted({k[0] for k in keys})
        assert all((task,s) in keys for task in names for s in repeats)
        groups=[np.array([i for i,n in enumerate(names) if n.startswith(d+":")]) for d in ("airline","retail")]
        rng=np.random.default_rng(42)
        ix=np.concatenate([rng.choice(g,(5000,len(g)),replace=True) for g in groups if len(g)],axis=1)
        boot=[]
        for d in (a,b):
            lat=np.array([[d[t,s]["wall_s"] for s in repeats] for t in names])
            samples=lat[ix].reshape((len(ix),-1))
            index=int(.95*samples.shape[1])
            p=np.partition(samples,index,axis=1)[:,index]
            q=np.array([[d[t,s]["tau2_success"]["reward"] for s in repeats] for t in names])
            boot.append((p,samples.mean(axis=1),q[ix].mean(axis=(1,2))))
        for j,metric in enumerate(("p95_saving_pct","mean_saving_pct","action_delta_pp")):
            diff=100*(1-boot[1][j]/boot[0][j]) if j<2 else 100*(boot[1][j]-boot[0][j])
            data[metric+"_CI95"]=np.percentile(diff,[2.5,97.5]).tolist()
    return data

def report(stages):
    arms=read_records(stages)
    keys=set(next(iter(arms.values())))
    assert all(set(a)==keys for a in arms.values()) and keys
    expected={k for groups in ids.values() for k in groups["pilot" if stages==["pilot"] else "full"]}
    assert keys=={(k,s) for k in expected for s in stages}
    pilot={k for data in ids.values() for k in data["pilot"]}
    groups={"all":keys,"airline":[k for k in keys if k[0].startswith("airline:")],
            "retail":[k for k in keys if k[0].startswith("retail:")],
            "outside_pilot":[k for k in keys if k[0] not in pilot]}
    common_67={k for k in keys if all(r[k]["lane"]=="67" for r in arms.values())}
    if not stages==["pilot"]:
        groups["all_arms_same_67"]=common_67
        confirmed_ids={k[0] for k in common_67 if all((k[0],s) in common_67 for s in stages)}
        groups["same_67_every_round"]=[k for k in common_67 if k[0] in confirmed_ids]
    for s in stages:
        if len(stages)>1:
            groups[s]=[k for k in keys if k[1]==s]
    results={}
    for g,sub in groups.items():
        if not sub:
            continue
        results[g]={"arms":{a:describe([r[k] for k in sub]) for a,r in arms.items()},
                    "paired":{f"{ref}_to_{a}":paired(arms[ref],arms[a],sub,bootstrap=g in ("all","same_67_every_round","full2"))
                              for ref in ("serial","ref") if ref in arms for a in arms if a!=ref and a!="serial"}}
    return results

if __name__=="__main__":
    stages=sys.argv[1:]
    out=report(stages)
    path=work/("report_"+"_".join(stages)+".json")
    path.write_text(json.dumps(out,indent=2)+"\n")
    for arm,m in out["all"]["arms"].items():
        print(arm,m["n"],round(m["mean"],3),round(m["p95"],3),m["action"],m["errors"],m["early_stop"],m["waited_read_excess"])
