"""Measure the default third-through-fifth probe budget against actual verified overlap."""
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
work=Path(__file__).resolve().parent
groups={"historical4096":[p for s in ("formal","reverse") for p in (work.parent/"results"/s).glob("*/*/d1_d2/*.json")],
        "pilot_ref":list((work/"runs/pilot").glob("*/ref/tau2_*/d1_d2/*.json")),
        "pilot_best_read_mechanism":list((work/"runs/pilot").glob("*/read/tau2_*/d1_d2/*.json"))}
out={}
for name,paths in groups.items():
    result={}
    for cap in (1,2,3,4):
        total=used=wasted_calls=turns=0
        clock_wall=overlap=0.0
        rank=[]
        for f in paths:
            r=json.loads(f.read_bytes())
            eligible=[(t,p) for t in r["turns"] for p in t.get("probes",[]) if p["retry_idx"]>=cap]
            used_here=sum(bool(t.get("spec_used") and p["dispatched"]) for t,p in eligible)
            saved_here=sum((t.get("real_overlap_ms") or 0)/1000 for t,p in eligible if t.get("spec_used") and p["dispatched"])
            used+=used_here
            total+=len(eligible)
            turns+=len({t["turn"] for t,p in eligible})
            wasted_calls+=sum(bool(t.get("spec_wasted") and p["dispatched"]) for t,p in eligible)
            clock_wall+=sum(p["probe_wall_s"] for t,p in eligible)
            overlap+=saved_here
            rank.append((r["wall_s"],len(eligible),used_here,saved_here))
        tail=sorted(rank)[int(.95*len(rank)):]
        result[cap]=dict(n_tasks=len(rank),affected_turns=turns,probes_removed=total,previously_used=used,
            previously_wasted_dispatches=wasted_calls,logged_overlap_at_risk_s=overlap,probe_wall_s=clock_wall,
            overlap_at_risk_per_probe_s=overlap/total if total else None,tail_n=len(tail),
            tail_probe_count=sum(t[1] for t in tail),tail_used=sum(t[2] for t in tail),tail_overlap_s=sum(t[3] for t in tail))
    out[name]=result
(work/"retry_cost.json").write_text(json.dumps(out,indent=2)+"\n")
print(json.dumps({name:rows[2] for name,rows in out.items()}))
