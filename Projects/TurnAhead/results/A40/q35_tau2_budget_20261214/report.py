"""Compare all methods on identical (task id, repeat) sets, retaining failed runs separately."""
import json, sys, runpy
from pathlib import Path
from statistics import mean,median
from itertools import combinations
from collections import Counter
import numpy as np
W = Path(__file__).resolve().parent
ref = W.parent/"q35_tau2_turnahead_4096_20261211"
serial = W.parent/"q35_tau2_serial_4096_20261214"
R = runpy.run_path(str(ref/"report.py"))
methods=("serial","spork","turnahead")


def collect(folders):
    groups={}
    for folder in folders:
        plan=json.loads((folder/"manifest.json").read_text())
        for item in plan["schedule"]:
            if folder==ref/"formal" and not item["config"].endswith("_optimized"):
                continue
            m=item["config"].split("_")[0]
            k=(item["group_id"],item["repeat"])
            r=R["read_completed"](R["record_path"](folder,item),item)
            if r is None:
                raise ValueError(f"Missing {k} {m} in {folder}")
            e=R["extract"](r)
            f=r.get("failed_generation") or {}
            lens=[len(t["main_token_ids"]) for t in r["turns"]]
            if f: lens.append(len(f["token_ids"]))
            child_limits=[dict(turn=q["first_turn"]+1, tokens=q.get("observed_child_tokens"),
                               recovered=q.get("recovery_succeeded"), pair_s=q.get("pair_end_s"),
                               after_parent_s=q["rejection_cleanup_finished_s"]-q["parent_finished_s"]
                                  if "rejection_cleanup_finished_s" in q and "parent_finished_s" in q else None)
                           for q in r["prefetch"].get("pairs",[]) if q.get("child_finish_reason")=="length"]
            e.update(child_limits=child_limits,lens=lens,limit=f.get("finish_reason")=="length",
                clipped=r.get("context_clipped",False),
                parent_opps=[t["main_end_ms"]>t["spec_end_ms"] for t in r["turns"][:-1:2] if t["spec_used"]])
            assert m not in groups.setdefault(k,{})
            groups[k][m]=e
    for p in groups.values():
        assert set(p)==set(methods) and len({p[m]["prompt"] for m in methods})==1
    return groups


def summary(g,ci=True):
    per={}
    for m in methods:
        a=[p[m] for p in g.values()]
        lens=[l for r in a for l in r["lens"]]
        per[m]=dict(R["aggregate"](a),generated_turns=len(lens),max_output=max(lens),
                    median_output=median(lens),mean_output=mean(lens),over_8k=sum(x>8192 for x in lens),
                    clipped_by_context=sum(x["clipped"] for x in a),
                    child_length_events=[dict(q,task=k[0],repeat=k[1],wall_s=p[m]["wall"])
                         for k,p in g.items() for q in p[m]["child_limits"]],
                    truncated=[k for k,p in g.items() if p[m]["limit"]],
                    over8k_ids=[(k,max(p[m]["lens"])) for k,p in g.items() if max(p[m]["lens"])>8192])
    valid={k:p for k,p in g.items() if all(not p[m]["errors"] for m in methods)}
    out={"per_method":per,"all_three_n":len(valid),"unique_tasks":len({k[0] for k in valid})}
    if valid:
        out["all_three"]={m:R["aggregate"]([p[m] for p in valid.values()]) for m in methods}
        out["all_three_contrasts"]={a+"_vs_"+b:R["compare"](valid,a,b,with_ci=ci) for a,b in combinations(methods,2)}
        opps=[v for p in valid.values() for v in p["spork"]["parent_opps"]]
        savings=[p["spork"]["wall"]-p["turnahead"]["wall"] for p in valid.values()]
        out["paired_median_saved_s"]=median(savings)
        out["positive_savings"]=sum(x>0 for x in savings)
        out["total_saved_s"]=sum(savings)
        out["child_limit_saved_s"]=sum(p["spork"]["wall"]-p["turnahead"]["wall"]
                for p in valid.values() if p["turnahead"]["child_limits"])
        out["spork_windows"]=[sum(opps),len(opps)]
    out["pairwise"]={a+"_vs_"+b:R["compare"](g,a,b,with_ci=ci) for a,b in combinations(methods,2)}
    return out


def cross(a,b):
    assert a.keys()==b.keys()
    for k in a:
        assert a[k]["serial"]["prompt"]==b[k]["serial"]["prompt"]
    keys=sorted(k for k in a if all(not h[k][m]["errors"] for h in (a,b) for m in methods))
    arr=np.array([[[h[k][m]["wall"] for m in methods] for h in (a,b)] for k in keys])
    means=arr.mean(axis=0)
    saving=100*(1-means[:,2]/means[:,1])
    rng=np.random.default_rng(42)
    draws=0
    for domain in ("airline","retail"):
        ids=sorted({k[0] for k in keys if k[0].startswith(domain+":")})
        by_id=np.array([arr[[i for i,k in enumerate(keys) if k[0]==t]].sum(0) for t in ids])
        draws+=rng.multinomial(len(ids),[1/len(ids)]*len(ids),size=5000)@by_id.reshape(len(ids),6)
    gain=100*(1-draws[:,[2,5]]/draws[:,[1,4]])
    return dict(n=len(keys),tasks=len({k[0] for k in keys}),methods=methods,
        rows=["8k_historical","64k"],means_s=means.tolist(),saving_pct=saving.tolist(),
        delta_pp=float(saving[1]-saving[0]),delta_ci95_pp=np.percentile(gain[:,1]-gain[:,0],[2.5,97.5]).tolist())


def main():
    a=collect([ref/"formal",serial/"formal"])
    assert len(a)==310
    old=summary(a)
    R["write_json"](W/"historical8k.json",old)
    print("Historical 8K",old["all_three_n"],old["all_three_contrasts"]["spork_vs_turnahead"])
    if "--historical" in sys.argv: return
    b=collect([W/"formal"])
    assert len(b)==310
    new=summary(b)
    results=dict(historical8k=old,formal64k=new,common=cross(a,b))
    R["write_json"](W/"main_metrics.json",results)
    print("64K",new["all_three_n"],new["all_three_contrasts"]["spork_vs_turnahead"])
    print("All six",results["common"])
    if "--main" in sys.argv: return
    c=collect([W/"control8k"])
    assert len(c)==6
    results["control8k"]=summary(c,False)
    results["control64k"]=summary({k:b[k] for k in c},False)
    results["diagnostic"]=[dict(task=k[0],repeat=k[1],method=m,
        runs=[dict(cap=cap,wall_s=p["wall"],errors=p["errors"],max_output=max(p["lens"]),turns=len(p["lens"]))
              for cap,p in [(8192,c[k][m]),(65536,b[k][m])]]) for k in sorted(c) for m in methods]
    R["write_json"](W/"metrics.json",results)
    print("Sealed-record analysis done.")


if __name__=="__main__":
    main()
