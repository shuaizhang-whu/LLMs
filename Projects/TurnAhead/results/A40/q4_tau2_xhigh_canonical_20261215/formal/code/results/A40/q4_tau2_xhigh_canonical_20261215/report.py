"""Compare all methods on identical (task id, repeat) sets, retaining failed runs separately."""
import csv, json, runpy
from collections import Counter
from pathlib import Path
from statistics import mean,median
from itertools import combinations
W = Path(__file__).resolve().parent
ref = W.parent/"q35_tau2_turnahead_4096_20261211"
R = runpy.run_path(str(ref/"report.py"))
methods=("serial","spork","turnahead")


def collect(folders):
    groups={}
    for folder in folders:
        plan=json.loads((folder/"manifest.json").read_text())
        for item in plan["schedule"]:
            m=item["config"].split("_")[0]
            k=(item["group_id"],item["repeat"])
            r=R["read_completed"](R["record_path"](folder,item),item)
            if r is None:
                raise ValueError(f"Missing {k} {m} in {folder}")
            e=R["extract"](r)
            e["actor_overlap"] = [(("adopted" if q["adopted"] else q["rejection"] or "incomplete"),
                                   q["actor_stream_overlap_s"])
                                  for q in r["prefetch"].get("pairs",[]) if q.get("child_started")]
            e["reasoning_tools"]=[t["cot_tokens"] for t in r["turns"] if t["baseline_has_tool_call"] and t["cot_tokens"] is not None]
            e["reasoning_final"]=[t["cot_tokens"] for t in r["turns"] if not t["baseline_has_tool_call"] and t["cot_tokens"] is not None]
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
        seconds=Counter()
        for p in valid.values():
            for reason,s in p["turnahead"]["actor_overlap"]:
                seconds[reason]+=s
        wall=sum(p["turnahead"]["wall"] for p in valid.values())
        out["turnahead_actor_overlap"] = dict(by_outcome_s=seconds,paired_turnahead_wall_s=wall,
            adopted_fraction_pct=100*seconds["adopted"]/wall,
            note="Observed concurrent actor HTTP stream time only, not saved latency or GPU contention cost.")
        out["reasoning_medians"]={}
        for m in methods:
            out["reasoning_medians"][m]={}
            for key in ("reasoning_tools","reasoning_final"):
                tokens=[n for p in valid.values() for n in p[m][key]]
                out["reasoning_medians"][m][key]=median(tokens) if tokens else None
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


if __name__=="__main__":
    groups = collect([W/"formal"])
    assert len(groups)==310
    stats = summary(groups)
    stats["model"] = "Qwen4-35B-A3B"
    stats["effort"] = "xhigh"
    stats["history"] = "Qwen4 fixed-user tool calls only, schema order, P0"
    stats["service"] = json.loads((W/"formal/manifest.json").read_text())["service"]
    stats["domains"] = {d:summary({k:v for k,v in groups.items() if k[0].startswith(d+":")},ci=False)
                        for d in ("airline","retail")}
    R["write_json"](W/"metrics.json",stats)
    with (W/"attempts.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["task","repeat","method","wall_s","errors","action_full","tokens","tools","early_started","early_adopted","clipped"])
        for (task,rep),entries in groups.items():
            for method,e in entries.items():
                writer.writerow([task,rep+1,method,e["wall"],json.dumps(e["errors"]),int(e["full"] and not e["errors"]),
                                 e["tokens"],e["n_tools"],e["started"],e["early_adopted"],int(e["clipped"])])
    print("All three paired",stats["all_three_n"])
    for name, values in stats.get("all_three_contrasts",{}).items():
        print(name,values["mean_saving_pct"],values["p95_saving_pct"])
