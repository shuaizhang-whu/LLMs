"""Attribute aggregate shifts and align the actual rank-setting episodes across harnesses."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

w=Path(__file__).resolve().parent
oldroot=w.parents[2]/"TurnAhead"/"results"/"A40"/"q35_moe_tau2_json_v2"
with (oldroot/"timing_audit_930.csv").open() as f:
    flags=defaultdict(dict)
    for row in csv.DictReader(f):
        flags[row["task"],int(row["repeat"])][row["arm"]]=row["generation_error"]
keys={k for k,arms in flags.items() if not any(arms.values())}
def compact(r):
    turns=[dict(count=t.get("total_decode_tokens",0),tool=t.get("baseline_tool_name"),
                args=t.get("baseline_tool_args"),used=bool(t.get("spec_used")),wasted=bool(t.get("spec_wasted")),
                actor=(t.get("main_end_ms") or 0)/1000,overlap=(t.get("real_overlap_ms") or 0)/1000,
                forced=t.get("mode")=="forced_conclusion") for t in r["turns"]]
    return {"s":r["wall_s"],"turns":turns}
records=defaultdict(dict)
for path,arm,pat in [("origin45","old_serial","*_Origin.json"),("spork45","old_spork","*_spork.json"),
                     ("methods67","old_spork","*_spork.json")]:
    for f in (oldroot/path/"records").glob(pat):
        r=json.loads(f.read_bytes())
        k=(r["group_id"],r["repeat"])
        if k in keys:
            assert f.with_suffix(".json.seal").is_file()
            records[arm][k]=compact(r)
for i,phase in enumerate(("stock","stock_repeat")):
    for config,arm in [("baseline","author_serial"),("d1_d2","author_spork")]:
        for f in (w.parent/"results"/phase).glob(f"*/*/{config}/*.json"):
            r=json.loads(f.read_bytes())
            k=(f"{r['domain']}:{r['task_id']}",i)
            if k in keys:
                records[arm][k]=compact(r)
assert all(set(episodes)==keys for episodes in records.values()) and len(keys)==254
def totals(episode):
    ts=episode["turns"]
    return dict(s=round(episode["s"],3),n_turns=len(ts),decode_tokens=sum(t["count"] for t in ts),
                tools=sum(bool(t["tool"]) for t in ts),actor_s=sum(t["actor"] for t in ts),
                logged_overlap_s=sum(t["overlap"] for t in ts),used=sum(t["used"] for t in ts),
                wasted=sum(t["wasted"] for t in ts),forced=sum(t["forced"] for t in ts))
table={}
for arm,episodes in records.items():
    ordered=sorted(episodes,key=lambda k: episodes[k]["s"])
    k=ordered[int(len(ordered)*.95)]
    vals=[totals(episodes[x]) for x in keys]
    table[arm]={"n":len(vals),"at_p95":list(k),"means":{s:mean(v[s] for v in vals) for s in vals[0]},
                "same_task_at_each_harness":{a:totals(recs[k]) for a,recs in records.items()},
                "rank_task_per_turn":{a:recs[k]["turns"] for a,recs in records.items()}}
(w/"tail_alignment.json").write_text(json.dumps(table,indent=2)+"\n")
print(json.dumps({a:[d["at_p95"],d["same_task_at_each_harness"][a],d["means"]] for a,d in table.items()}))
