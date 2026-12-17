"""Measure historical headroom after a correct speculative tool returns on odd-numbered parent turns."""
import json
import statistics
from collections import defaultdict
from pathlib import Path

work = Path(__file__).resolve().parent
project = work.parents[2]
ref = project.parent / "spork-a027e42/local_repro/optimization_20261210/runs"
split = json.loads(next(project.glob("prefix_data/datasets/controller_stage3_*/task_split.json")).read_text())
train = {t["group_id"] for t in split["tasks"] if t["split"] == "train"}
by_key = defaultdict(list)
results = {}
for stage in ("full1","full2"):
    episodes = []
    for path in sorted((ref/stage).glob("*/ref/tau*/d1_d2/*.json")):
        row = json.loads(path.read_text())
        key = f"{row['domain']}:{row['task_id']}"
        savings = []
        for turn in row["turns"]:
            if (turn.get("turn",0) in (1,3,5,7) and turn.get("spec_used")
                    and turn.get("spec_dispatch_ms") is not None):
                lead = (turn["main_end_ms"]-turn["spec_dispatch_ms"])/1000 - turn["spec_wall_s"]
                savings.append(max(0.,lead))
        by_key[key].append(max(savings,default=0))
        episodes.append((row["wall_s"],sum(savings),sum(x>0 for x in savings)))
    results[stage] = dict(n=len(episodes),with_opportunity=sum(n>0 for _,_,n in episodes),
                          approx_headroom_mean_s=statistics.mean(s for _,s,_ in episodes),
                          baseline_mean=statistics.mean(t for t,_,_ in episodes))
candidates = sorted([(min(v),k,v) for k,v in by_key.items() if k in train and len(v)==2],reverse=True)
results["training_smoke_candidates"] = candidates[:5]
print(json.dumps(results,indent=2))
