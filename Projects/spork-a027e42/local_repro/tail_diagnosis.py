"""Locate the upstream P95 observations across the two stock-launcher repetitions."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent / "results"
PHASES = ("stock", "stock_repeat")
ARMS = ("baseline", "d1_d2")
rows = {arm: {} for arm in ARMS}
for phase in PHASES:
    for arm in ARMS:
        for path in (ROOT / phase).glob(f"*/*/{arm}/*.json"):
            row = json.loads(path.read_text())
            key = (phase, row["domain"], row["task_id"])
            assert key not in rows[arm] and row["config"] == arm
            assert all("error" not in turn for turn in row["turns"])
            rows[arm][key] = row
assert set(rows[ARMS[0]]) == set(rows[ARMS[1]]) and len(rows[ARMS[0]]) == 310

def trace(row):
    return [(t["baseline_tool_name"], t["baseline_tool_args"])
            for t in row["turns"] if t.get("baseline_has_tool_call")]

def details(row):
    turns = row["turns"]
    return dict(wall_s=row["wall_s"], tool_calls=len(trace(row)),
                forced_final=turns[-1]["mode"] == "forced_conclusion",
                final_turn_s=round(turns[-1]["turn_end_ms"] / 1000, 3),
                final_has_tool=turns[-1]["baseline_has_tool_call"],
                estimated_overlap_s=round(sum(t.get("real_overlap_ms", 0) for t in turns) / 1000, 3),
                actor_tokens=sum(t["total_decode_tokens"] for t in turns))

cutoffs = {}
tails = {}
for arm, records in rows.items():
    ordered = sorted(records, key=lambda k: records[k]["wall_s"])
    index = int(0.95 * len(ordered))
    tails[arm] = set(ordered[index:])
    k = ordered[index]
    cutoffs[arm] = dict(key=k, pairs={a: details(rows[a][k]) for a in ARMS},
                        same_tool_path=trace(rows["baseline"][k]) == trace(rows["d1_d2"][k]),
                        domains=dict(Counter(t[1] for t in tails[arm])))

# Use the union of both tails to show tail membership without selecting on one arm alone.
union = sorted(set.union(*tails.values()))
table = []
for k in union:
    table.append(dict(key=k, tail_arms=[a for a in ARMS if k in tails[a]],
                      same_tool_path=trace(rows["baseline"][k]) == trace(rows["d1_d2"][k]),
                      pairs={a: details(rows[a][k]) for a in ARMS}))

# All 310 paired observations enter this descriptive decomposition. The logged
# overlap is a controller estimate. The residual combines trajectory differences,
# probe costs and scheduling, and does not isolate any one of them.
parts = {}
for domain in ("all", "airline", "retail"):
    keys = [k for k in rows["baseline"] if domain == "all" or k[1] == domain]
    arm_summary = {a: [details(rows[a][k]) for k in keys] for a in ARMS}
    saving = mean(rows["baseline"][k]["wall_s"] - rows["d1_d2"][k]["wall_s"] for k in keys)
    overlap = mean(r["estimated_overlap_s"] for r in arm_summary["d1_d2"])
    parts[domain] = dict(pairs=len(keys), measured_mean_s_saved=saving,
                         mean_estimated_overlap_s=overlap, overlap_minus_observed_s=overlap-saving,
                         same_tool_path=sum(trace(rows["baseline"][k]) == trace(rows["d1_d2"][k]) for k in keys),
                         mean_final_turn_s={a: mean(r["final_turn_s"] for r in arm_summary[a]) for a in ARMS},
                         mean_calls={a: mean(r["tool_calls"] for r in arm_summary[a]) for a in ARMS})
result = dict(phases=PHASES, p95_cutoffs=cutoffs, top16_common=len(set.intersection(*tails.values())),
              top16_union=len(union), all_pairs_decomposition=parts, tail_pairs=table)
(ROOT / "tail_diagnosis_stock.json").write_text(json.dumps(result, indent=2) + "\n")
