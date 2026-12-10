"""Paired domain analysis of the fixed SPORK reproduction trials."""
from collections import Counter, defaultdict
from pathlib import Path
import json
import random
from statistics import mean, median

ROOT = Path(__file__).resolve().parent / "results"
PHASES = ["formal", "reverse", "batch8192", "stock", "stock_repeat"]
ARMS = ("baseline", "d1_d2")


def measures(record):
    turns = record["turns"]
    calls = [t for t in turns if t["baseline_has_tool_call"]]
    answers = [t for t in turns if not t["baseline_has_tool_call"]]
    measures = dict(wall=record["wall_s"], calls=len(calls),
                    call_tokens=sum(t["total_decode_tokens"] for t in calls),
                    answer_tokens=sum(t["total_decode_tokens"] for t in answers),
                    forced=int(turns[-1]["mode"] == "forced_conclusion"),
                    reused=sum(bool(t.get("spec_used")) for t in calls),
                    overlap=sum(t.get("real_overlap_ms", 0) for t in calls) / 1000,
                    probes=sum(t.get("num_probes", 0) for t in turns),
                    call_main=sum(t["main_end_ms"] for t in calls) / 1000,
                    answer_main=sum(t["main_end_ms"] for t in answers) / 1000,
                    after_main=sum(t["turn_end_ms"] - t["main_end_ms"] for t in turns)/1000)
    measures["other"] = measures["wall"] - sum(measures[k] for k in ("call_main", "answer_main", "after_main"))
    return measures


def action(t):
    return t["baseline_tool_name"], t["baseline_tool_args"]


def quant95(values):
    return sorted(values)[int(.95 * len(values))]


data = {}
tools_by_domain = defaultdict(lambda: defaultdict(list))
airline21 = {}
for phase in PHASES:
    for arm in ARMS:
        for p in (ROOT / phase).glob(f"*/*/{arm}/*.json"):
            r = json.loads(p.read_text())
            assert r['config'] == arm and all('error' not in t for t in r['turns'])
            key = phase, r['domain'], str(r['task_id'])
            pair = data.setdefault(key, {})
            assert arm not in pair
            pair[arm] = dict(m=measures(r), path=[action(t) for t in r['turns'] if t['baseline_has_tool_call']])
            if key == ('stock_repeat','airline','21'):
                airline21[arm] = [
                    dict(turn=t['turn'], tool=t.get('baseline_tool_name'), tokens=t['total_decode_tokens'],
                         main_s=t['main_end_ms']/1000, committed=t.get('committed_probe_name'),
                         used=t.get('spec_used')) for t in r['turns']]
            if arm == "d1_d2" and phase in PHASES[-2:]:
                for t in r["turns"]:
                    if t["baseline_has_tool_call"]:
                        tools_by_domain[r["domain"]][t["baseline_tool_name"]].append(t)
assert len(data) == 775 and all(set(pair) == set(ARMS) for pair in data.values())


def aggregate(keys):
    by_arm = {}
    boundary = {}
    for arm in ARMS:
        rows = [data[k][arm]["m"] for k in keys]
        by_arm[arm] = {col:mean(r[col] for r in rows) for col in rows[0]}
        ordered = sorted(keys, key=lambda k:data[k][arm]["m"]["wall"])
        k = ordered[int(.95 * len(keys))]
        boundary[arm] = dict(key=k, same_path=data[k][ARMS[0]]['path']==data[k][ARMS[1]]['path'],
                             pairs={a:data[k][a]['m'] for a in ARMS})
        by_arm[arm]["p95"] = data[k][arm]["m"]["wall"]
    b, s = (by_arm[a] for a in ARMS)
    return dict(n=len(keys), arms=by_arm, spork_minus_serial={k:s[k]-b[k] for k in b},
                p95_reduction=1-s["p95"]/b["p95"], boundary=boundary)


diagnosis = {}
for domain in ("airline","retail"):
    keys = [k for k in data if k[1]==domain]
    primary = [k for k in keys if k[0] in PHASES[-2:]]
    matched = [k for k in primary if data[k]["baseline"]["path"]==data[k]["d1_d2"]["path"]]
    tools = {}
    for name, turns in tools_by_domain[domain].items():
        rejected_names = Counter(t["committed_probe_name"] for t in turns if t.get("spec_dispatched")
                                 and t.get("committed_probe_name") != name)
        tools[name] = dict(calls=len(turns), reused=sum(bool(t["spec_used"]) for t in turns),
                           no_dispatch=sum(not t.get("spec_dispatched") for t in turns),
                           wrong_tool=dict(rejected_names),
                           wrong_arguments=sum(t.get("committed_probe_name")==name and not t["spec_used"] for t in turns),
                           overlap_s=sum(t["real_overlap_ms"] for t in turns)/1000,
                           mean_dispatch_s=mean([t["spec_dispatch_ms"]/1000 for t in turns if t.get("spec_dispatched")] or [0]),
                           mean_result_chars=mean(t["tool_result_len"] for t in turns))
    diagnosis[domain] = dict(primary=aggregate(primary), same_path=aggregate(matched),
                             different_path=aggregate([k for k in primary if k not in matched]),
                             rounds={p:aggregate([k for k in keys if k[0]==p]) for p in PHASES},
                             tools=tools)

# Pair the arms and keep the two repetitions of each task together. Resample
# separately within each domain to quantify uncertainty of their difference.
rng = random.Random(42)
inputs = {}
for domain in diagnosis:
    ids = sorted({k[2] for k in data if k[1]==domain})
    inputs[domain] = [[tuple(data[(p,domain,i)][arm]["m"]["wall"] for p in PHASES[-2:])
                       for arm in ARMS] for i in ids]
ci = defaultdict(list)
for _ in range(5000):
    saves = {}
    for domain, trials in inputs.items():
        draw = rng.choices(trials, k=len(trials))
        b,s = [quant95([w for task in draw for w in task[a]]) for a in range(2)]
        saves[domain]=1-s/b
        ci[domain].append(saves[domain])
    ci["retail_minus_airline"].append(saves["retail"]-saves["airline"])
intervals = {k:[sorted(v)[125],sorted(v)[4874]] for k,v in ci.items()}
(ROOT/"domain_diagnosis.json").write_text(json.dumps(dict(domains=diagnosis, p95_bootstrap=intervals,
                                                        airline21_stock_repeat=airline21), indent=2)+"\n")
