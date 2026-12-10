"""Direct scheduler sensitivity with GPU pair, task ID and run order matched."""
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import ARMS, HERE, PLAN, dump, read, records
from spork_unified_eval import _p95_nearest_rank, _result_has_error

design=read(PLAN)
times = {cap:{c:{} for c in ARMS} for cap in ('4096','8192')}
for lane,(lo,hi) in design['shards'].items():
    for cap,phase in [('4096','formal' if lane=='45' else 'reverse'),('8192','batch8192')]:
        for c in ARMS:
            seen=set()
            for f in records(phase,lane,c):
                r=read(f)
                key=f"{r['domain']}:{r['task_id']}"
                seen.add(key)
                if not _result_has_error(r): times[cap][c][key]=r['wall_s']
            assert seen==set(design['tasks'][lo:hi])
paired=[k for k in design['tasks'] if all(k in arm for cap in times.values() for arm in cap.values())]
def reduction(cap,keys):
    b,s=[_p95_nearest_rank([times[cap][c][k] for k in keys]) for c in ARMS]
    return 1-s/b
def metrics(cap):
    a={}
    for c in ARMS:
        v=[times[cap][c][k] for k in paired]
        a[c]={'n':len(v),'mean_s':statistics.mean(v),'p95_s':_p95_nearest_rank(v)}
    return {'arms':a,'p95_reduction':reduction(cap,paired)}
out={cap:metrics(cap) for cap in times}
rng=random.Random(42)
by_domain=[[k for k in paired if k.startswith(d+':')] for d in ('airline','retail')]
diff=[]
for _ in range(5000):
    keys=[k for part in by_domain for k in rng.choices(part,k=len(part))]
    diff.append(reduction('8192',keys)-reduction('4096',keys))
diff.sort()
out['difference_in_reduction']=dict(estimate=reduction('8192',paired)-reduction('4096',paired),
                                    paired_ci95=[diff[125],diff[4874]],n=len(paired),seed=42)
dump(HERE/'results'/'comparison_scheduler_matched.json',out)
print(json.dumps(out))
