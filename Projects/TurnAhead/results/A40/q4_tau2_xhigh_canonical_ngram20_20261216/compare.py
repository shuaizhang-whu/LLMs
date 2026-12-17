"""Compare only common task/repeat IDs across canonical Qwen4 runs, all six arms successful."""
from pathlib import Path
import csv,json
from collections import defaultdict
import numpy as np
from spork_core.evaluation_artifacts import write_json
here=Path(__file__).resolve().parent
old=here.parent/"q4_tau2_xhigh_canonical_20261215"
arms=['serial','spork','turnahead']
def rows(folder):
    values=defaultdict(dict)
    for r in csv.DictReader((folder/'attempts.csv').open()):
        if not json.loads(r['errors']):
            values[(r['task'],int(r['repeat']))][r['method']]=r
    return {k:v for k,v in values.items() if len(v)==3}
a,b=rows(old),rows(here)
keys=sorted(a.keys() & b.keys())
out=dict(n=len(keys),unique_tasks=len({k[0] for k in keys}))
def p95(x):return float(np.sort(x)[int(.95*len(x))])
def delta(x,y):return round(100*(1-y/x),4)
for arm in arms:
    times=np.array([[float(d[k][arm]['wall_s']) for d in (a,b)] for k in keys])
    avg=times.mean(axis=0)
    tail=[p95(x) for x in times.T]
    tasks=defaultdict(lambda:np.zeros(2))
    for k,w in zip(keys,times):tasks[k[0]]+=w
    rng=np.random.default_rng(42)
    res=np.zeros((5000,2))
    for dom in ['airline','retail']:
        m=np.array([v for k,v in tasks.items() if k.startswith(dom+':')])
        res+=m[rng.integers(len(m),size=(5000,len(m)))].sum(1)
    ci=np.quantile(100*(1-res[:,1]/res[:,0]),[.025,.975])
    out[arm]=dict(mean_off_on=avg.tolist(),p95_off_on=tail,mean_save_pct=delta(*avg),p95_save_pct=delta(*tail),
       mean_save_ci95=ci.tolist(),full_off_on=[sum(int(d[k][arm]['action_full']) for k in keys) for d in (a,b)],
       avg_tokens_off_on=[sum(int(d[k][arm]['tokens']) for k in keys)/len(keys) for d in (a,b)])
out['turnahead_vs_spork_off_on']=[delta(s,t) for s,t in zip(out['spork']['mean_off_on'],out['turnahead']['mean_off_on'])]
write_json(here/'comparison.json',out)
print(json.dumps(out,indent=2))
