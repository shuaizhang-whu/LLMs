"""Pool both fixed-order repetitions and keep repeat pairs together for inference."""
import random
import sys
import statistics

from audit import ARMS, HERE, PLAN, dump, read, records
from spork_unified_eval import _p95_nearest_rank, _result_has_error

stock = sys.argv[1:] == ['stock']
phases = ['stock','stock_repeat'] if stock else ['formal','reverse']
tasks = read(PLAN)['tasks']
data = {c:{} for c in ARMS}
for c in ARMS:
    for phase in phases:
        rows = {}
        for lane in ('45','67'):
            for p in records(phase,lane,c):
                r=read(p)
                k = f"{r['domain']}:{r['task_id']}"
                assert k not in rows and r['config']==c
                rows[k]=r
        assert set(rows)==set(tasks)
        data[c][phase]=rows

def group(keys):
    arms={}
    for c in ARMS:
        rows=[data[c][phase][k] for phase in phases for k in keys]
        good=[r for r in rows if not _result_has_error(r)]
        walls=[r['wall_s'] for r in good]
        arms[c]=dict(n=len(rows), errors=len(rows)-len(good), mean_s=statistics.mean(walls),
            p95_s=_p95_nearest_rank(walls), action=sum(r['tau2_success']['reward'] for r in rows),
            reused=sum(bool(t.get('spec_used')) for r in good for t in r['turns']))
    b,s=(arms[c] for c in ARMS)
    return dict(arms=arms,mean_reduction=1-s['mean_s']/b['mean_s'],p95_reduction=1-s['p95_s']/b['p95_s'],speedup=b['p95_s']/s['p95_s'])

result={d:group([k for k in tasks if d=='all' or k.startswith(d+':')]) for d in ('all','airline','retail')}
paired=[k for k in tasks if all(not _result_has_error(data[c][phase][k]) for c in ARMS for phase in phases)]
by_domain=[[k for k in paired if k.startswith(d+':')] for d in ('airline','retail')]
rng=random.Random(42)
boot=[]
for _ in range(5000):
    draw=[k for keys in by_domain for k in rng.choices(keys,k=len(keys))]
    b,s=[_p95_nearest_rank([data[c][phase][k]['wall_s'] for k in draw for phase in phases]) for c in ARMS]
    boot.append(1-s/b)
boot.sort()
result['paired_task_bootstrap']=dict(n=len(paired),ci95=[boot[125],boot[4874]],reps=5000,seed=42)
def compare_traces(left, right):
    def actions(r):
        return [(t.get('baseline_tool_name'),t.get('baseline_tool_args')) for t in r['turns'] if t.get('baseline_has_tool_call')]
    def actor(r):
        return [t.get('baseline_text','') for t in r['turns']]
    return dict(n=len(paired), same_tool_path=sum(actions(left[k])==actions(right[k]) for k in paired),
                same_actor_text=sum(actor(left[k])==actor(right[k]) for k in paired),
                same_first_actor_text=sum(actor(left[k])[0]==actor(right[k])[0] for k in paired))
result['trajectories'] = {}
for phase in phases:
    result['trajectories'][phase+'_baseline_vs_spork']=compare_traces(data['baseline'][phase],data['d1_d2'][phase])
for c in ARMS:
    result['trajectories'][c+'_across_repetitions']=compare_traces(data[c][phases[0]],data[c][phases[1]])
filename = 'comparison_stock_combined.json' if stock else 'comparison_combined.json'
dump(HERE/'results'/filename, result)
print(result)
