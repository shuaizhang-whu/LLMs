"""Match measured cases, swap independent repetition labels, and use one quantile rule."""
import csv
import json
from collections import defaultdict, Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
OLD = Path('/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_tau2_json_v2')
with (OLD/'timing_audit_930.csv').open() as handle:
    old = defaultdict(dict)
    for row in csv.DictReader(handle):
        old[(row['task'],int(row['repeat']))][row['arm']] = row
assert len(old)==310 and all(set(c)=={'Origin','spork','raw'} for c in old.values())
def load_author(phase, arm):
    records={}
    for path in (HERE.parent/'results'/phase).glob(f'*/*/{arm}/*.json'):
        r=json.loads(path.read_text())
        k=f"{r['domain']}:{r['task_id']}"
        assert k not in records and not any(t.get('error') for t in r['turns'])
        records[k]=r
    assert len(records)==155
    return records
arms=('baseline','d1_d2')
phases=('stock','stock_repeat')
author={p:{a:load_author(p,a) for a in arms} for p in phases}
def timing(rows):
    return dict(mean=mean(rows),p95=sorted(rows)[int(.95*len(rows))])
def comparison(b,s):
    b,s=timing(b),timing(s)
    return dict(baseline=b,spork=s,p95_reduction=1-s['p95']/b['p95'])
out={}
for name,cols in [('all_attempts',()),('two_valid',('Origin','spork')),('three_valid',('Origin','spork','raw'))]:
    keys=[k for k,rec in old.items() if all(not rec[c]['generation_error'] for c in cols)]
    out[name]=dict(n=len(keys),task_ids=len({k for k,i in keys}),author=[])
    if cols: out[name]['turnahead_harness']=comparison(*[[float(old[k][a]['wall_s']) for k in keys] for a in ('Origin','spork')])
    for order in (phases,phases[::-1]):
        out[name]['author'].append(dict(order=order,**comparison(*[[author[order[i]][a][k]['wall_s'] for k,i in keys] for a in arms])))
turns=[t for p in ('formal','reverse') for r in load_author(p,'d1_d2').values() for t in r['turns']]
probes={}
for tool in (True,False):
    sub=[t for t in turns if bool(t['baseline_has_tool_call'])==tool]
    probes[str(tool)]=[]
    for n in range(5):
        entries=[(p,t) for t in sub for p in t.get('probes',[]) if p['retry_idx']==n]
        probes[str(tool)].append(dict(attempt=len(entries),accepted=sum(bool(t.get('spec_used') and p['dispatched']) for p,t in entries),probe_seconds=round(sum(p['probe_wall_s'] for p,t in entries),3)))
out['prior_4096_probes']=probes
(HERE/'harness_alignment.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
