"""Explore observable short-prefix rules on saved first-decision outputs. No generation."""
from watch import *
diag=work/'decisions_formal'
dataset=[]
types=Counter()
for i in plan['schedule']:
    if i['method']!='turnahead':continue
    f=record_path(source,i)
    row=read_completed(f,i)
    for p in row['prefetch']['pairs']:
        if not p.get('child_started') or p['first_turn']>len(row['turns']):continue
        e=read_completed(diag/'records'/f"{f.stem}_t{p['first_turn']}.json")
        c=e['turns'][0]
        ids=c['output_ids']
        first=(ids.index(248058)+1 if 248058 in ids else None)
        label=p['rejection'] or 'adopted'
        types[label+'_'+c['result']+('_has_open' if first else '_no_open')]+=1
        dataset.append((e['truth'],first,c['result'],e['overlap_s'],e['repeat'],len(ids),c['duration_s'],label,p['first_turn']))
stats=dict(first=types,policies={})
for k in (1,8,16,32,48,64):
    d=Counter()
    for y,first,status,span,r,n,dur,label,t in dataset:
        d['probe_output_tokens']+= min(k,n,first or 999)
        if first is not None and first<=k: continue
        d[y+'_rejected']+=1
        d['r'+str(r+1)+'_'+y+'_rejected']+=1
        d[label+'_rejected']+=1
        d[y+'_overlap_s']+=span
    stats['policies'][k]={l:round(x,3) for l,x in d.items()}
stats['by_repeat']=Counter('r'+str(r+1)+'_'+y for y,_,_,_,r,_,_,_,_ in dataset)
stats['per_turn']=Counter(str(t)+'_'+label for *_,label,t in dataset)
stats['initial_cost_s']=round(sum(v[6] for v in dataset),3)
print(stats)
write_json(out/'prefix_policy.json',stats)
