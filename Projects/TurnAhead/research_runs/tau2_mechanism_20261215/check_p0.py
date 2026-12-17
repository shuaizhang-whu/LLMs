from pathlib import Path
import numpy as np,json,csv
from spork_core.evaluation_artifacts import read_completed,record_path
out=Path(__file__).resolve().parent
exec((out/'measure.py').read_text().split('results={}')[0])
src=Path.cwd()/'formal'
mask={(i['task'],int(i['repeat'])-1) for i in csv.DictReader(open('attempts.csv')) if i['errors']!='[]'}
rows=[];sp=[]
for i in json.loads((src/'manifest.json').read_text())['schedule']:
    if i['method']=='serial':continue
    r=read_completed(record_path(src,i),i)
    key=(r['group_id'],r['repeat'])
    ts=r['turns']
    if i['method']=='spork':
        if key not in mask:sp.append(r)
        continue
    for p in r['prefetch']['pairs']:
        if p['first_turn']>len(ts):continue
        t=ts[p['first_turn']-1]
        start=p.get('child_started',False)
        lead=max(0,p['parent_finished_s']-p['child_start_s']) if start else 0.
        w=max(0,t['main_end_ms']-(t['spec_end_ms'] or t['main_end_ms']))/1000 if start else 0.
        endgen=max(0,p.get('parent_stream_end_since_launch_s',0.))
        cap=0.
        if p['adopted']:
            cap=min(lead,ts[p['first_turn']]['prefetch_compute_turn_end_ms']/1000)
        rows.append(dict(task=r['group_id'],good=not r['errors'],paired=key not in mask,ttft=t['main_first_token_ms']/1000,probes=len(t['probes']),tool=int(t['baseline_has_tool_call']),turn=t['turn'],n=len(t['main_token_ids']),ctx=len(t['prompt_token_ids']),g=t['main_end_ms']/1000,
           obs=p.get('actor_stream_overlap_s',0.),lead=lead,gen=endgen,window=w,cap=cap,adopt=p['adopted']))
results={}
for k,subset in [('all',rows),('TA_success',[r for r in rows if r['good']]),('paired',[r for r in rows if r['paired']])]:
    z={'n':len(subset),'adopted_cap':sum(x['cap'] for x in subset)}
    for x in ['lead','gen','window','obs']:
        z[x]=dict(seconds=sum(v[x] for v in subset),adopt_s=sum(v[x] for v in subset if v['adopt']),beta=regression(subset,x))
    results[k]=z
    print(k,z,flush=True)
for floor in [2.,1.]:
    res=dict(fixed=0.,oracle=0.,greedy=0.,sum_all=0.,unclipped=0.)
    for r in sp:
        ts=r['turns']
        best=[0.,0.]
        skip=False
        for j,t in enumerate(ts[:7]):
            hit=t['spec_used']
            returned=(t['spec_end_ms'] or 0)/1000-(2-floor)
            w=max(0,t['main_end_ms']/1000-returned) if hit else 0.
            value=min(w,ts[j+1]['turn_end_ms']/1000) if j+1<len(ts) else 0.
            if j%2==0:res['fixed']+=value;res['unclipped']+=w
            if not skip and w>0:res['greedy']+=value;skip=True
            else:skip=False
            best.append(max(best[-1],best[-2]+value))
            res['sum_all']+=value
        res['oracle']+=best[-1]
    results[str(floor)]={k:round(100*v/sum(r['wall_s'] for r in sp),4) for k,v in res.items()}
    print(floor,results[str(floor)])
(out/'p0.json').write_text(json.dumps(results,indent=2))
