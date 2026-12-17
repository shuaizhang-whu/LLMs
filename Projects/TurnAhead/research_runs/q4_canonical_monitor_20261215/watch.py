"""Read-only monitoring of the canonical Qwen4 experiment. Chinese local time."""
from collections import Counter,defaultdict
from pathlib import Path
from datetime import datetime
import csv,json,sys,subprocess,time,statistics,runpy
from zoneinfo import ZoneInfo
import numpy as np
from spork_core.evaluation_artifacts import read_completed,record_path,write_json
work=Path.cwd()
out=Path(__file__).resolve().parent
source=work/'formal'
plan=json.loads((source/'manifest.json').read_text())
arms=['serial','spork','turnahead']
old=defaultdict(dict)
for z in csv.DictReader((work.parent/'q4_tau2_xhigh_no_ngram_20261215'/'attempts.csv').open()):
    old[(z['task'],int(z['repeat'])-1)][z['method']]=dict(err=json.loads(z['errors']),wall=float(z['wall_s']),full=int(z['action_full']),start=int(z['early_started']),use=int(z['early_adopted']))
extract=runpy.run_path(str(work.parent/'q35_tau2_turnahead_4096_20261211/report.py'))['extract']
def cmd(*a):
    return subprocess.run(a,text=True,capture_output=True,timeout=12).stdout.strip().splitlines()
def load(f):
    p=work/f
    return json.loads(p.read_text()) if p.exists() else {}
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
cache={}
def get(i):
    f=record_path(source,i)
    if f in cache:return cache[f]
    r=read_completed(f,i)
    if r is None:return None
    e=extract(r)
    pairs=[p for p in r['prefetch'].get('pairs',[]) if p.get('child_started')]
    rejects=[(p.get('rejection') or 'other') if not p['adopted'] else 'adopted' for p in pairs]
    turns=r['turns']
    windows=[t for t in turns if t['spec_used'] and t.get('spec_end_ms') is not None]
    v=dict(wall=e['wall'],err=e['errors'],full=int(e['full'] and not e['errors']),start=e['started'],use=e['adopted'],cand=e['candidates'],
           issues=e['probe_errors'],overlap=[(label,p['actor_stream_overlap_s']) for label,p in zip(rejects,pairs)],
           waste=e['wasted_child_tokens'],tokens=e['tokens'],tools=e['n_tools'],sig=e['action_signature'],exact=e['actor_signature'],
           possible=sum(t['main_end_ms']>t['spec_end_ms'] for t in windows),den=len(windows),
           odd_window=sum(max(t['main_end_ms']-t['spec_end_ms'],0)/1000 for t in windows if t['turn']%2 and t['turn']<8),
           any_window=sum(max(t['main_end_ms']-t['spec_end_ms'],0)/1000 for t in windows if t['turn']<8))
    cache[f]=v
    return v
def stats(g,keys):
    result={}
    for a in arms:
        rows=[g[k][a] for k in keys]
        xs=sorted(r['wall'] for r in rows)
        result[a]=dict(mean=round(statistics.mean(xs),3),p95=round(xs[int(.95*len(xs))],3),full=sum(r['full'] for r in rows),
            start=sum(r['start'] for r in rows),adopt=sum(r['use'] for r in rows))
    for a,b in [('serial','spork'),('serial','turnahead'),('spork','turnahead')]:
        result[b+'_vs_'+a]=[round(100*(1-result[b][m]/result[a][m]),2) for m in ['mean','p95']]
    return result
def snapshot():
    groups=defaultdict(dict)
    for i in plan['schedule']:
        r=get(i)
        if r:groups[(i['group_id'],i['repeat'])][i['method']]=r
    obj=dict(at=now(),progress=load('formal/progress.json'),gpu=cmd('nvidia-smi','-i','6,7','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader'),
        windows=cmd('tmux','list-windows','-a','-F','#S:#W'),arms={},decisions=load('decisions_formal/summary.json') or load('decisions_formal/progress.json'),
        release=load('released.json'),metrics=(work/'metrics.json').exists())
    for a in arms:
        rows=[z[a] for z in groups.values() if a in z]
        obj['arms'][a]=dict(n=len(rows),errors=sum(bool(r['err']) for r in rows),full=sum(r['full'] for r in rows),
          error_types=Counter(str(err)[:160] for r in rows for err in r['err']),probe_errors=sum(r['issues'] for r in rows))
        if a=='turnahead':
            counts=Counter()
            seconds=Counter()
            for r in rows:
                for k,s in r['overlap']:counts[k]+=1;seconds[k]+=s
            obj['funnel']=dict(candidate=sum(r['cand'] for r in rows),started=sum(counts.values()),outcomes=counts,
                overlap_s={k:round(s,3) for k,s in seconds.items()},wasted_tokens=sum(r['waste'] for r in rows))
    valid=lambda v:len(v)==3 and not any(x['err'] for x in v.values())
    keys=[k for k in groups if valid(groups[k])]
    both=[k for k in keys if valid(old[k])]
    obj.update(sealed=sum(len(v) for v in groups.values()),n=len(keys),paired=stats(groups,keys),six_n=len(both),
       same_ids_old=stats(old,both),same_ids_new=stats(groups,both))
    for rep in [0,1]:
        sub=[k for k in keys if k[1]==rep]
        if sub:obj['r'+str(rep+1)]=dict(n=len(sub),stats=stats(groups,sub))
    s=[groups[k]['spork'] for k in keys]
    t=[groups[k]['turnahead'] for k in keys]
    totals=lambda rows,m:sum(r[m] for r in rows)
    obj['mechanism']=dict(spork_tools_hit=totals(s,'den'),early=totals(s,'possible'),
        opportunity_pct={m:round(100*totals(s,m)/totals(s,'wall'),3) for m in ('odd_window','any_window')},
        same_tools=sum(a['sig']==b['sig'] for a,b in zip(s,t)),same_output=sum(a['exact']==b['exact'] for a,b in zip(s,t)),
        mean_extra_tokens=round((totals(t,'tokens')-totals(s,'tokens'))/len(keys),2),
        ta_wall_s=round(totals(t,'wall'),2),adopt_overlap_s=round(sum(v for r in t for k,v in r['overlap'] if k=='adopted'),2))
    # Resample tasks, preserving paired arms and repeats.
    bytask=defaultdict(list)
    for k in keys:bytask[k[0]].append([groups[k][a]['wall'] for a in ('spork','turnahead')])
    mat=np.array([np.sum(v,axis=0) for v in bytask.values()])
    draws=np.random.default_rng(42).integers(0,len(mat),(5000,len(mat)))
    boot=mat[draws].sum(axis=1)
    obj['paired_mean_ci_pct']=np.round(np.quantile(100*(1-boot[:,1]/boot[:,0]),[.025,.975]),2).tolist()
    obj['at']=now()
    write_json(out/'latest.json',obj)
    with (out/'checks.jsonl').open('a') as stream:print(json.dumps(obj,ensure_ascii=False),file=stream)
    print(obj['at'],obj['sealed'],'/930',obj['arms'],obj['funnel'],obj['paired']['turnahead_vs_spork'],flush=True)
    return obj
if __name__=='__main__':
    start=time.monotonic()
    while True:
        cur=snapshot()
        if cur['metrics'] or 'train:q4-canon67' not in cur['windows'] or '--once' in sys.argv:break
        start+=1800
        while time.monotonic()<start:
            time.sleep(min(30,max(0,start-time.monotonic())))
            if (work/'metrics.json').exists():break
