"""Per-attempt cap and tail audit from sealed records. No text or tool arguments exported."""
import json,csv,runpy,hashlib
from pathlib import Path
from statistics import mean, median
from collections import defaultdict
W=Path(__file__).resolve().parent
ref=W.parent/'q35_tau2_turnahead_4096_20261211'
R=runpy.run_path(str(ref/'report.py'))
rows=[]
length_events=[]
controls={}
new={}
for stage,folder in [('8k',ref/'formal'), ('8k',W.parent/'q35_tau2_serial_4096_20261214/formal'),('64k',W/'formal'),('control8k',W/'control8k')]:
    plan=json.loads((folder/'manifest.json').read_text())
    for item in plan['schedule']:
        if folder==ref/'formal' and not item['config'].endswith('_optimized'): continue
        m=item['config'].split('_')[0]
        key=item['group_id'],item['repeat'],m
        path=R['record_path'](folder,item)
        r=R['read_completed'](path,item)
        turns=r['turns']
        e=R['extract'](r)
        f=r.get('failed_generation') or {}
        limit=plan['decode']['actor_max_tokens']
        reqs=turns+([f] if f else [])
        assert all(t['generation_settings']['max_tokens']==limit for t in reqs)
        events=[]
        if f.get('finish_reason')=='length': events.append(('main',f['turn'],f['token_ids']))
        for p in r['prefetch'].get('pairs',[]):
            if p.get('child_finish_reason')=='length':
                events.append(('child',p['first_turn']+1,p['discarded_child_token_ids']))
        for kind,turn,t in events:
            # Shortest exact period up to 4096 for the last 8192 ids, comparing overlapping positions.
            s=t[-8192:]
            period=next((d for d in range(1,4097) if s[-24:]==s[-24-d:-d] and s[d:]==s[:-d]),None)
            length_events.append(dict(stage=stage,key=key,kind=kind,turn=turn,output=len(t),tail_period=period))
        lens=[len(t['main_token_ids']) for t in turns]
        row=dict(stage=stage,task=key[0],repeat=key[1],method=m,wall_s=r['wall_s'],
                 error=' | '.join(r['errors']),action_full=int(e['full']),completed_turns=len(turns),
                 generated_tokens=sum(lens),max_completed_output=max(lens,default=0),
                 failed_output=len(f.get('token_ids',[])),main_length=int(f.get('finish_reason')=='length'),
                 child_length=sum(q[0]=='child' for q in events),started=e['started'],adopted=e['adopted'],
                 discarded_child_tokens=e['wasted_child_tokens'],record=str(path.relative_to(W.parent)))
        rows.append(row)
        if stage in ('64k','control8k'):
            h=hashlib.sha256(json.dumps([t['main_token_ids'] for t in turns]+([f['token_ids']] if f else [])).encode()).hexdigest()
            (new if stage=='64k' else controls)[key]=(h,e['prompt'],row)
assert len(rows)==1878
with (W/'attempts.csv').open('w',newline='') as fp:
    w=csv.DictWriter(fp,fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
c={}
for k,(h,pr,x) in controls.items():
    q,pr2,y=new[k]
    assert pr==pr2
    c[str(k)]=dict(same_output=h==q,ok_both=not x['error'] and not y['error'],
                   cap8k=x['main_length'],cap64k=y['main_length'])
results={'length_events':length_events,'control':c,'diagnostics':{}}
for stage in ('8k','64k','control8k'):
    sel=[r for r in rows if r['stage']==stage]
    g=defaultdict(dict)
    for r in sel: g[r['task'],r['repeat']][r['method']]=r
    valid=[p for p in g.values() if not any(r['error'] for r in p.values())]
    without=[p for p in valid if not p['turnahead']['child_length']]
    ok=[r for r in sel if not r['error']]
    results['diagnostics'][stage]=dict(completed_main_turns=sum(r['completed_turns'] for r in sel),
        successful_episode_turns=sum(r['completed_turns'] for r in ok),
        longest_completed_main=max(r['max_completed_output'] for r in sel),max_successful_main=max(r['max_completed_output'] for r in ok),
        valid=len(valid),without_child_limit_n=len(without),
        without_child_limit_pct=100*(1-sum(p['turnahead']['wall_s'] for p in without)/sum(p['spork']['wall_s'] for p in without)),
        serial_turnahead_pct=100*(1-sum(p['turnahead']['wall_s'] for p in valid)/sum(p['serial']['wall_s'] for p in valid)))
R['write_json'](W/'diagnostics.json',results)
print(results['diagnostics'])
