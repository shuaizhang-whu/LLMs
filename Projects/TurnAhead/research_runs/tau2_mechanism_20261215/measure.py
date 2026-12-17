import numpy as np,json
from pathlib import Path
from collections import defaultdict
out=Path(__file__).resolve().parent
def regression(rows,x,extra=False):
    mats=defaultdict(list)
    for r in rows:
        m=[1,r['n']/100,r['ctx']/1000]
        if extra:m += [r['ttft'],r['probes'],r['tool'],(r['n']/100)**2,r['turn']]
        mats[r['task']].append(m+[r[x],r['g']])
    gram=np.array([np.array(v).T@v for v in mats.values()])
    w=np.random.default_rng(42).multinomial(len(gram),np.ones(len(gram))/len(gram),size=3000)
    g=(w@gram.reshape(len(gram),-1)).reshape(-1,*gram.shape[1:])
    def fit(H):return np.linalg.solve(H[...,:-1,:-1],H[...,:-1,-1:])[...,-1,0]
    return np.round([fit(gram.sum(0)),*np.quantile(fit(g),[.025,.975])],4).tolist()
def summarize(label):
    data=json.loads((out/(label+'.json')).read_text())
    S=T=0
    ps=[];ss=[]
    c=defaultdict(float)
    for z in data:
        s,t=z['s'],z['t']
        S+=s['wall'];T+=t['wall']
        task=z['k'].split('#')[0]
        for p in t['pairs']:
            r=t['turns'][p['index']]
            w=max(0,r['g']-r['end']) if r['end'] else 0
            ps.append({**p,**r,'task':task,'proxy':w if p['start'] else 0,'allwin':w})
            c['start']+=p['start'];c['adopt']+=p['adopt']
            c['lead']+=p['lead'];c['obs']+=p['obs']
            if p['adopt']:
                c['adopt_lead']+=p['lead']
                c['adopt_obs']+=p['obs']
        ts=s['turns']
        score=[0.,0.]
        for i,r in enumerate(ts[:7]):
            w=max(0,r['g']-r['end']) if r['end'] else 0
            if i%2==0:ss.append({**r,'task':task,'allwin':w})
            value=min(w,ts[i+1]['duration']) if r['hit'] and i+1<len(ts) else 0
            if i%2==0:
                c['fixed']+=value
                c['uncapped']+=w if r['hit'] else 0
            c['sum_any']+=value
            score.append(max(score[-1],score[-2]+value))
        c['max_matching']+=score[-1]
    stats=dict(n=len(data),parents=len(ps),TA_seconds=round(T,2),SPORK_seconds=round(S,2),saving_pct=round(100*(1-T/S),3),launch=int(c['start']),adopt=int(c['adopt']))
    for k in ('fixed','uncapped','sum_any','max_matching'):stats[k]=round(c[k]*100/S,3)
    for k in ('lead','obs','adopt_lead','adopt_obs'):stats[k]=round(c[k],2)
    stats.update(lead_beta=regression(ps,'lead'),proxy_beta=regression(ps,'proxy'),extended_proxy=regression(ps,'proxy',True),
                 allwin=regression(ps,'allwin'),spork_placebo=regression(ss,'allwin'))
    if label=='q4_p0':
        stats.update(actual=regression(ps,'obs'),extended_actual=regression(ps,'obs',True))
    return stats
results={}
for label in ['q4_p0','q4_old','q35_ng20','q35_off','q32_det','q32_std','q4b_det']:
    results[label]=summarize(label)
    print(label,results[label],flush=True)
(out/'measures.json').write_text(json.dumps(results,indent=2))
