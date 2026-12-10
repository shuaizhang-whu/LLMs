"""Report new ten-minute samples, returning immediately for operational problems."""
import json,sys,time
from pathlib import Path
start=int(sys.argv[1]); end=int(sys.argv[2])
p=Path("monitor_8h.jsonl")
def read():
    return [json.loads(s) for s in p.read_text().splitlines() if s.endswith("}")]
def counts(row):
    a=row['arms']
    return [a[k]['sealed'] for k in ('nospec/nospec','origin/Origin','methods/spork','methods/raw')]
def problems(row):
    r=[]
    for lane in ['45','67']:
        if not any('train:gaia-'+lane+'-r2 ' in s for s in row['windows']):
            total=counts(row)
            if sum(total[:2] if lane=='45' else total[2:])<330:r.append('lane '+lane+' stopped')
    if any(v!=200 for v in row['health'].values()):r.append('service health changed')
    return r
for i in range(start+1,end+1):
    while len(rows:=read())<=i:
        if time.time()-p.stat().st_mtime>660:sys.exit("Monitoring window missed its sample")
        time.sleep(8)
    row=rows[i];prev=rows[i-1];issues=problems(row)
    quota=Path('exa_quota_state.json')
    waiting=quota.exists() and json.loads(quota.read_bytes())['retry_at']>time.time()
    if i>=2 and not waiting:
        for name,indices in [('45',[0,1]),('67',[2,3])]:
            if sum(counts(row)[k] for k in indices)==sum(counts(rows[i-2])[k] for k in indices)<330:
                issues.append(name+' no new record for 20 min')
    for k in row['arms']:
        if row['arms'][k]['errors']>prev['arms'][k]['errors']:
            directory, cfg = k.rsplit('/', 1)
            for f in sorted((Path(directory)/'records').glob('*_'+cfg+'.json'), key=lambda f: f.stat().st_mtime,reverse=True):
                if f.stat().st_mtime < time.time()-700:break
                if any("finish_reason='length'" not in e for e in json.loads(f.read_bytes())['errors']):
                    issues.append(k+' new task error');break
    for k in row['tools']:
        a,b=row['tools'][k],prev['tools'].get(k,{})
        n=a['total']-b.get('total',0)
        failures=sum(v-b.get(t,0) for t,v in a.items() if t!='total')
        if failures>=2 and failures>=n/2 and any(v>b.get(t,0) for t,v in a.items() if t not in ('total','HTTPError')):issues.append(k+' frequent tool failures')
    print(i,row['time'],counts(row), issues,flush=True)
    if issues:break
