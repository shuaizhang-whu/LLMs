from watch import *
rows=[]
for i in plan['schedule']:
    if i['method']!='turnahead': continue
    f=record_path(source,i)
    r=read_completed(f,i)
    for p in r['prefetch']['pairs']:
        if not p['child_started']:continue
        t=p['first_turn']
        par=r['turns'][t-1]
        q=next(x for x in par['probes'] if x['dispatched'])
        z=read_completed(work/'decisions_formal'/'records'/f"{f.stem}_t{t}.json")
        ids=z['turns'][0]['output_ids']
        rows.append((q['confidence'],z['truth'],z['overlap_s'],z['repeat'],p['rejection'],248058 not in ids[:32]))
results={}
for cutoff in (.95,.97,.98,.99):
    for use in (False,True):
        c=Counter()
        for value,y,sec,r,why,absent in rows:
            if value>=cutoff: continue
            if use:
                c['check']+=1
                if not absent:continue
            c[y]+=1
            c['r'+str(r+1)+'_'+y]+=1
            c[y+'_overlap_s']+=sec
            c[str(why)]+=1
        results[str(cutoff)+('_then32' if use else '_only')]={k:round(x,3) for k,x in c.items()}
write_json(out/'existing_gate.json',results)
print(results)
