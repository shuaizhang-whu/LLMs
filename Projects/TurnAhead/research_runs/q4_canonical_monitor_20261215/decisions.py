"""Standalone probe diagnostic. Actual online contention is unobserved."""
from watch import *
from spork_core.evaluation_artifacts import digest
diag=work/'decisions_formal'
rows=[]
errors=[]
for i in plan['schedule']:
    file=record_path(source,i)
    r=read_completed(file,i)
    if r['errors']:errors.append([r['group_id'],r['repeat']+1,r['method'],r['errors']])
    if i['method']!='turnahead':continue
    for p in r['prefetch']['pairs']:
        t=p['first_turn']
        if not p.get('child_started') or t>len(r['turns']):continue
        e=read_completed(diag/'records'/f"{file.stem}_t{t}.json")
        assert digest(file)==e['trace_sha256']
        rows.append((p,e))
assert len(rows)==load('decisions_formal/summary.json')['counts']['started']
results={'errors':errors,'n':len(rows)}
for name,exclude in [('strict',{'reply','other_call','truncated','unparsed'}),('explicit',{'reply','other_call'}),('reply',{'reply'})]:
    for limit in (1,999):
        c=Counter()
        for p,e in rows:
            truth=e['truth']
            c[truth]+=1
            end=p['parent_stream_end_since_launch_s']
            overlap=e['overlap_s']
            last=0
            for q in e['turns'][:limit]:
                start=q['since_launch_s']
                if start<last or start>=end:continue
                c['requests']+=1
                last=start+q['duration_s']
                c['isolated_s']+=q['duration_s']
                c['output']+=q['output_tokens']
                if q['result'] not in exclude:continue
                c[truth+'_flagged']+=1
                if last>=end:c[truth+'_after_parent']+=1
                elif last<overlap:c[truth+'_within_overlap']+=1
                else:c[truth+'_uncertain']+=1
                c[truth+'_min_remaining_s']+=max(0,overlap-last)
                c[truth+'_max_remaining_s']+=max(0,min(overlap,end-last))
                break
        results[name+('_first' if limit==1 else '_recheck')]={k:round(v,3) for k,v in c.items()}
print(json.dumps(results,ensure_ascii=False))
write_json(out/'decision_timing.json',results)
