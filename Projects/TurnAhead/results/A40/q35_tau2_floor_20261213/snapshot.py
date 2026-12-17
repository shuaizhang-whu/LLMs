"""For a progress check only. Sealed final analysis is in report.py."""
import json
from collections import Counter
from statistics import median, mean
from report import load_records, read_completed, record_path, WORK
prompt = load_records(WORK/'prompt')
keys = {k for k in prompt["original"] if all(not group[k][m]["errors"] for group in prompt.values() for m in ("spork","turnahead"))}
out=WORK/'prompt'
ep={}
for item in json.loads((out/"manifest.json").read_text())["schedule"]:
    if (item['group_id'], item["repeat"]) not in keys: continue
    row=read_completed(record_path(out,item),item)
    ids=[t['main_token_ids'] for t in row['turns'] if t['baseline_has_tool_call']]
    spans=[t.index(248069) if 248069 in t else t.index(248058) for t in ids]
    ep.setdefault(item['config'],[]).append(spans)
for method, seqs in ep.items():
    all_t=[n for s in seqs for n in s]
    print(method, 'all tool turns, explicit or implicit',len(all_t),'median',median(all_t),'mean',round(mean(all_t),2))
plan=json.loads((WORK/'formal/manifest.json').read_text())
completed=[json.loads(s) for s in (WORK/'train.log').read_text().splitlines() if s.startswith('{"done":') and '"total": 1240,' in s]
data={}
for rec in completed:
    item=plan['schedule'][rec['done']-1]
    assert (item['group_id'],item['config'])==(rec['group_id'],rec['arm'])
    data.setdefault((item['group_id'],item['repeat']),{})[rec['arm']]=rec
for arm in sorted({k for row in data.values() for k in row}):
    subset=[r[arm] for r in data.values() if arm in r]
    print(arm,len(subset),'errors',sum(bool(r['errors']) for r in subset), 'adopted',sum(r['adopted'] for r in subset))
print('error kinds',Counter(e for r in completed for e in r['errors']))
common = [g for g in data.values() if len(g)==4 and all(not r['errors'] for r in g.values())]
print('all four matched runs', len(common))
for ms in (500,1000):
    if not common: break
    a,b=([g[f'{m}_{ms}ms_optimized'] for g in common] for m in ('spork','turnahead'))
    print(ms,'sums of adopted children', sum(r['adopted'] for r in b), 'tasks with adoption',sum(bool(r['adopted']) for r in b),'matched means',round(mean(r['wall_s'] for r in a),3),round(mean(r['wall_s'] for r in b),3))
print(completed[-1])
