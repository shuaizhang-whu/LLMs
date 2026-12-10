import concurrent.futures
import hashlib
import json
import subprocess
import urllib.request
from pathlib import Path

from audit import HERE, TAU, dump

# Latest official main commit at or before SPORK a027e42's 2026-07-03 release.
jul = '1901a301961cbbe3fd11f3e84a2a376530c759e3'
source = 'https://raw.githubusercontent.com/sierra-research/tau2-bench/' + jul + '/'
october = json.loads(subprocess.check_output(['git','show','origin/main:docs/validation/20261031-gpu/tau2-source-hashes.json']))
out = HERE/'tau_source_check'
out.mkdir(exist_ok=True)

def compare(item):
    rel,octsha = item
    p = out/jul/rel
    if not p.exists():
        with urllib.request.urlopen(source+rel,timeout=45) as resp:
            data = resp.read()
        p.parent.mkdir(parents=True,exist_ok=True)
        p.write_bytes(data)
    local = (TAU/rel).read_bytes()
    prior = p.read_bytes()
    sha = lambda v:hashlib.sha256(v).hexdigest()
    row = dict(local=sha(local),october=octsha,july=sha(prior))
    if rel.endswith('/tasks.json'):
        def by_id(blob):
            return {str(r.get('id',r.get('task_id'))):r for r in json.loads(blob) if (r.get('evaluation_criteria') or {}).get('actions')}
        a,b = by_id(prior),by_id(local)
        row['july_only'] = sorted(a.keys()-b.keys())
        row['local_only'] = sorted(b.keys()-a.keys())
        row['changed_task_ids'] = sorted(k for k in a.keys() & b.keys() if a[k]!=b[k])
        def message(r):
            ins=r['user_scenario']['instructions']
            return '\n\n'.join(ins[k].strip() for k in ('known_info','reason_for_call','task_instructions') if ins.get(k))
        row['changed_user_prompts'] = sorted(k for k in a.keys() & b.keys() if message(a[k])!=message(b[k]))
    return rel,row

with concurrent.futures.ThreadPoolExecutor(4) as pool:
    pairs=dict(pool.map(compare,october.items()))
dump(out/'comparison.json',pairs)
print('files',len(pairs),'local differs from October', [k for k,r in pairs.items() if r['local']!=r['october']])
print('local differs from July', [k for k,r in pairs.items() if r['local']!=r['july']])
for k,r in pairs.items():
    if k.endswith('/tasks.json'): print(k,r)
