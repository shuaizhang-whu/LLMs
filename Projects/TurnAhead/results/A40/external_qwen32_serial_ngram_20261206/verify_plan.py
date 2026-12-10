import json,sys
from pathlib import Path
new=Path(sys.argv[1]);bench=new.name
read=lambda p:json.loads((p/'manifest.json').read_text())
a=read(new.parent.parent/('external_qwen32_'+bench+'_v1')); b=read(new)
for k in ('tasks','task_material_sha256','input_sha256','model_config_sha256','model','seed','repetitions','tool_floor_s','max_turns','max_tokens','prefix_cache_policy','history_policy','serving_mode','batch_invariant_expected','quality_scope','measurement','temperature','presence_penalty'):
    assert a[k]==b[k],k
assert len(b['schedule'])==len(b['tasks'])==200 and b['configs']==['nospec']
assert [(r['group_id'],r['repeat']) for r in b['schedule']]==[(r['group_id'],r['repeat']) for r in a['schedule'] if r['config']=='Origin']
assert all(r['config']=='nospec' for r in b['schedule'])
old=a['serving_profile'];newp=b['serving_profile']
assert old['token_speculation']['spork']==newp['token_speculation']['nospec']
assert all(old[k]==newp[k] for k in old.keys()-{'token_speculation','visible_devices'})
print(bench,'200 exact prior IDs; same task material, scoring inputs and budgets; serial + ngram',newp['visible_devices'],flush=True)
