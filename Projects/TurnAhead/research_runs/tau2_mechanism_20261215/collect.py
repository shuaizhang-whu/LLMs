import json
from pathlib import Path
from spork_core.evaluation_artifacts import read_completed,record_path
out=Path(__file__).resolve().parent
root=Path.cwd().parents[1]
configs=[
 ('q4_p0',['A40/q4_tau2_xhigh_canonical_20261215/formal'],'turnahead','spork'),
 ('q4_old',['A40/q4_tau2_xhigh_no_ngram_20261215/formal'],'turnahead','spork'),
 ('q35_ng20',['A40/q35_tau2_ngram_20261214/formal'],'turnahead','spork'),
 ('q35_off',['A40/q35_tau2_turnahead_4096_20261211/formal'],'turnahead_optimized','spork_optimized'),
 ('q32_det',['e2_ablation_qwen32_invariant_v1','e2b_train_qwen32_invariant_v1'],'raw','spork'),
 ('q32_std',['e1_main_qwen32_standard_v1'],'raw','spork'),
 ('q4b_det',['A40/e3_qwen3_4b_main_invariant_v1'],'raw','spork')]
for label,paths,ta,sp in configs:
    data={}
    for path in paths:
        folder=root/path
        for item in json.loads((folder/'manifest.json').read_text())['schedule']:
            arm=item['config']
            if arm not in (ta,sp):continue
            r=read_completed(record_path(folder,item),item)
            assert r and r['group_id']==item['group_id']
            if r['errors']:continue
            key=r['group_id']+'#'+str(r['repeat'])
            d=data.setdefault(key,{})
            assert arm not in d
            turns=r['turns']
            small=[]
            for t in turns:
                small.append(dict(turn=t['turn'],n=len(t['main_token_ids']),ctx=len(t['prompt_token_ids']),
                        ttft=t['main_first_token_ms']/1000,g=t['main_end_ms']/1000,duration=t['turn_end_ms']/1000,
                        tool=int(t['baseline_has_tool_call']),probes=len(t.get('probes',[])),
                        hit=t['spec_used'],end=(t['spec_end_ms'] or 0)/1000,dispatch=(t['spec_dispatch_ms'] or 0)/1000))
            pairs=[]
            if arm==ta:
                for p in r['prefetch']['pairs']:
                    if p.get('kind')=='single_remaining_turn':continue
                    start=bool(p.get('child_started'))
                    lead=max(0,p['parent_finished_s']-p['child_start_s']) if start else 0.
                    pairs.append(dict(index=p['first_turn']-1,start=start,adopt=bool(p['adopted']),lead=lead,
                        obs=p.get('actor_stream_overlap_s',0),rej=p.get('rejection')))
            d[arm]=dict(wall=r['wall_s'],turns=small,pairs=pairs)
    result=[dict(k=k,s=v[sp],t=v[ta]) for k,v in data.items() if sp in v and ta in v]
    print(label,len(result),flush=True)
    (out/(label+'.json')).write_text(json.dumps(result))
