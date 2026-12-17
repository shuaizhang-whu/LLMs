"""Read-only replay of the archived Q4 successor gate. No GPU, new requests or tools."""
from collections import Counter
from pathlib import Path
import copy, csv, hashlib, importlib, json, os, statistics
from audit import adapters
from q4_adapter import NativeTokens, WEIGHTS
from spork_core.evaluation_artifacts import read_completed, record_path, digest
from spork_core.prefix_replay import same_call
from spork_core.turn_runner import _append_tool_messages

def checksum(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()

study=Path(os.environ['STUDY'])
formal=study/'formal'
plan=json.loads((formal/'manifest.json').read_text())
for area, root in [('code_sha256',study.parents[2]), ('model_config_sha256', WEIGHTS)]:
    changed=[path for path,h in plan[area].items() if digest(root/path)!=h]
    print(area, len(plan[area]), 'differences',changed,flush=True)
    assert not changed

tok=NativeTokens()
native=importlib.import_module(type(tok.native).__module__.rsplit('.',1)[0]+'.encoding_qwen4')
assert digest(native.__file__)==digest(WEIGHTS/'encoding_qwen4.py')
ads={d:adapters(tok,d)[0] for d in ('airline','retail')}
def getids(ad, before, text, obs, effort='xhigh'):
    h=copy.deepcopy(before)
    _append_tool_messages(h,text,obs)
    return ad.render_main_prompt(h,enable_thinking=True,effort=effort)

rows=[]
counts=Counter()
for item in plan['schedule']:
    if item['method']!='turnahead':continue
    path=record_path(formal,item)
    r=read_completed(path,item)
    ad=ads[r['domain']]
    counts['sealed_runs']+=1
    for p in r['prefetch']['pairs']:
        if not p['child_started']: continue
        turn=p['first_turn']
        par=r['turns'][turn-1]
        guess=p['candidate_call']
        actual={'name':par['baseline_tool_name'],'arguments':par['baseline_tool_args']}
        why=p['rejection'] or 'adopted'
        counts[why]+=1
        row=dict(group_id=r['group_id'],repeat_1based=r['repeat']+1,turn_1based=turn,result=why,
                 predicted=guess['name'],actual=actual['name'],wasted_tokens=p['observed_wasted_child_tokens'],
                 lead_s=round(p['parent_finished_s']-p['child_start_s'],3),sealed_file=path.name)
        rows.append(row)
        if not same_call(guess,actual):
            row['first_difference']=('no_tool' if not par['baseline_has_tool_call'] else
                                     'name' if guess['name']!=actual['name'] else 'arguments')
            assert why in ('parent_has_no_tool','parent_call')
            continue
        counts['same_call']+=1
        assert why in ('adopted','next_prompt_tokens')
        before=r['messages'][:2*turn]
        obs=r['messages'][2*turn+1]['content']
        assert hashlib.sha256(obs.encode()).hexdigest()==p['candidate_observation_sha256']==par['tool_result_sha256']
        assert p['candidate_parent_state']==par['environment_after']
        counts['identical_observation_and_state']+=1
        child=r['turns'][turn]
        predicted=ad.speculative_tool_message(guess)
        real=par['baseline_text']
        A=getids(ad,before,predicted,obs)
        B=getids(ad,before,real,obs)
        assert checksum(A)==p['child_prompt_sha256'],(path,turn,'candidate hash')
        assert B==child['prompt_token_ids'] and checksum(B)==child['prompt_sha256'],(path,turn,'committed ids')
        assert (A==B)==p['adopted']
        assert all(tok.decode(x[:30]).startswith('<|im_start|>system\nReasoning effort is set to xhigh.') for x in [A,B])
        counts['exact_archived_pairs']+=1
        txt=ad.visible_answer(real).split('<tool_call>',1)[0].strip()
        ids=[248068]+par['main_token_ids']
        if tok.encode('</tool_call>')[0] not in ids and real.endswith('</tool_call>'):
            ids+=tok.encode('</tool_call>')
            counts['appended_stop']+=1
        parsed=native.parse_assistant_response_ids(ids,tok.native)
        assert (parsed['content'] or '').strip()==txt
        assert len(parsed['tool_calls'])==1 and parsed['tool_calls'][0]['name']==actual['name']
        counts['native_parser_confirms']+=1
        different_order=list(guess['arguments'])!=list(actual['arguments'])
        row.update(first_difference='none' if A==B else 'visible_text',visible_chars=len(txt),
                   different_arg_order=int(different_order),candidate_length=len(A),committed_length=len(B))
        if A!=B:
            i=next(k for k,(x,y) in enumerate(zip(A,B)) if x!=y)
            j=B.index(248058,i)
            row.update(first_index_0based=i,last_shared_id=A[i-1],candidate_first_id=A[i],
                       actual_first_id=B[i],visible_tokens=j-i)
            assert A[i-1]==248069 and A[i]==248058 and tok.decode(B[i:j])==txt,(path,turn,i,A[i-1:i+1],j-i)
            counts['first_diff_after_think']+=1
            if different_order:
                print('different order',path.name,turn,list(guess['arguments']),list(actual['arguments']))
                counts['also_different_order']+=1
            if r['group_id']=='retail:14' and not r['repeat']:
                print('example',path.name,turn,i,tok.decode(A[i-2:i+1]),tok.decode(B[i-2:j+1]))
            assert (A==B[:i]+B[j:])== (not different_order)
            counts['strip_only_visible_tokens_resolves']+=A==B[:i]+B[j:]
        else:
            assert not txt and not different_order
        # Counterfactuals on this single step, never used to change any run.
        native_actual=ad.speculative_tool_message(actual)
        no_text=getids(ad,before,native_actual,obs)
        copy_text=getids(ad,before,'</think>'+txt+predicted,obs)
        both=getids(ad,before,'</think>'+txt+native_actual,obs)
        assert both==B and (A==no_text)==(B==copy_text)
        row.update(if_visible_removed_only=int(A==no_text),if_call_order_only=int(no_text==B),
                   if_visible_and_order_aligned=int(B==both))
        counts['same_after_removing_visible_from_history']+=A==no_text
        counts['same_after_copying_actual_visible_to_prediction']+=B==copy_text
        counts['same_after_copying_visible_and_order']+=B==both
        ah=getids(ad,before,predicted,obs,'high')
        bh=getids(ad,before,real,obs,'high')
        assert ah!=A and bh!=B and (ah==bh)==(A==B)
        counts['fixed_trace_high_same_decision']+=1
print(counts)
fields=list(dict.fromkeys(k for row in rows for k in row))
with Path('per_case.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=fields)
    wr.writeheader()
    wr.writerows(rows)
Path('replay.json').write_text(json.dumps(counts,indent=2)+'\n')
