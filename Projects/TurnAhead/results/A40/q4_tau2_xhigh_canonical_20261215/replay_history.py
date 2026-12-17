"""E1. Check old sealed prompts, then test the new global history policy with fixed outputs."""
import copy, hashlib, importlib.util, json
from collections import Counter
from pathlib import Path
from audit import adapters
from q4_adapter import NativeTokens, WEIGHTS
from run_q35_tau2_paired import ROOT, load_system_prompt, load_tau2_tasks, read_completed, record_path, write_json, digest
from spork_core.prefix_replay import same_call
from spork_core.turn_runner import _append_tool_messages

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'q4_tau2_xhigh_no_ngram_20261215'/'formal'
def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()

def render(adapter, before, text, obs):
    history=copy.deepcopy(before)
    _append_tool_messages(history,text,obs)
    return adapter.render_main_prompt(history,enable_thinking=True)

def main():
    plan=json.loads((OLD/'manifest.json').read_text())
    assert all(digest(p)==h for p,h in plan['model_config_sha256'].items())
    source=(OLD.parent/'q4_adapter.py').relative_to(ROOT)
    snap=OLD/'code'/source
    assert digest(snap)==plan['code_sha256'][str(source)]
    spec=importlib.util.spec_from_file_location('original_q4_adapter',snap)
    prior=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prior)
    tok=NativeTokens()
    current={k:adapters(tok,k)[0] for k in ('airline','retail')}
    previous={}
    for d,a in current.items():
        runtime=[dict(name=k,parameters=v) for k,v in a.schemas.items()]
        previous[d]=prior.Qwen4Adapter(tok,a.tools,runtime)
    first=json.loads((HERE/'effort_check.json').read_text())['first_prompt_sha256']
    stats=Counter()
    for task in load_tau2_tasks(42):
        d=task['domain']
        msgs=[dict(role='system',content=load_system_prompt(d)),dict(role='user',content=task['user_message'])]
        ids=current[d].render_main_prompt(msgs,enable_thinking=True)
        assert hash_ids(ids)==first[f"{d}:{task['task_id']}"]
        stats['initial_prompts_unchanged']+=1
    checks=[]
    print('Initial prompts verified:',stats,flush=True)
    for item in plan['schedule']:
        if item['method']!='turnahead':continue
        row=read_completed(record_path(OLD,item),item)
        stats['runs']+=1
        a,b=previous[row['domain']],current[row['domain']]
        for p in row['prefetch']['pairs']:
            if not p['child_started']:continue
            stats['started']+=1
            t=p['first_turn']
            par=row['turns'][t-1]
            actual=dict(name=par['baseline_tool_name'],arguments=par['baseline_tool_args'])
            guess=p['candidate_call']
            if not same_call(guess,actual):
                assert p['rejection'] in ('parent_has_no_tool','parent_call')
                stats['upstream_rejections']+=1
                continue
            before=row['messages'][:2*t]
            obs=row['messages'][2*t+1]['content']
            assert hashlib.sha256(obs.encode()).hexdigest()==p['candidate_observation_sha256']==par['tool_result_sha256']
            assert p['candidate_parent_state']==par['environment_after']
            synth=a.speculative_tool_message(guess)
            real=par['baseline_text']
            x,y=render(a,before,synth,obs),render(a,before,real,obs)
            assert hash_ids(x)==p['child_prompt_sha256'] and y==row['turns'][t]['prompt_token_ids']
            assert (x==y)==p['adopted']
            stats['old_equal']+=x==y
            u,v=render(b,before,b.speculative_tool_message(guess),obs),render(b,before,real,obs)
            stats['new_equal']+=u==v
            stats['fixed']+=x!=y and u==v
            stats['order_also_differed']+=list(guess['arguments'])!=list(actual['arguments'])
            checks.append(dict(task=item['group_id'],repeat=item['repeat'],turn=t,
                old_equal=x==y,new_candidate=hash_ids(u),new_actual=hash_ids(v)))
            assert u==v,(item,t)
    assert stats==Counter(initial_prompts_unchanged=155,runs=310,started=124,
             upstream_rejections=51,old_equal=36,new_equal=73,fixed=37,order_also_differed=1)
    write_json(HERE/'history_check.json',dict(previous_manifest=digest(OLD/'manifest.json'),
        adapter=digest(HERE/'q4_adapter.py'),stats=stats,cases=checks))
    print('E1 OK',stats,flush=True)
if __name__=='__main__':main()
