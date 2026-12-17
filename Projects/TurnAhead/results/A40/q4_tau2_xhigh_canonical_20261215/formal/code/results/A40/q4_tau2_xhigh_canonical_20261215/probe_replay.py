"""E2. Replay exact launch prefixes separately, never inside an actor's timed trajectory."""
import hashlib, json
from collections import Counter
from pathlib import Path
import aiohttp
from spork_core.prefix_replay import PrefixHttpClient, same_call
from spork_core.evaluation_artifacts import (archive_unfinished, complete_record,
    read_completed, record_path, digest, write_json)

def sha(ids):
    return hashlib.sha256(json.dumps(ids).encode()).hexdigest()

async def free_decision(http, session, ad, prompt, visible, candidate):
    # Only close the reasoning channel. Do not supply the tool tag, function name, or arguments.
    assert prompt[-1]==248068 and 248069 not in visible and 248058 not in visible
    prefix=prompt+visible+[248069]
    choice=await http.complete(session,prefix,max_tokens=64,seed=42,stop=ad.main_stop)
    ids=choice["token_ids"]
    text=choice["text"]
    call=ad.parse_main_tool_call("</think>"+text)
    if choice['finish_reason']=='length':
        status='truncated'
    elif choice['finish_reason']!='stop':
        raise ValueError("Unexpected probe finish "+str(choice['finish_reason']))
    elif call:
        status='match' if same_call(call,candidate) else 'other_call'
    elif '<tool_call>' in text or '<function=' in text or not ad.visible_answer(text):
        status='unparsed'
    else:
        status='reply'
    return dict(result=status,request_sha256=sha(prefix),output_ids=ids,finish=choice['finish_reason'],
                output_tokens=len(ids),duration_s=choice['wall_s'])

async def replay_stage(folder, plan, client, adapters):
    folder=Path(folder)
    assert (folder/'complete.json').exists()
    diag=folder.parent/('decisions_'+folder.name)
    http=PrefixHttpClient(client.base_url,client.model,client.timeout_s,extra_body=client.extra_body)
    counts=Counter()
    verdicts=Counter()
    times=Counter()
    async with aiohttp.ClientSession(trust_env=False,connector=aiohttp.TCPConnector(force_close=True)) as session:
        for item in plan['schedule']:
            if item['method']!='turnahead':continue
            path=record_path(folder,item)
            row=read_completed(path,item)
            ad=adapters[row['domain']][0]
            for p in row['prefetch']['pairs']:
                if not p.get('child_started'): continue
                t=p['first_turn']
                counts['started']+=1
                if t>len(row['turns']):
                    counts['incomplete_parent']+=1
                    continue
                par=row['turns'][t-1]
                candidate=p['candidate_call']
                actual=dict(name=par['baseline_tool_name'],arguments=par['baseline_tool_args'])
                truth='correct' if same_call(candidate,actual) else 'wrong'
                prompt,ids=par['prompt_token_ids'],par['main_token_ids']
                assert sha(prompt)==par['prompt_sha256']==p['parent_prompt_at_launch_sha256']
                assert sha(ids[:p['parent_tokens_at_launch']])==p['launch_prefix_sha256']
                assert p['decision_marks'][0]['tokens']==p['parent_tokens_at_launch']
                dest=diag/'records'/f"{path.stem}_t{t}.json"
                record=read_completed(dest)
                if record is None:
                    archive_unfinished(dest)
                    checks=[]
                    # Score all observed marks offline, so alternative stopping rules can be audited.
                    for mark in p['decision_marks']:
                        decision=await free_decision(http,session,ad,prompt,ids[:mark['tokens']],candidate)
                        decision.update(mark)
                        checks.append(decision)
                    record=dict(group_id=item['group_id'],repeat=item['repeat'],parent_turn=t,
                                trace_sha256=digest(path),truth=truth,turns=checks,errors=[],
                                overlap_s=p['actor_stream_overlap_s'],adopted=p['adopted'])
                    complete_record(dest,record)
                assert record['trace_sha256']==digest(path) and truth==record['truth']
                checks=record['turns']
                counts[truth]+=1
                counts['probe_requests']+=len(checks)
                counts['output_tokens']+=sum(d['output_tokens'] for d in checks)
                times['isolated_probe_s']+=sum(d['duration_s'] for d in checks)
                verdicts[truth+'_'+checks[0]['result']]+=1
                for mode,seq in [('initial',checks[:1]),('repeated',checks)]:
                    # Truncation is inconclusive. Separately score strict accept-only-on-match.
                    for rule,denied in [('strict',any(q['result']!='match' for q in seq)),
                                        ('explicit',any(q['result'] in ('reply','other_call') for q in seq))]:
                        label=f"{mode}_{rule}_{truth}_"+('rejected' if denied else 'kept')
                        counts[label]+=1
                        times[label+'_stream_overlap_s']+=record['overlap_s']
                print('E2',folder.name,counts['started'],row['group_id'],t,truth,
                      [d['result'] for d in checks],flush=True)
                write_json(diag/'progress.json',dict(counts=counts,first=verdicts))
    write_json(diag/'summary.json',dict(source_manifest=digest(folder/'manifest.json'),
        protocol='Forced reasoning end only, 64 new tokens, initial and subsequent recorded 256-token marks. No live cancellation. Standalone costs and overlaps are not latency savings.',
        counts=counts,first=verdicts,seconds=times))
    print('E2 done',folder.name,counts,verdicts,flush=True)
