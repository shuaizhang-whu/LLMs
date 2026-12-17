"""Use the actor's original ID boundaries, without trusting the inherited cot_tokens field."""
from collections import Counter,defaultdict
import json, statistics, os
from pathlib import Path
from spork_core.evaluation_artifacts import read_completed, record_path
from spork_core.prefix_replay import same_call
formal=Path(os.environ['STUDY'])/'formal'
plan=json.loads((formal/'manifest.json').read_text())
groups=defaultdict(list)
details=defaultdict(Counter)
durations=defaultdict(list)
for item in plan['schedule']:
    if item['method']!='turnahead':continue
    r=read_completed(record_path(formal,item),item)
    pairs={p['first_turn']:p for p in r['prefetch']['pairs']}
    for par in r['turns']:
        ids=par['main_token_ids']
        assert ids.count(248069)==1
        n=ids.index(248069)
        istool=par['baseline_has_tool_call']
        tags=['tool' if istool else 'reply']
        if not istool:tags.append('forced' if par['mode']=='forced_conclusion' else 'unforced')
        p=pairs.get(par['turn'])
        if p and p['candidate_received']:
            right=same_call(p['candidate_call'],dict(name=par['baseline_tool_name'],arguments=par['baseline_tool_args']))
            if p['child_started']:
                key=p['rejection'] or 'adopted'
                tags.append(key)
                probe=next(z for z in par['probes'] if z['dispatched'])
                pre=probe['tokens_at_dispatch']
                details[key]['prefix_1']+=pre==1
                details[key]['prefix_before_think_end']+=pre<=n
                details[key]['first_probe']+=probe['retry_idx']==0
                details[key]['score_gte_90']+=probe['confidence']>=.9
                details[key]['score_gte_99']+=probe['confidence']>=.99
                details[key]['score_gte_95']+=probe['confidence']>=.95
                details[key]['full_threshold']+=probe['confidence']>=par['confidence_threshold']
                assert par['prompt_token_ids'][-1]==248068
            elif par['spec_end_ms']>=par['main_end_ms']:
                key='blocked_late'
            else:
                key='blocked_early'
            details[key]['correct_call']+=right
            details[key]['is_tool']+=istool
            if right: tags.append('same_call_candidate')
        for key in tags:
            groups[key].append(n)
            durations[key].append(par['main_end_ms'])
            details[key]['cot_field_differs']+=par['cot_tokens']!=n
            if n<=1:details[key]['le_1']+=1
            if n<=16:details[key]['le_16']+=1
            if par['main_end_ms']<=2000:details[key]['generation_le_2s']+=1
results={k:dict(n=len(v),median_actual_reasoning_tokens=statistics.median(v),
                median_generation_ms=round(statistics.median(durations[k]),1),**details[k]) for k,v in groups.items()}
for k in details:
    if k not in results:results[k]=details[k]
Path('boundaries.json').write_text(json.dumps(results,indent=2)+'\n')
for k,d in results.items():print(k,d)
