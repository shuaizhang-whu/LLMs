"""Separate short parent generations from probe costs and final replies."""
import json, os, statistics, collections
from pathlib import Path
from spork_core.evaluation_artifacts import read_completed,record_path

base=Path(os.environ["STUDY"])
def med(lst):return round(statistics.median(lst),2)
out={}
for tag,study in [('Q4',base),('Q35',base.parent/'q35_tau2_ngram_20261214')]:
    formal=study/'formal'
    plan=json.loads((formal/'manifest.json').read_text())
    data=collections.defaultdict(lambda:collections.defaultdict(list))
    totals=collections.Counter()
    for item in plan['schedule']:
        if item['method']!='turnahead':continue
        r=read_completed(record_path(formal,item),item)
        for turn in r['turns']:
            tool=turn["baseline_has_tool_call"]
            typ='all_tool' if tool else 'all_reply'
            data[typ]['output_tokens'].append(len(turn['main_token_ids']))
            data[typ]['think_tokens'].append(turn['cot_tokens'])
            data[typ]['generation_ms'].append(turn['main_end_ms'])
            if tool and tag=='Q4':
                ids=turn['main_token_ids']
                if 248069 in ids:
                    data[typ]['before_think_end_ids'].append(ids.index(248069))
                    totals['tool_think_le_16']+=ids.index(248069)<=16
                    totals['tool_think_le_1']+=ids.index(248069)<=1
                else:totals['tool_missing_think_end']+=1
        for p in r['prefetch']['pairs']:
            t=p['first_turn']
            if not p['candidate_received'] or t>len(r['turns']): continue
            par=r['turns'][t-1]
            launched=p['child_started']
            tool=par['baseline_has_tool_call']
            elapsed=par['main_end_ms']
            lead=elapsed-par['spec_end_ms']
            if not launched and lead>0:
                totals['not_launched_tool_early']+=1
                totals['not_launched_tool_early_call']+=tool
            probe=next(q for q in par['probes'] if q['dispatched'])
            groups=['candidate','candidate_tool' if tool else 'candidate_reply',
                    'launched' if launched else 'blocked']
            if launched:groups.append(p['rejection'] or 'adopted')
            if not launched and lead>0:groups.append('blocked_tool_early')
            for stage in groups:
                d=data[stage]
                d['think_tokens'].append(par['cot_tokens'])
                d['generation_ms'].append(elapsed)
                d['spec_dispatch_ms'].append(par['spec_dispatch_ms'])
                d['dispatch_to_end_ms'].append(elapsed-par['spec_dispatch_ms'])
                d['tool_end_to_generation_end_ms'].append(lead)
                d['predicted_after_tokens'].append(probe['tokens_at_dispatch'])
                if probe['confidence'] is not None:
                    d['confidence_pct'].append(probe['confidence']*100)
                if launched:
                    d['lead_s'].append(p['parent_finished_s']-p['child_start_s'])
                    d['waste'].append(p.get('observed_wasted_child_tokens') or 0)
                if tag=='Q4' and 248069 in par['main_token_ids']:
                    d['before_think_end_ids'].append(par['main_token_ids'].index(248069))
    results={k:{'n':len(v['think_tokens']), **{fn:med(l) for fn,l in v.items() if l}} for k,v in data.items()}
    out[tag]=dict(medians=results,totals=totals)
    for k,d in results.items():
        print(tag,k,'n',d['n'],'think',d['think_tokens'],'duration',d['generation_ms'],'dispatch',d.get('spec_dispatch_ms'),'residual',d.get('dispatch_to_end_ms'),'conf',d.get('confidence_pct'),'prefix',d.get('predicted_after_tokens'),'actual_think',d.get('before_think_end_ids'))
    print(tag,totals,flush=True)
Path('timing.json').write_text(json.dumps(out,indent=2)+'\n')
