"""Offline counts on all sealed records, including completed pairs in partial runs."""
from collections import Counter, defaultdict
import json, os, statistics
from pathlib import Path
from spork_core.evaluation_artifacts import read_completed, record_path

base=Path(os.environ["STUDY"])
out={}
for tag,study in [('Q4',base),('Q35',base.parent/'q35_tau2_ngram_20261214')]:
    formal=study/'formal'
    plan=json.loads((formal/'manifest.json').read_text())
    stats=defaultdict(Counter)
    gaps=defaultdict(list)
    for item in plan['schedule']:
        arm=item['method']
        r=read_completed(record_path(formal,item),item)
        x=stats[arm]
        x['runs']+=1
        x['run_errors']+=bool(r['errors'])
        pol=r['messages'][0]['content']
        x['policy_present']+=("should not respond to the user" in pol)
        for tr in r['turns']:
            txt=tr['baseline_text']
            x['turns']+=1
            if tr['baseline_has_tool_call']:
                x['calls']+=1
                if '</think>' in txt and '<tool_call>' in txt.rsplit('</think>',1)[1]:
                    v=txt.rsplit('</think>',1)[1].split('<tool_call>',1)[0].strip()
                    x['explicit_call_boundary']+=1
                    x['visible_before_call']+=bool(v)
                else:
                    x['other_boundary']+=1
        if arm!='turnahead':continue
        x['runs_with_adoption']+=any(p['adopted'] for p in r['prefetch']['pairs'])
        for p in r['prefetch']['pairs']:
            x['pairs']+=1
            if not p['candidate_received']:
                x['no_candidate']+=1
                continue
            t=p['first_turn']
            x['candidate']+=1
            islaunch=p['child_started']
            stage='launched' if islaunch else 'blocked'
            x[stage]+=1
            if t>len(r['turns']):
                x[stage+'_parent_not_logged']+=1
                continue
            par=r['turns'][t-1]
            if par['spec_end_ms'] is not None:
                g=par['main_end_ms']-par['spec_end_ms']
                x[stage+'_tool_finishes_after_or_at_generation_end']+=g<=0
                gaps[stage+'_generation_end_minus_tool_end_ms'].append(g)
                gaps[stage+'_generation_end_minus_tool_dispatch_ms'].append(par['main_end_ms']-par['spec_dispatch_ms'])
            else:
                x[stage+'_missing_time']+=1
            if not islaunch:continue
            why=p['rejection'] or 'adopted'
            s=stats['case_'+why]
            s['n']+=1
            s['wasted']+=p.get('observed_wasted_child_tokens',0) or 0
            s[r['domain']]+=1
            s['normal_stop']+=par["main_finish_reason"]=="stop"
            s['last_turn']+=t==len(r['turns'])
            txt=par['baseline_text'].rsplit('</think>',1)[-1]
            s['has_tool_tag']+='<tool_call>' in txt
            s['has_prefix']+='<tool_call>' in txt and bool(txt.split('<tool_call>',1)[0].strip())
            s['same_name']+=p['candidate_call']['name']==par['baseline_tool_name']
            s['parent_incomplete_run']+=bool(r['errors'])
            s['has_response']+=bool(txt.strip())
    out[tag]={**stats, 'median_ms':{k:round(statistics.median(v),1) for k,v in gaps.items()}}
    print(tag,json.dumps(out[tag]),flush=True)
Path('stages.json').write_text(json.dumps(out,indent=2)+'\n')
