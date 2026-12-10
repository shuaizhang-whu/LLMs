"""Check visible tool/think markers without changing the author's primary metric."""
import json
from pathlib import Path
from audit import ARMS, HERE, read, dump, records
from spork_unified_eval import _p95_nearest_rank

def suspicious(r):
    for t in r['turns']:
        text=t.get('baseline_text','')
        visible=text.rsplit('</think>',1)[-1]
        if ('<think>' in text and '</think>' not in text) or (
                not t.get('baseline_has_tool_call') and any(s in visible for s in ('<tool_call>','<function='))):
            return True
    return False

def audit(phases):
    arms={c:{} for c in ARMS}
    for ph in phases:
        for lane in ('45','67'):
            for c in ARMS:
                for f in records(ph,lane,c):
                    r=read(f)
                    arms[c][(ph,r['domain'],str(r['task_id']))]=r
    assert arms['baseline'].keys()==arms['d1_d2'].keys()
    keys=[k for k in arms['baseline'] if all(not suspicious(arms[c][k]) and not any(t.get('error') for t in arms[c][k]['turns']) for c in ARMS)]
    b,s=[_p95_nearest_rank([arms[c][k]['wall_s'] for k in keys]) for c in ARMS]
    return dict(paired_retained=len(keys),total=len(arms['baseline']),baseline_p95_s=b,d1_d2_p95_s=s,reduction=1-s/b)
if __name__=='__main__':
    import sys
    phases=sys.argv[1:]
    result=audit(phases)
    dump(HERE/'results'/('format_sensitivity_'+'_'.join(phases)+'.json'),result)
    print(json.dumps(result))
