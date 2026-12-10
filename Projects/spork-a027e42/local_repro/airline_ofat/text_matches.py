"""Count exact full-episode actor text matches across paired 43-task trials."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
def read_rows(pattern):
    rows={}
    for p in pattern:
        r=json.loads(p.read_text())
        k=r['task_id']
        assert k not in rows
        rows[k]=[t['baseline_text'] for t in r['turns']]
    assert len(rows)==43
    return rows

summary={}
for arm in ('baseline','d1_d2'):
    stock=read_rows(here.glob(f'*/stock/timed/*/{arm}/airline_*.json'))
    for name in ('batch','reduce','prior_stock','prior_stock_repeat'):
        files=(here.parent/'results'/name.removeprefix('prior_')).glob(f'*/*/{arm}/airline_*.json') if name.startswith('prior_') else here.glob(f'*/{name}/timed/*/{arm}/airline_*.json')
        other=read_rows(files)
        assert set(other)==set(stock)
        summary.setdefault(arm,{})[name]=sum(other[i]==stock[i] for i in stock)
(here/'text_matches.json').write_text(json.dumps(summary,indent=2)+'\n')
