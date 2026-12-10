"""Use the upstream P95 definition and the original per-lane arm order."""
import argparse
import ast
import json
import random
import re
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
HISTORY = HERE.parent / 'results'
ARMS = ('baseline', 'd1_d2')
CELLS = ('stock','batch','reduce')


def load(patterns):
    rows = {}
    for pattern in patterns:
        root, glob = pattern
        for file in root.glob(glob):
            r = json.loads(file.read_text())
            assert r['domain'] == 'airline' and all('error' not in t for t in r['turns'])
            assert r['task_id'] not in rows
            rows[r['task_id']] = (file, r)
    assert len(rows) == 43
    return rows


def p95(values):
    return sorted(values)[int(.95 * len(values))]


def historical():
    phases = ('formal','reverse','stock','stock_repeat')
    data = {p:{a:load([(HISTORY/p, f'*/*/{a}/airline_*.json')]) for a in ARMS} for p in phases}
    tails = {}
    selected = set()
    for label, pair in [('formal_reverse',phases[:2]),('stock_stock_repeat',phases[2:])]:
        tails[label] = {}
        for arm in ARMS:
            ordered = sorted((r['wall_s'],p,i) for p in pair for i,(_,r) in data[p][arm].items())
            tail = ordered[int(.95*len(ordered)):]
            tails[label][arm] = tail
            if arm == 'baseline':
                selected.update(i for w,p,i in tail)
    aligned = {}
    for i in sorted(selected, key=int):
        aligned[i] = {}
        for p in phases[:2]:
            src, old = data[p]['baseline'][i]
            lane=src.relative_to(HISTORY/p).parts[0]
            stock_first = (lane == '45')
            other = 'stock' if ((p == 'formal') == stock_first) else 'stock_repeat'
            dst, new = data[other]['baseline'][i]
            assert dst.relative_to(HISTORY/other).parts[0] == lane
            def details(r):
                return [dict(turn=t['turn'], tool=t['baseline_tool_name'], tokens=t['total_decode_tokens'],
                             tool_error=t.get('tool_result_preview','').startswith('{"error"')) for t in r['turns']]
            def first(predicate):
                for j,(a,b) in enumerate(zip(old['turns'],new['turns']),1):
                    if predicate(a,b): return j
            aligned[i][p] = dict(other=other, walls=[old['wall_s'],new['wall_s']],
                                  turns=[details(old),details(new)], first_different_text=first(lambda a,b:a['baseline_text']!=b['baseline_text']),
                                  first_different_action=first(lambda a,b:(a['baseline_tool_name'],a['baseline_tool_args'])!=(b['baseline_tool_name'],b['baseline_tool_args'])),
                                  first_100_token_length_difference=first(lambda a,b:abs(a['total_decode_tokens']-b['total_decode_tokens'])>=100))
    (HERE/'historical_alignment.json').write_text(json.dumps(dict(tails=tails,aligned_by_arm_order=aligned),indent=2)+'\n')


def final():
    services = {}
    fixed_replay = {}
    for lane in ('45', '67'):
        services[lane] = {}
        config = {}
        for cell in CELLS:
            base = HERE / lane / cell
            log = (base/'server.log').read_text()
            config[cell] = ast.literal_eval(re.search(r"non-default args: (\{[^\n]+\})", log)[1])
            version = json.loads((base/'verified/service.json').read_text())['version']['version']
            assert version.split('+')[0] == '0.19.1'
            budget = int(re.search(r"'compile_ranges_endpoints': \[(\d+)\]", log)[1])
            assert budget == (4096 if cell == 'batch' else 2048)
            assert 'enable_prefix_caching=True' in log and 'speculative_config=None' in log
            assert f"disable_custom_all_reduce={cell == 'reduce'}" in log
            services[lane][cell] = dict(effective_budget=budget, custom_all_reduce=cell!='reduce',
                                        kv_tokens=int(re.search(r"GPU KV cache size: ([0-9,]+) tokens", log)[1].replace(',', '')))
            record = json.loads((base/'fixed_replay.json').read_text())
            inputs = fixed_replay.setdefault(record['case'], {})
            samples = record['cache_pairs']
            assert [s['state'] for s in samples] == ['cold','warm','cold','warm']
            assert all(s['cache_counter_delta'] == 0 if s['state'] == 'cold' else s['cache_counter_delta'] > 0 for s in samples)
            inputs[cell] = dict(prompt_hash=record['prompt_sha256'],
                                generated_lengths=[len(s['token_ids']) for s in samples],
                                distinct_token_sequences=len({tuple(s['token_ids']) for s in samples}),
                                natural_replays_identical=record['results'][0]['text']==record['results'][1]['text'],
                                first_cold_tokens=samples[0]['token_ids'],
                                first_cold_call=samples[0]['text'].split('<tool_call>')[-1].split('</tool_call>')[0][:160]
                                if '<tool_call>' in samples[0]['text'].split('</think>')[-1] else None)
        for cell, delta in [('batch',{'max_num_batched_tokens':4096}), ('reduce',{'disable_custom_all_reduce':True})]:
            assert config[cell] == {**config['stock'], **delta}, (lane, cell, config)
    for cells in fixed_replay.values():
        assert len({x['prompt_hash'] for x in cells.values()}) == 1
        reference = cells['stock']['first_cold_tokens']
        for cell in cells.values():
            ids = cell.pop('first_cold_tokens')
            cell['first_token_differing_from_stock_1based'] = next((n for n,(t,u) in enumerate(zip(reference,ids),1) if t!=u),
                                                        min(len(reference),len(ids))+1 if len(reference)!=len(ids) else None)
    data = {cell:{a:load([(HERE/lane/cell/'timed',f'*/{a}/airline_*.json') for lane in ('45','67')]) for a in ARMS} for cell in CELLS}
    ids = sorted(data['stock']['baseline'], key=int)
    assert all(set(rows)==set(ids) for arms in data.values() for rows in arms.values())
    def metrics(cell, draw):
        b,s = ([data[cell][a][i][1]['wall_s'] for i in draw] for a in ARMS)
        return dict(baseline_p95=p95(b),spork_p95=p95(s),p95_reduction=1-p95(s)/p95(b),baseline_mean=mean(b),spork_mean=mean(s))
    estimates = {c:metrics(c,ids) for c in CELLS}
    for c in CELLS:
        estimates[c]['arms'] = {}
        for a in ARMS:
            rows = [data[c][a][i][1] for i in ids]
            ranked = sorted(rows,key=lambda r:r['wall_s'])
            estimates[c]['arms'][a]=dict(tail=[(r['task_id'],r['wall_s']) for r in ranked[int(.95*len(rows)):]],
                action=sum(r['tau2_success']['reward'] for r in rows), calls=sum(t['baseline_has_tool_call'] for r in rows for t in r['turns']),
                used=sum(bool(t.get('spec_used')) for r in rows for t in r['turns']), mean_tokens=mean(sum(t['total_decode_tokens'] for t in r['turns']) for r in rows))
    intervals={}
    rng=random.Random(42)
    for c in CELLS[1:]:
        estimates[c]['per_task_baseline_delta']={i:round(data[c]['baseline'][i][1]['wall_s']-data['stock']['baseline'][i][1]['wall_s'],3) for i in ids}
        draws={'baseline_p95':[],'p95_reduction':[]}
        for _ in range(5000):
            sample=rng.choices(ids,k=len(ids))
            stock,trial=(metrics(k,sample) for k in ('stock',c))
            for field in draws: draws[field].append(trial[field]-stock[field])
        intervals[c]={field:[sorted(v)[125],sorted(v)[4874]] for field,v in draws.items()}
    (HERE/'comparison.json').write_text(json.dumps(dict(n=43,services=services,cells=estimates,
                      paired_change_ci95=intervals,fixed_replay=fixed_replay),indent=2)+'\n')

if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('phase',choices=('historical','final'))
    if parser.parse_args().phase=='historical': historical()
    else: final()
