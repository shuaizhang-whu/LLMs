"""Decompose paired old A40 timings using only Origin/SPORK seals."""
import json
import statistics
from pathlib import Path

from audit import ARMS, HERE, read, dump, records

OLD = Path('/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_tau2_json_v2')


def old_rows():
    arms = {arm: {} for arm in ARMS}
    for folder, pattern, arm in [('origin45', '*_Origin.json', 'baseline'),
                                 ('methods67', '*_spork.json', 'd1_d2'),
                                 ('spork45', '*_spork.json', 'd1_d2')]:
        for p in (OLD/folder/'records').glob(pattern):
            assert p.with_suffix('.json.seal').is_file(), p
            r = read(p)
            key = (r['group_id'],r['repeat'])
            assert key not in arms[arm], key
            arms[arm][key] = r
    assert set(arms['baseline']) == set(arms['d1_d2']) and len(arms['baseline']) == 310
    return arms


def mean_per_task(rows):
    walls = [r['wall_s'] for r in rows]
    turns = [t for r in rows for t in r['turns']]
    n = len(walls)
    def per_task(field):
        return sum(t.get(field) or 0 for t in turns)/n
    main = per_task('main_end_ms')/1000
    return dict(n=n, wall_s=statistics.mean(walls), p95_s=sorted(walls)[int(n*.95)],
                logged_main_end_s=main, residual_wall_s=statistics.mean(walls)-main,
                used=per_task('spec_used'), wasted=per_task('spec_wasted'),
                tool_calls=per_task('baseline_has_tool_call'), probes=per_task('num_probes'),
                recorded_overlap_s=per_task('real_overlap_ms')/1000)


if __name__ == '__main__':
    old = old_rows()
    valid = [k for k in old['baseline'] if all(not old[c][k]['errors'] for c in ARMS)]
    out = {'timing_note':'Upstream records main_end_ms when the controller awaits the main task after the probe loop. The older harness timestamps stream completion. Neither logged overlap nor residual isolates the causal GPU cost across implementations.', 'old_paired':{c:mean_per_task([old[c][k] for k in valid]) for c in ARMS}}
    current = {c:{} for c in ARMS}
    for c in ARMS:
        for lane in ('45','67'):
            for p in records('formal',lane,c):
                r=read(p)
                current[c][f"{r['domain']}:{r['task_id']}"]=r
    assert len(current['baseline']) == len(current['d1_d2']) == 155
    paired = sorted(set(k[0] for k in valid if all(
        not any(t.get('error') for t in current[c][k[0]]['turns']) for c in ARMS)))
    old_by_task = {}
    for c in ARMS:
        # Give each task ID equal weight even if only one old repeat was valid.
        per_id = [mean_per_task([old[c][k] for k in valid if k[0]==i]) for i in paired]
        old_by_task[c] = {field:statistics.mean(r[field] for r in per_id)
                          for field in per_id[0] if field not in ('p95_s','n')}
    out['common_task_ids'] = dict(n=len(paired), old_mean_of_task_means=old_by_task,
                                  reproduction={c:mean_per_task([current[c][i] for i in paired]) for c in ARMS})
    dump(HERE/'results'/'comparison_previous.json',out)
    print(json.dumps(out))
