import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAU = Path('/data/zhangs/LLMs/Projects/spork/tau2-bench')
PLAN = HERE / 'plan.json'
ARMS = ('baseline', 'd1_d2')
CLOCK = ZoneInfo('Asia/Shanghai')


def read(path):
    return json.loads(path.read_text())


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def get(base, route, data=None):
    request = urllib.request.Request(base + route, data=json.dumps(data).encode() if data else None,
                                     headers={'Content-Type':'application/json'})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=10) as response:
        return json.load(response)


def plan():
    from spork_unified_eval import load_tau2_tasks
    from transformers import AutoTokenizer
    from spork_core.qwen import QwenToolCallAdapter
    from spork_core.benchmarks.tau2 import load_tools
    tasks = [f"{r['domain']}:{r['task_id']}" for r in load_tau2_tasks(42)]
    reference = read(next((TAU.parent / 'results').glob('d3_formal_n155*/task_manifest.json')))
    assert len(set(tasks)) == len(tasks) == 155 and set(tasks) == {f"{i['domain']}:{i['task_id']}" for i in reference}
    tok = AutoTokenizer.from_pretrained('/data/zhangs/LLMs/Models/Qwen3-4B', local_files_only=True)
    adapter = QwenToolCallAdapter(tok, load_tools('retail'))
    prompt = adapter.render_main_prompt([{'role':'user','content':'Lookup an order.'}],enable_thinking=True)
    assert '{"name":' in prompt and '<function=' not in prompt
    files = [p for domain in ('airline','retail') for p in (TAU / 'data/tau2/domains' / domain).rglob('*') if p.is_file()]
    files += [TAU / 'src/tau2/domains' / domain / 'tools.py' for domain in ('airline','retail')]
    revision = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    assert revision == 'a027e4287758affd1fd4ecd0e1e79991faad1804'
    dump(PLAN,dict(revision=revision, tasks=tasks, precheck_index=tasks.index('retail:11'),
        shards={'45':[0,78], '67':[78,155]}, configs=ARMS, repeat=1, seed=42,
        inputs={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(files)},
        renderer_template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
        reference_p95_s=[59.4,49.8], primary='per-arm upstream error-free wall_s, sorted[floor(0.95*N)]',
        comparison='relative P95 reduction and speedup, plus paired sensitivity and ACTION quality'))
    print(len(tasks), Counter(t.split(':')[0] for t in tasks), 'precheck index', tasks.index('retail:11'))


def service(port, destination):
    url = 'http://127.0.0.1:' + port
    meta = dict(version=get(url,'/version'),models=get(url,'/v1/models'),boundary=get(url,'/tokenize',
                {'model':'qwen35-a3b','prompt':'<tool_call>','add_special_tokens':False}))
    assert meta['version']['version'].split('+')[0] == '0.19.1', meta['version']
    assert any(m['id']=='qwen35-a3b' for m in meta['models']['data']) and meta['boundary']['tokens']==[248058]
    destination.mkdir(parents=True, exist_ok=False)
    dump(destination/'service.json',meta)


def records(phase, lane, config):
    return sorted((HERE/'results'/phase/lane).glob(f'tau2_*/{config}/*.json'))


def precheck(lane, phase="precheck"):
    obj = {c:read(records(phase,lane,c)[0]) for c in ARMS}
    for c,r in obj.items():
        assert r['domain']=='retail' and str(r['task_id'])=='11' and not any(t.get('error') for t in r['turns'])
        assert any(t.get('baseline_has_tool_call') and '{"name"' in t.get('baseline_text','').replace('\n','').replace('{ ', '{') for t in r['turns']), (c,'JSON actor')
    assert any(t.get('spec_used') and t.get('hit_args_exact') and t.get('real_overlap_ms',0)>0 for t in obj['d1_d2']['turns']), 'zero verified early tool uses'
    print('retail:11 valid actor JSON, matched early tool used:',lane)


def monitor(phase="formal"):
    start=time.monotonic()
    destination = HERE/('logs' if phase=='formal' else phase)/'monitor.jsonl'
    with destination.open('x',buffering=1) as out:
        for i in range(7):
            time.sleep(max(0,start+i*600-time.monotonic()))
            states={}
            for lane,port in [('45',8044),('67',8046)]:
                try: version=get(f'http://127.0.0.1:{port}','/version')
                except OSError as exc: version={'error':str(exc)}
                completed, errors = {}, {}
                for c in ARMS:
                    complete = []
                    for path in records(phase,lane,c):
                        try:
                            complete.append(read(path))
                        except json.JSONDecodeError:
                            continue
                    completed[c] = len(complete)
                    errors[c] = sum(any(t.get('error') for t in r['turns']) for r in complete)
                states[lane]={'service':version, 'completed':completed, 'task_errors':errors}
            row=dict(check=i,elapsed_s=round(time.monotonic()-start,2),at=datetime.now(CLOCK).isoformat(),states=states)
            print(json.dumps(row),file=out,flush=True); print(json.dumps(row),flush=True)


def report(phase="formal"):
    plan_data=read(PLAN)
    arms={c:{} for c in ARMS}
    for lane,(lo,hi) in plan_data['shards'].items():
        for c in ARMS:
            ids=set()
            for p in records(phase,lane,c):
                r=read(p); k=f"{r['domain']}:{r['task_id']}"; assert k not in arms[c]
                arms[c][k]=r; ids.add(k)
            assert ids==set(plan_data['tasks'][lo:hi]),(lane,c,len(ids))
    def good(r):return not any(t.get('error') for t in r['turns'])
    def metrics(rows):
        ts=sorted(r['wall_s'] for r in rows if good(r))
        return dict(n=len(rows),failures=len(rows)-len(ts),mean_s=statistics.mean(ts),p95_s=ts[int(.95*len(ts))],
            quality_mean=statistics.mean(r['tau2_success']['reward'] for r in rows if r.get('tau2_success')),
            used=sum(t.get('spec_used',False) for r in rows for t in r['turns']),
            overlap_s=sum(t.get('real_overlap_ms',0) or 0 for r in rows for t in r['turns'])/1000)
    shared=[k for k in plan_data['tasks'] if all(good(arms[c][k]) for c in ARMS)]
    result={}
    for name,keys in [('upstream',plan_data['tasks']),('paired',shared)]:
        a={c:metrics([arms[c][k] for k in keys]) for c in ARMS}
        ratio=a['d1_d2']['p95_s']/a['baseline']['p95_s']
        result[name]=dict(arms=a,p95_fraction_reduced=1-ratio,speedup=1/ratio)
    rng = random.Random(42)
    by_domain = [[k for k in shared if k.startswith(d + ':')] for d in ('airline','retail')]
    def pct95(v):
        return sorted(v)[int(.95 * len(v))]
    reduced = []
    for _ in range(5000):
        draw = [k for keys in by_domain for k in rng.choices(keys, k=len(keys))]
        t = [pct95([arms[c][k]['wall_s'] for k in draw]) for c in ARMS]
        reduced.append(1 - t[1]/t[0])
    reduced.sort()
    result['paired_stratified_bootstrap'] = dict(replicates=5000, seed=42,
        fraction_reduced_ci95=[reduced[125], reduced[4874]])
    def trace(row):
        return [(t.get('baseline_tool_name'),t.get('baseline_tool_args')) for t in row['turns'] if t.get('baseline_has_tool_call')]
    identical = [k for k in shared if trace(arms['baseline'][k]) == trace(arms['d1_d2'][k])]
    result['same_tool_sequence_paired_tasks'] = len(identical)
    groups = {'same_tool_sequence':identical}
    for lane, (lo,hi) in plan_data['shards'].items():
        groups['gpu_'+lane] = [k for k in plan_data['tasks'][lo:hi] if k in shared]
    for domain in ('airline','retail'):
        groups[domain] = [k for k in shared if k.startswith(domain+':')]
    result['group_sensitivity'] = {}
    for group,keys in groups.items():
        if keys:
            group_p95 = {c:pct95([arms[c][k]['wall_s'] for k in keys]) for c in ARMS}
            result['group_sensitivity'][group] = dict(n=len(keys), p95_s=group_p95,
                reduction=1-group_p95['d1_d2']/group_p95['baseline'])
    def visible(t):
        return t.get('baseline_text','').rsplit('</think>',1)[-1]
    result['format_and_termination_checks'] = {}
    for c in ARMS:
        turns = [t for k in shared for t in arms[c][k]['turns']]
        result['format_and_termination_checks'][c] = dict(
            unparsed_tool_markers=sum(not t.get('baseline_has_tool_call') and any(
                marker in visible(t) for marker in ('<tool_call>','<function=')) for t in turns),
            unclosed_thinking=sum('<think>' in t.get('baseline_text','') and '</think>' not in t.get('baseline_text','') for t in turns),
            forced_conclusions=sum(t.get('mode')=='forced_conclusion' for t in turns))
    result['paired_timing_mechanism'] = {}
    for c in ARMS:
        turns = [t for k in shared for t in arms[c][k]['turns']]
        result['paired_timing_mechanism'][c] = dict(turns=len(turns), tool_calls=sum(bool(t.get('baseline_has_tool_call')) for t in turns),
            main_s=sum(t.get('main_end_ms',0) for t in turns)/1000,
            post_main_s=sum(t.get('turn_end_ms',0)-t.get('main_end_ms',0) for t in turns)/1000,
            probes=sum(t.get('num_probes',0) for t in turns), wasted=sum(bool(t.get('spec_wasted')) for t in turns))
    dump(HERE/'results'/('comparison.json' if phase=='formal' else f'comparison_{phase}.json'),result);print(json.dumps(result))


if __name__=='__main__':
    cmd,*args=sys.argv[1:]
    if cmd=='plan': plan()
    elif cmd=='service': service(args[0],Path(args[1]))
    elif cmd=='precheck': precheck(*args)
    elif cmd=='monitor': monitor(*args)
    elif cmd=='report': report(*args)
