"""Five-minute live snapshots of the registered jobs on physical GPUs 4 and 5."""
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path(sys.argv[1])
plan = json.loads((root / 'parallel_schedule.json').read_text())
t0 = plan['formal_start_epoch']

def command(*args):
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()

def csv_rows(output):
    return [[c.strip() for c in row] for row in csv.reader(output.splitlines())]

def last_line(path):
    if not path.is_file():
        return ''
    with path.open('rb') as f:
        f.seek(max(0, path.stat().st_size - 8000))
        lines = f.read().decode(errors='replace').splitlines()
    return next((s.strip()[:164] for s in reversed(lines) if s.strip()), '')

def read(path):
    return path.read_text().strip() if path.is_file() else None

def snapshot():
    raw = command('nvidia-smi','-i','4,5','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total','--format=csv,noheader,nounits')
    gpus = {index:{'uuid':uuid,'util_pct':int(util),'used_mib':int(used),'total_mib':int(total),'pids_mib':{}} for index,uuid,util,used,total in csv_rows(raw)}
    by_uuid = {v['uuid']:v for v in gpus.values()}
    apps = command('nvidia-smi','-i','4,5','--query-compute-apps=gpu_uuid,pid,used_memory','--format=csv,noheader,nounits')
    for uuid,pid,memory in csv_rows(apps):
        by_uuid[uuid]['pids_mib'][pid] = int(memory)
    windows = command('tmux','list-windows','-t','train','-F','#{window_name}').splitlines()
    processes = command('ps','-eo','pid=,args=').splitlines()
    reports = {}
    e1_exit = read(root / 'formal.exit')
    for method in plan['comparison']['methods']:
        folder = root / 'formal' / method
        results = folder / 'metrics.json'
        args = next((s.split() for s in processes if 'compare_llama7b.py' in s and str(root) in s and s.rstrip().endswith('--method '+method) and len(s.split())>1 and 'python' in Path(s.split()[1]).name), None)
        pid = args[0] if args else None
        state = 'done' if results.exists() else 'running' if pid else 'failed' if e1_exit not in (None,'0') and folder.exists() else 'blocked' if e1_exit not in (None,'0') else 'waiting'
        if e1_exit is None and plan['comparison']['window'] not in windows and state != 'done':
            state = 'stopped'
        reports[method] = {'gpu':'4','state':state,'pid':pid,'progress':last_line(folder/'run.log')}
        if results.exists():
            reports[method]['wt2_ppl']=json.loads(results.read_text())['wt2_ppl']
    for job in plan['jobs']:
        folder=root/'dispatch'/job['id']
        rc=read(folder/'exit')
        pid=read(folder/'pid')
        alive=pid is not None and (Path('/proc')/pid).exists()
        if rc is not None:
            state='done' if rc=='0' else 'failed'
        elif job['window'] not in windows:
            state='stopped'
        elif alive:
            state='running'
        elif job['id']=='g4-directions' and e1_exit not in (None,'0') and not (root/job['prerequisite']).exists():
            state='blocked'
        else:
            state='waiting'
        if job['id']=='g4-directions' and state=='running' and (root/'followup/discarded_directions/validation_gradients.pt').is_file() and not (root/'formal/fr_v16/model.pt').is_file():
            state='waiting_for_weights'
        if job.get('experiment')=='gfwsvd' and state=='running' and not (root/'formal/gfwsvd/model.pt').exists():
            state='waiting_for_weights'
        result={'gpu':str(job['gpu']),'state':state,'pid':pid if alive else None,'progress':last_line(folder/'run.log')}
        if (root/job['metrics']).is_file():
            metrics=json.loads((root/job['metrics']).read_text())
            if 'wt2_ppl' in metrics:
                result['wt2_ppl']=metrics['wt2_ppl']
        reports[job['id']]=result
    registered={v['pid'] for v in reports.values() if v['pid']}
    external={i:[pid for pid in g['pids_mib'] if pid not in registered] for i,g in gpus.items()}
    now=time.time()
    return {'time':datetime.fromtimestamp(now).isoformat(timespec='seconds'),'epoch':int(now),'tick':int((now-t0)//300),'gpus':gpus,'jobs':reports,'unregistered_pids':external}

history = root/'monitor_all.jsonl'
while True:
    data=snapshot()
    with history.open('a') as f:
        print(json.dumps(data,ensure_ascii=False),file=f)
    print(data['time'], ' | '.join(f"{k}: {v['state']}" for k,v in data['jobs'].items()),flush=True)
    if all(v['state'] in ('done','failed','blocked','stopped') for v in data['jobs'].values()):
        break
    time.sleep(max(0, data['epoch'] + plan['monitor_interval_seconds'] - time.time()))
