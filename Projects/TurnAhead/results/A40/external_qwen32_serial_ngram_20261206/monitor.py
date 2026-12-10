import json, time, subprocess, re
from pathlib import Path
from urllib import request
from datetime import datetime
from zoneinfo import ZoneInfo
from collections import Counter
root=Path(__file__).resolve().parent
ports={'bfcl':8033,'hotpotqa':8034}
known={b:{} for b in ports}
tz=ZoneInfo('Asia/Shanghai')
def log(b):
    p=root/(b+'.eval.log')
    return p.read_text(errors='replace') if p.exists() else ''
def sample(b,port):
    try:
        with request.urlopen(f'http://127.0.0.1:{port}/health',timeout=5) as r: health=r.status
    except OSError as e: health=str(e)
    for f in (root/b/'records').glob('*.json.seal'):
        if f.name in known[b]: continue
        r=json.loads(f.with_suffix('').read_bytes())
        known[b][f.name]=(r['errors'],r['turn_limit_reached'],sum(t['num_probes'] for t in r['turns']),sum(r['d3_counters'].values()),r['prefetch'].get('adopted',0))
    entries=list(known[b].values())
    lines=log(b).splitlines()
    return dict(health=health,sealed=len(entries),failures=sum(bool(v[0]) for v in entries),
        causes=dict(Counter(e for v in entries for e in v[0])),turn_limit=sum(v[1] for v in entries),
        probes=sum(v[2] for v in entries),d3=sum(v[3] for v in entries),adopted=sum(v[4] for v in entries),
        current=next((s for s in reversed(lines) if re.match(r'^\[\d+/200\]',s)),''),progress=next((s for s in reversed(lines) if s.startswith('进度 ')),''))
while not all(re.search(r'^\[\d+/200\]',log(b),re.M) for b in ports): time.sleep(2)
start=time.monotonic()
with (root/'monitor_2h.jsonl').open('x',buffering=1) as out:
    for i in range(13):
        time.sleep(max(0,start+i*600-time.monotonic()))
        row=dict(check=i,elapsed_s=round(time.monotonic()-start,2),beijing=datetime.now(tz).isoformat(timespec='seconds'),
            runs={b:sample(b,p) for b,p in ports.items()},
            gpus=subprocess.getoutput('nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits').splitlines(),
            windows=subprocess.getoutput("tmux list-panes -a -F '#{session_name}:#{window_name} #{pane_pid} #{pane_current_command}'").splitlines())
        line=json.dumps(row,ensure_ascii=False);out.write(line+'\n');print(line,flush=True)
