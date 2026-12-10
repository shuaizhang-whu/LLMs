import json, time, subprocess, itertools
from datetime import datetime
from pathlib import Path
from urllib.request import urlopen
from collections import Counter
root=Path(__file__).resolve().parent
seen={}
def sample():
    arms={}
    for directory, cfg in [('pilot/nospec','nospec'),('nospec','nospec'),('origin','Origin'),('methods','spork'),('methods','raw')]:
        rows=[]
        for seal in (root/directory/'records').glob('*.json.seal'):
            if not seal.name.endswith('_'+cfg+'.json.seal'): continue
            if seal not in seen:
                r=json.loads(seal.with_suffix('').read_bytes())
                seen[seal]=(r['wall_s'],bool(r['errors']),r['turn_limit_reached'])
            rows.append(seen[seal])
        arms[directory+'/'+cfg]=dict(sealed=len(rows),errors=sum(r[1] for r in rows),turn_limit=sum(r[2] for r in rows),mean_run_s=round(sum(r[0] for r in rows)/len(rows),1) if rows else None)
    tools={}
    for f in root.glob('**/*.tools.jsonl'):
        counts=Counter()
        for line in f.read_text().splitlines():
            if not line.strip(): continue
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            counts['total']+=1
            if r['error']:counts[str(r['error']).split(':',1)[0]]+=1
        tools[str(f.relative_to(root))]=counts
    health={}
    for p in [8033,8034]:
        try:
            with urlopen('http://127.0.0.1:%s/health'%p, timeout=3) as resp: health[p]=resp.status
        except OSError as e:health[p]=str(e)
    return dict(arms=arms,tools=tools,health=health,gpus=subprocess.getoutput("nvidia-smi -i 4,5,6,7 --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits").splitlines(),windows=subprocess.getoutput("tmux list-panes -a -F '#{session_name}:#{window_name} #{pane_pid} #{pane_current_command}'").splitlines(),
        progress={p.name:subprocess.getoutput("tail -n 3 "+str(p)) for p in [root/'lane45.log',root/'lane67.log',*root.glob('*.eval.log')] if p.exists()})
start=time.monotonic()
with (root/'monitor_until_done.jsonl').open('x',buffering=1) as log:
    for i in itertools.count():
        time.sleep(max(0,start+i*600-time.monotonic()))
        row=dict(check=i,time=datetime.now().astimezone().isoformat(timespec='seconds'),elapsed_s=round(time.monotonic()-start,1),**sample())
        log.write(json.dumps(row,ensure_ascii=False)+'\n')
        if all(v["sealed"]==165 for k,v in row["arms"].items() if not k.startswith("pilot/")): break
