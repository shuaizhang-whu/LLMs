import datetime as dt
import json
import subprocess
import time
from pathlib import Path
from zoneinfo import ZoneInfo
d=Path(__file__).resolve().parent
def cmd(*args):
    return subprocess.run(args,capture_output=True,text=True).stdout.strip()
def sample():
    counts={b:len(list((d.parent/f'external_qwen32_{b}_v1/records').glob('*.json.seal'))) for b in ['bfcl','hotpotqa']}
    panes=cmd('tmux','-L','turnahead67','list-panes','-a','-F','#S:#W #{pane_pid} #{pane_current_command}').splitlines()
    gpu=cmd('nvidia-smi','-i','6,7','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits').splitlines()
    now=dt.datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    n=len(list((d/'main/records').glob('*.json.seal')))
    print(json.dumps(dict(beijing=now,old=counts,panes=panes,gpu=gpu,moe_sealed=n)),flush=True)
    return counts,panes,gpu
if __name__=='__main__':
    while True:
        counts,panes,gpu=sample()
        if not any(p.startswith('vllm:') for p in panes) and len(gpu)==2 and all(int(g.split(',')[1])<2048 for g in gpu) and (d/'ready67').exists():
            break
        time.sleep(600)
    subprocess.run(['bash',str(d/'queue.sh')],check=True)
