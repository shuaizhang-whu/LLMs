import fcntl,getpass,json,os,signal,subprocess,time
from pathlib import Path
from tempfile import NamedTemporaryFile
import requests,psutil
root=Path(__file__).resolve().parent
folder=Path.home()/'.config/turnahead'
folder.mkdir(parents=True,exist_ok=True,mode=0o700)
key=getpass.getpass("Paste Exa API key (hidden): ").strip()
if not key: raise SystemExit("No key entered")
with requests.Session() as session:
    session.trust_env=False
    r=session.post("https://mcp.exa.ai/mcp",headers={"Authorization":"Bearer "+key,"Accept":"application/json, text/event-stream"},json={"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_search_exa","arguments":{"query":"NASA James Webb Space Telescope","numResults":1}}},timeout=35)
if r.status_code!=200 or '"content"' not in r.text or 'Title:' not in r.text:
    raise SystemExit(f"Exa verification failed (HTTP {r.status_code}); existing queues preserved.")
with NamedTemporaryFile(mode='w',dir=folder,delete=False) as tmp:
    tmp.write(key+'\n')
Path(tmp.name).replace(folder/'exa.key')
for arm,port in [('origin',8033),('methods',8034)]:
    with requests.Session() as local:
        local.trust_env=False
        local.get(f'http://127.0.0.1:{port}/health',timeout=5).raise_for_status()
for arm in ('origin','methods'):
    name='gaia-'+arm
    panes=subprocess.check_output(['tmux','list-panes','-s','-t','train','-F','#{window_name} #{pane_pid}'],text=True)
    for line in panes.splitlines():
        window,pid=line.split()
        if window!=name:continue
        for p in psutil.Process(int(pid)).children(recursive=True):
            args=p.cmdline()
            if str(root/'quota_aware_eval.py') in args and str(root/arm) in args:
                p.send_signal(signal.SIGINT)
                try:p.wait(timeout=90)
                except psutil.TimeoutExpired:raise SystemExit("Previous evaluator still draining")
    subprocess.run(['tmux','new-window','-d','-t','train','-n',name+'-account','-c',str(root),'bash restore_1209.sh '+arm+' run >> '+arm+'.1209.queue.log 2>&1'],check=True)
print("Exa search verified. Both resume commands submitted.")
