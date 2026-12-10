import signal,sys,subprocess
from pathlib import Path
import psutil
d,out,port,pid=sys.argv[1:]
panes=subprocess.check_output(["tmux","list-panes","-a","-F","#{session_name}\t#{pane_pid}\t#{pane_start_command}"],text=True)
matches=[]
for line in panes.splitlines():
    session,root,command=line.split("\t",2)
    if session!="vllm" or f"{d}/launch.sh bfcl serve " not in command:
        continue
    for proc in psutil.Process(int(root)).children(recursive=True):
        args=proc.cmdline()
        if "launch_vllm_spork_http.py" in args and "--port" in args and args[args.index("--port")+1]==port:
            if any(c.status==psutil.CONN_LISTEN and c.laddr.port==int(port) for c in proc.net_connections("tcp")):
                matches.append(proc)
if len(matches)!=1 or (pid and matches[0].pid!=int(pid)):
    sys.exit("The n-gram service has changed owners. Refusing to stop it.")
matches[0].send_signal(signal.SIGINT)
