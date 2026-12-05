import json
import time
from watch import cmd,d,sample
log=d/'eval.log'
while not any(line.startswith('[1/') for line in log.read_text().splitlines()):
    time.sleep(2)
start=time.monotonic()
for i in range(13):
    time.sleep(max(0,start+600*i-time.monotonic()))
    sample()
    health=cmd("curl","--noproxy","*","--max-time","5","-s","-o","/dev/null","-w","%{http_code}","http://127.0.0.1:8035/health")
    print(json.dumps(dict(check=i,health=health,progress=cmd("tail","-n","4",str(log)).splitlines())),flush=True)
