import json,sys,time
from pathlib import Path
p=Path('monitor_hourly.jsonl')
for i in range(int(sys.argv[1]),int(sys.argv[2])+1):
 while len(rows:=p.read_text().splitlines())<=i:
  if time.time()-p.stat().st_mtime>3700:sys.exit("monitor stale")
  time.sleep(12)
 r=json.loads(rows[i]);names=[w.split()[0] for w in r['windows']]; a=r['arms'];counts=[a[k]['sealed'] for k in ('origin/Origin','methods/spork','methods/raw')]
 print(i,r['time'],counts,r['health'],flush=True)
 for lane,pending in [('origin',counts[0]<165),('methods',sum(counts[1:])<330)]:
  if pending and (('train:gaia-'+lane+'-account' not in names) or ('vllm:gaia-'+lane not in names)):sys.exit('lane exited: '+lane)
 if min(counts)==165:break
