import json,sys,subprocess,shutil,time
from datetime import datetime
from pathlib import Path
import requests,psutil
model='Qwen/Qwen4-35B-A3B'
dest=Path('/data/zhangs/LLMs/Models/Qwen4-35B-A3B')
binary='/data/zhangs/anaconda3/envs/spork/bin/modelscope'
api='https://www.modelscope.cn/api/v1/models/'+model+'/repo/files'
manifest=Path('download_modelscope_manifest.json')
if not manifest.exists():
    resp=requests.get(api,params={'Revision':'master','Recursive':'true'},timeout=30)
    resp.raise_for_status()
    files=[f for f in resp.json()['Data']['Files'] if f['Type']=='blob']
    assert files and any(f['Name']=='model.safetensors.index.json' for f in files)
    manifest.write_text(json.dumps(files))
files=json.loads(manifest.read_bytes());total=sum(f['Size'] for f in files)
while True:
    final=0; count=0;written=0
    for f in files:
        p=dest/f['Path']
        if p.is_file() and p.stat().st_size==f['Size']:
            final+=f['Size'];count+=1
        part=dest/'._____temp'/f['Path']
        if part.is_file():written+=min(f['Size'],part.stat().st_size)
    procs=[]
    for proc in psutil.process_iter(['pid','cmdline']):
        a=proc.info['cmdline'] or []
        if 'download' in a and '--model' in a and model in a and '--local_dir' in a:
            if Path(a[a.index('--local_dir')+1]).resolve()==dest.resolve(): procs.append(proc.pid)
    free=shutil.disk_usage(dest).free
    print(datetime.now().astimezone().isoformat(timespec='seconds'),count,len(files),final,written,total,free,procs,flush=True)
    if count==len(files) and not procs:break
    if not procs and free >= total-final-written and count<len(files):
        subprocess.Popen([binary,'download','--model',model,'--local_dir',str(dest)])
    time.sleep(3600)
