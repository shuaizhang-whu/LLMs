"""Honor Exa's Retry-After between trials. Keep the frozen model and tool evaluator."""
import fcntl,json,os,runpy,sys,time
from datetime import datetime
from pathlib import Path
import requests
root=Path(__file__).resolve().parent
runtime=root/'runtime'
sys.path[:0]=[str(runtime/'scripts'),str(runtime)]
from spork_core.benchmarks import gaia
key_path=Path.home()/'.config/turnahead/exa.key'
account_key=key_path.read_text().strip() if key_path.is_file() else None
auth={"Authorization":"Bearer "+account_key} if account_key else {}
if account_key:
    original_request=gaia.web_request
    def account_request(method,url,**kwargs):
        if url=="https://mcp.exa.ai/mcp":
            kwargs["headers"]={**kwargs.get("headers",{}),**auth}
        return original_request(method,url,**kwargs)
    gaia.web_request=account_request
    print("Exa account authentication enabled",flush=True)
original=gaia.setup
logs=[root/(a+'.tools.jsonl') for a in ('methods','nospec','origin')]
state=root/('exa_account_quota_state.json' if account_key else 'exa_quota_state.json')
offsets={p:p.stat().st_size if p.exists() else 0 for p in logs}

def new_limit():
    limited=False
    for path in logs:
        if not path.exists():continue
        with path.open('rb') as f:
            f.seek(offsets[path])
            for line in f:
                if not line.endswith(b'\n'): break
                item=json.loads(line)
                if item['tool']=='search' and '429 Client Error' in str(item['error']):limited=True
                offsets[path]+=len(line)
    return limited

def save(deadline):
    tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps({'retry_at':deadline}));tmp.replace(state)

def prepare_network():
    hit=new_limit()
    if not hit and not json.loads(state.read_bytes())['retry_at']: return
    with (root/'exa_quota.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        due=json.loads(state.read_bytes())['retry_at']
        if not due and not hit:return
        while True:
            if due>time.time():
                print('Waiting for Exa until',datetime.fromtimestamp(due).astimezone(),flush=True)
                time.sleep(max(0,due-time.time()))
            try:
                with requests.Session() as sess:
                    sess.trust_env=False
                    resp=sess.post('https://mcp.exa.ai/mcp',headers={'Accept':'application/json, text/event-stream',**auth},json={'jsonrpc':'2.0','id':1,'method':'tools/call','params':{'name':'web_search_exa','arguments':{'query':'James Webb Space Telescope NASA launch date','numResults':1}}},timeout=35)
                if resp.status_code==200 and '"content"' in resp.text and 'Title:' in resp.text:break
                delay=max(60,int(resp.headers.get('retry-after',300)))
                print('Exa search probe',resp.status_code,'retry in',delay,'seconds',flush=True)
            except (requests.RequestException,ValueError) as e:
                delay=300;print('Exa control request',type(e).__name__,flush=True)
            due=time.time()+delay+1;save(due)
        save(0);print('Exa resumed; proceeding with pending tasks',flush=True)

def setup(*args,**kwargs):
    prepare_network()
    return original(*args,**kwargs)
gaia.setup=setup
prepare_network()
runpy.run_path(str(runtime/'scripts/run_successor_full_eval.py'),run_name='__main__')
