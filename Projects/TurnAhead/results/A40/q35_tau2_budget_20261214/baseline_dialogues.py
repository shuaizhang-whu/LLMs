"""Extract the two serial baselines only, without running model or tools."""
from pathlib import Path
import json,hashlib,re,gzip
from transformers import AutoTokenizer
from run_q35_tau2_paired import read_completed, record_path, WEIGHTS, load_tau2_tasks
D=Path(__file__).resolve().parent
actor=AutoTokenizer.from_pretrained(WEIGHTS,local_files_only=True)
tasks={f"{t['domain']}:{t['task_id']}":t["user_message"] for t in load_tau2_tasks(42)}
count=verified=0
with gzip.open(D/'baseline_dialogues.jsonl.gz','wt',encoding='utf-8') as f:
    for budget,folder in [(8192,D.parent/'q35_tau2_serial_4096_20261214/formal'),(65536,D/'formal')]:
        for item in json.loads((folder/'manifest.json').read_text())['schedule']:
            if item['config']!='serial': continue
            row=read_completed(record_path(folder,item),item)
            failed=row.get('failed_generation')
            turns=row['turns']
            output=[]
            for i,t in enumerate(turns):
                a=dict(text=t['baseline_text'],tokens=len(t['main_token_ids']),elapsed_s=t['turn_end_ms']/1000,
                       call=t['baseline_tool_name'],args=t['baseline_tool_args'])
                if t['baseline_has_tool_call']:
                    nxt=turns[i+1] if i+1<len(turns) else failed
                    prompt=actor.decode(nxt['prompt_token_ids'],clean_up_tokenization_spaces=False)
                    results=re.findall(r'<tool_response>\n(.*?)\n</tool_response>',prompt,flags=re.S)
                    obs=results[-1]
                    assert hashlib.sha256(obs.encode()).hexdigest()==t['tool_result_sha256'],(item,i)
                    verified+=1
                    a['tool']=obs
                if t.get('mode')=='forced_conclusion':
                    a['forced']=True
                output.append(a)
            if failed:
                output.append(dict(text=failed['text'],tokens=len(failed['token_ids']),failure=failed['finish_reason']))
            rec=dict(budget=budget,task=item['group_id'],repeat=item['repeat'],user=tasks[item['group_id']],
                wall_s=row['wall_s'],errors=row['errors'],action=row['action_reward']['reward'],turns=output)
            print(json.dumps(rec,ensure_ascii=False),file=f)
            count+=1
assert count==620
print(count,'dialogues;',verified,'tool responses verified by SHA-256')
