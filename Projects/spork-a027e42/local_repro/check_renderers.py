import hashlib
import json
import subprocess
import sys
from pathlib import Path

from spork_core.qwen import QwenToolCallAdapter
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
RENDERER='/data/zhangs/LLMs/Models/Qwen3-4B'
SERVER='/data/zhangs/LLMs/environments/spork-vllm0191/bin/python'

def render(inputs):
    tok=AutoTokenizer.from_pretrained(RENDERER,local_files_only=True)
    result={}
    for item in inputs['tasks']:
        d,k,user=item
        a=QwenToolCallAdapter(tok,inputs['domains'][d]['tools'])
        msgs=[{'role':'system','content':inputs['domains'][d]['system']},{'role':'user','content':user}]
        values=[a.render_main_prompt(msgs,enable_thinking=True),
                a.build_probe_prompt(msgs,enable_thinking=True,observed_main_prefix='<think>\n')]
        result[f'{d}:{k}']=[hashlib.sha256(v.encode()).hexdigest() for v in values]
    return result

if __name__=='__main__' and '--stdin' in sys.argv:
    print(json.dumps(render(json.load(sys.stdin))))
elif __name__=='__main__':
    from spork_unified_eval import load_tau2_tasks
    from spork_core.benchmarks.tau2 import load_tools,load_system_prompt
    inputs=dict(domains={d:dict(tools=load_tools(d),system=load_system_prompt(d)) for d in ('airline','retail')},
                tasks=[(r['domain'],r['task_id'],r['user_message']) for r in load_tau2_tasks(42)])
    original=render(inputs)
    alt=json.loads(subprocess.run([SERVER,__file__,'--stdin'],input=json.dumps(inputs),capture_output=True,
                                  text=True,check=True).stdout)
    diff=[k for k in original if original[k]!=alt[k]]
    out={'renderer':RENDERER,'conditions':['initial actor','initial fork with fixed observed prefix'],
         'initial_prompts':len(original),'differing_task_ids':diff, 'all_hashes':original}
    (HERE/'results/renderer_versions.json').write_text(json.dumps(out,indent=2)+'\n')
    print(len(original), 'tasks; differing task IDs:',diff)
