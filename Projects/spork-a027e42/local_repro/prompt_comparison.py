import json
from pathlib import Path
from transformers import AutoTokenizer

from audit import HERE,dump
from spork_core.benchmarks.tau2 import load_system_prompt,load_tools
from spork_core.qwen import QwenToolCallAdapter
from spork_unified_eval import load_tau2_tasks

native=AutoTokenizer.from_pretrained('/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B',local_files_only=True)
render=AutoTokenizer.from_pretrained('/data/zhangs/LLMs/Models/Qwen3-4B',local_files_only=True)
old=Path('/data/zhangs/LLMs/Projects/TurnAhead/results/A40/q35_moe_tau2_json_v2/origin45/records')
summary={}
for task in load_tau2_tasks(42):
    d=task['domain']
    if d in summary: continue
    k=str(task['task_id'])
    previous=json.loads((old/f'{d}_{k}_r0_Origin.json').read_text())
    ids=previous['turns'][0]['prompt_token_ids']
    msgs=[{'role':'system','content':load_system_prompt(d)}, {'role':'user','content':task['user_message']}]
    prompt=QwenToolCallAdapter(render,load_tools(d)).render_main_prompt(msgs,enable_thinking=True)
    new=native.encode(prompt,add_special_tokens=False)
    first=next((i for i,(a,b) in enumerate(zip(ids,new)) if a!=b),min(len(ids),len(new)))
    summary[d]=dict(id=k, old_tokens=len(ids),author_tokens=len(new),common_prefix_tokens=first,
                    old_at_divergence=native.decode(ids[max(0,first-8):first+26]),
                    author_at_divergence=native.decode(new[max(0,first-8):first+26]),
                    old_suffix=native.decode(ids[-12:]),author_suffix=native.decode(new[-12:]))
dump(HERE/'results'/'prompt_comparison.json',summary)
print(summary)
