"""Reconstruct the same baseline turn from each historical arm-order-matched trace."""
import hashlib
import json
from pathlib import Path

from transformers import AutoTokenizer
from spork_core.benchmarks.tau2 import get_environment, load_system_prompt, load_tools
from spork_core.executors import Tau2ToolExecutor
from spork_core.qwen import QwenToolCallAdapter
from spork_core.turn_runner import _append_tool_messages
from spork_unified_eval import load_tau2_tasks

here=Path(__file__).resolve().parent
tasks={str(t["task_id"]):t for t in load_tau2_tasks(42) if t["domain"]=="airline"}
renderer=AutoTokenizer.from_pretrained("/data/zhangs/LLMs/Models/Qwen3-4B", local_files_only=True)
adapter=QwenToolCallAdapter(renderer,load_tools("airline"))
out={}
for task, turn, initial, stock in [('15',3,'reverse','stock'),('20',4,'formal','stock'),('17',6,'formal','stock_repeat'),('23',3,'reverse','stock_repeat'),('37',5,'formal','stock')]:
    for phase in (initial,stock):
        p=next((here.parent/'results'/phase).glob(f'*/*/baseline/airline_{task}.json'))
        record=json.loads(p.read_text())
        executor=Tau2ToolExecutor(get_environment('airline'),floor_s=0)
        messages=[dict(role="system",content=load_system_prompt('airline')),dict(role="user",content=tasks[task]['user_message'])]
        for t in record['turns'][:turn-1]:
            result,_=executor.execute(dict(name=t['baseline_tool_name'],arguments=t['baseline_tool_args']))
            assert len(result)==t['tool_result_len'] and adapter.preview(result)==t['tool_result_preview'], (task,phase,t['turn'])
            _append_tool_messages(messages,t['baseline_text'],result)
        prompt=adapter.render_main_prompt(messages,enable_thinking=True)
        k=f'{task}-{turn}'
        out.setdefault(k,{})[phase]=hashlib.sha256(prompt.encode()).hexdigest()
        if phase==initial and task in ('15','20'):
            (here/f'fixed-{k}.txt').write_text(prompt)
(here/'input_hashes.json').write_text(json.dumps(out,indent=2)+'\n')
