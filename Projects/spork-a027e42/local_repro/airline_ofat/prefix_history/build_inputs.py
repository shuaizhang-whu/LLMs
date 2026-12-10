import json, hashlib
from pathlib import Path
from transformers import AutoTokenizer
from spork_core.benchmarks.tau2 import get_environment, load_system_prompt, load_tools
from spork_core.executors import Tau2ToolExecutor
from spork_core.qwen import QwenToolCallAdapter
from spork_core.turn_runner import _append_tool_messages
from spork_unified_eval import load_tau2_tasks

here=Path(__file__).resolve().parent
source=next((here.parent/'45/batch/timed').glob('*/baseline/airline_20.json'))
r=json.loads(source.read_text())
task=next(t for t in load_tau2_tasks(42) if t['domain']=='airline' and str(t['task_id'])=='20')
tokenizer=AutoTokenizer.from_pretrained('/data/zhangs/LLMs/Models/Qwen3-4B',local_files_only=True)
adapter=QwenToolCallAdapter(tokenizer,load_tools('airline'))
exe=Tau2ToolExecutor(get_environment('airline'),floor_s=0)
msgs=[dict(role='system',content=load_system_prompt('airline')),dict(role='user',content=task['user_message'])]
for n in range(4):
    prompt=adapter.render_main_prompt(msgs,enable_thinking=True)
    if n==3:
        assert prompt==(here.parent/'fixed-20-4.txt').read_text()
        break
    (here/f'input{n+1}.txt').write_text(prompt)
    t=r['turns'][n]
    result,_=exe.execute(dict(name=t['baseline_tool_name'],arguments=t['baseline_tool_args']))
    assert len(result)==t['tool_result_len'] and adapter.preview(result)==t['tool_result_preview']
    _append_tool_messages(msgs,t['baseline_text'],result)
