import json
from pathlib import Path
from transformers import AutoTokenizer
from spork_core.benchmarks.tau2 import get_environment, load_system_prompt, load_tools
from spork_core.executors import Tau2ToolExecutor
from spork_core.qwen import QwenToolCallAdapter
from spork_core.turn_runner import _append_tool_messages
from spork_unified_eval import load_tau2_tasks

work=Path(__file__).resolve().parent
ids=json.loads((work/"ids.json").read_text())
tasks={f"{t['domain']}:{t['task_id']}":t for t in load_tau2_tasks(42)}
tokenizer=AutoTokenizer.from_pretrained("/data/zhangs/LLMs/Models/Qwen3-4B",local_files_only=True)
out=work/"prefix_cases"
out.mkdir(exist_ok=True)
for lane in ("01","67"):
    cases=[]
    for key in ids[lane]["pilot"]:
        domain,num=key.split(":")
        record=json.loads(next((work.parent/"results/formal").glob(f"*/*/d1_d2/{domain}_{num}.json")).read_bytes())
        adapter=QwenToolCallAdapter(tokenizer,load_tools(domain))
        msgs=[dict(role="system",content=load_system_prompt(domain)),dict(role="user",content=tasks[key]["user_message"])]
        executor=Tau2ToolExecutor(get_environment(domain),floor_s=0)
        for t in record["turns"]:
            probes=t.get("probes",[])
            text=t.get("baseline_text","")
            if not t.get("baseline_has_tool_call"):
                break
            call=dict(name=t["baseline_tool_name"],arguments=t["baseline_tool_args"])
            prefix_len=probes[1]["observed_prefix_len"]-7 if len(probes)>1 else 0
            if (text.startswith("<think>") and probes and probes[0]["observed_prefix_len"]==7 and
                    7<prefix_len<=len(text) and "</think>" not in text[:prefix_len]):
                literal=text[:prefix_len]
                prompt=adapter.render_main_prompt(msgs,enable_thinking=True)
                cases.append(dict(task=key,turn=t["turn"],call=call,main_prefix=prompt+literal,
                   original=adapter.build_probe_prompt(msgs,enable_thinking=True,observed_main_prefix="<think>"+literal),
                   corrected=adapter.build_probe_prompt(msgs,enable_thinking=True,observed_main_prefix=literal)))
                break
            result,_=executor.execute(call)
            assert len(result)==t["tool_result_len"] and adapter.preview(result)==t["tool_result_preview"], (key,t["turn"])
            _append_tool_messages(msgs,text,result)
    (out/(lane+".json")).write_text(json.dumps(cases,ensure_ascii=False)+"\n")
    print(lane,len(cases),[(c["task"],c["turn"]) for c in cases],flush=True)
