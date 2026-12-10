import sys
from pathlib import Path
from spork_core.benchmarks.gaia import WebTools,score,setup
from transformers import AutoTokenizer
case={"task_id":"local-smoke","Question":"What is 6 times 7?","Final answer":"42"}
a,m,e,l=setup("gaia",AutoTokenizer.from_pretrained("/data/zhangs/LLMs/Models/Qwen3-32B",local_files_only=True),case,0)
assert "42" not in a.render_main_prompt(m,enable_thinking=True)
assert score("gaia",case,dict(errors=[],turn_limit_reached=False,turns=[dict(final_answer="FINAL ANSWER: 42",baseline_has_tool_call=False)]))=={"em":1.,"f1":1.}
web=WebTools("local-smoke")
print("search",web.invoke("search",{"query":"What is the height of Mount Everest?"})[:180],flush=True)
print("browse",len(web.invoke("browse_with_goal",{"url":"https://en.wikipedia.org/wiki/Mount_Everest","goal":"height"})),flush=True)
print("PASS",flush=True)
