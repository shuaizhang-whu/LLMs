"""Local template equivalence and request schema check. Does not submit inference jobs."""
import json, urllib.request
from pathlib import Path
from transformers import AutoTokenizer
from run_q35_tau2_paired import (WEIGHTS, RENDERER, load_tau2_tasks, load_system_prompt, load_tools, write_json)
D = Path(__file__).resolve().parent
with urllib.request.urlopen('http://127.0.0.1:8067/openapi.json',timeout=8) as f:
    schemas = json.load(f)['components']['schemas']
props = schemas['CompletionRequest']['properties']
result = dict(completions_effort='reasoning_effort' in props,
              chat_effort=schemas['ChatCompletionRequest']['properties']['reasoning_effort'])
assert not result['completions_effort']
tasks = load_tau2_tasks(42)
actor = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
for name,tok in [('paper',AutoTokenizer.from_pretrained(RENDERER, local_files_only=True)),('native',actor)]:
    assert 'reasoning_effort' not in tok.chat_template
    checked = 0
    for t in tasks:
        messages = [dict(role='system',content=load_system_prompt(t['domain'])),dict(role='user',content=t['user_message'])]
        def encode(**kw):
            prompt = tok.apply_chat_template(messages,tools=load_tools(t['domain']),tokenize=False,
                                              add_generation_prompt=True,**kw)
            return actor.encode(prompt,add_special_tokens=False)
        ids = encode(enable_thinking=True)
        assert ids == encode(enable_thinking=True,reasoning_effort='max')
        if not checked:
            assert ids != encode(enable_thinking=False)
        checked += 1
    result[name] = dict(max_identical_to_thinking_on=checked, tasks=len(tasks),effort_in_template=False)
    assert checked == 155
write_json(D/'effort_check.json',result)
print(result)
