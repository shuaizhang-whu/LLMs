"""Validate native xhigh inputs, XML parsing and history with the actual benchmark tools."""
import hashlib
import json
from pathlib import Path

from run_q35_tau2_paired import get_environment, load_tools, load_system_prompt, load_tau2_tasks, write_json
from q4_adapter import WEIGHTS, EFFORT, NativeTokens, Qwen4Adapter

def adapters(tokenizer, domain):
    tools = load_tools(domain)
    schemas = {t.name:t.openai_schema for t in get_environment(domain).get_tools()}
    selected = [schemas[t["function"]["name"]] for t in tools]
    return Qwen4Adapter(tokenizer, tools, selected), Qwen4Adapter(tokenizer, [], selected)

def main():
    index = json.loads((WEIGHTS/"model.safetensors.index.json").read_text())
    weights = index["weight_map"]
    sizes = {"embedding":0,"other":0}
    files = sorted(set(weights.values()))
    found = set()
    for f in files:
        path = WEIGHTS/f
        with path.open("rb") as fd:
            size = int.from_bytes(fd.read(8), "little")
            meta = json.loads(fd.read(size))
        meta.pop("__metadata__",None)
        assert path.stat().st_size == 8 + size + max(t["data_offsets"][1] for t in meta.values())
        for k,t in meta.items():
            assert weights[k] == f and k not in found
            found.add(k)
            a,b = t["data_offsets"]
            sizes["embedding" if ".ngram_embedding." in k else "other"] += b-a
    assert set(weights)==found and sum(sizes.values()) == index["metadata"]["total_size"]
    print("shards",len(files),"tensors",len(found),"bytes",sizes,flush=True)
    tokenizer = NativeTokens()
    tasks = load_tau2_tasks(42)
    result = dict(model=str(WEIGHTS),shards=len(files),tensors=len(found),sizes=sizes,
                  effective_effort=EFFORT, first_prompt_sha256={})
    for domain in ("airline","retail"):
        adapter, final = adapters(tokenizer,domain)
        for task in tasks:
            if task["domain"] != domain:
                continue
            msg = [dict(role="system",content=load_system_prompt(domain)),
                   dict(role="user",content=task["user_message"])]
            prompt = adapter.render_main_prompt(msg,enable_thinking=True)
            high = adapter.render_main_prompt(msg,enable_thinking=True,effort="high")
            assert prompt != high and tokenizer.decode(prompt).startswith("<|im_start|>system\nReasoning effort is set to xhigh.")
            assert prompt[-1]==248068
            result["first_prompt_sha256"][f"{domain}:{task['task_id']}"]=hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
        print(domain, "verified xhigh vs high", flush=True)
        try:
            adapter.render_main_prompt(msg,enable_thinking=True,effort="max")
        except ValueError as e:
            assert "unsupported reasoning_effort" in str(e)
        else:
            raise AssertionError("Recheck supported effort values")
        call = dict(name="get_user_details",arguments={"user_id":"000123"})
        xml = adapter.speculative_tool_message(call)
        assert adapter.parse_main_tool_call("internal</think>"+xml)==call
        assert adapter.parse_probe_tool_call(xml[len("<tool_call>\n<function"):])==call
        assert adapter.parse_main_tool_call(xml.replace("user_id","bad_arg")) is None
        def render(a,prefix):
            history = msg + [dict(role="assistant",content=prefix+xml),dict(role="tool",content="observation")]
            return a.render_main_prompt(history,enable_thinking=True)
        for a in (adapter,final):
            assert render(a,"internal</think>")==render(a,"")
            assert "<think></think>"+xml in tokenizer.decode(render(a,""))
    assert len(result["first_prompt_sha256"])==155
    result.update(xhigh_differs_from_high=155, max_rejected=True, xml_roundtrip=True)
    write_json(Path(__file__).with_name("effort_check.json"), result)
    print("OK: 155 xhigh initial prompts, native call round-trip and equal successor IDs",flush=True)

if __name__ == "__main__":
    main()
