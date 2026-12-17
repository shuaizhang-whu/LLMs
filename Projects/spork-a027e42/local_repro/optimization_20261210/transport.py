import asyncio
import json
import re
import time
from pathlib import Path
import aiohttp

async def check_transport(work, port):
    import importlib.util
    spec=importlib.util.spec_from_file_location("local_gated_probe",work/"src/spork_core/gated_probe.py")
    gated=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gated)
    from spork_core.qwen import QwenToolCallAdapter
    from spork_core.tool_calls import args_exact_match
    from spork_core.vllm_client import VllmClient
    client=VllmClient(f"http://127.0.0.1:{port}/v1","qwen35-a3b",main_stop_token_ids=(248058,))
    adapter=QwenToolCallAdapter(None,[])
    cases={c["task"]:c for lane in ("01","67") for c in json.loads((work/"prefix_cases"/(lane+".json")).read_text())}
    trials=[r for lane in ("01","67") for r in json.loads((work/f"prefix_replay_{lane}.json").read_text())
            if r["kind"]=="original" and r["repeat"]==0]
    low=max((r for r in trials if r["confidence"]<.90),key=lambda r:r["usage"]["completion_tokens"])
    high=next(r for r in trials if r["used"])
    rows=[]
    async with aiohttp.ClientSession(trust_env=False) as session:
        async def counters():
            async with session.get(client.root_url+"/metrics") as response:
                data=await response.text()
            def metric(name):
                return sum(map(float,re.findall("^vllm:"+name+r"\{[^}]*\} ([\d.eE+-]+)",data,re.M)))
            return metric("generation_tokens_total"),metric("num_requests_running")+metric("num_requests_waiting")
        async def drain():
            prior=None
            steady=0
            for _ in range(50):
                total,running=await counters()
                steady=steady+1 if not running and total==prior else 0
                if steady>=5:
                    return total
                prior=total
                await asyncio.sleep(.2)
            raise RuntimeError("engine did not drain between fixed probe replays")
        for i,sample in enumerate((low,high)):
            case=cases[sample["task"]]
            for j,(kind,k,theta) in enumerate([("complete",5,0),("gate5",5,.9),("gate0",0,.9),
                                              ("gate0",0,.9),("gate5",5,.9),("complete",5,0)]):
                salt=f"spork-transport-20261210-{i}-{j}"
                warm=client.request_body(case["main_prefix"],max_tokens=1)
                async with session.post(client.completions_url,json={**warm,"cache_salt":salt}) as resp:
                    resp.raise_for_status()
                    await resp.read()
                before=await drain()
                class SaltedClient:
                    timeout_s=client.timeout_s
                    completions_url=client.completions_url
                    def request_body(self,*a,**kw):
                        return {**client.request_body(*a,**kw),"cache_salt":salt}
                never=asyncio.get_running_loop().create_future()
                try:
                    choice,wall=await gated.complete_probe(SaltedClient(),session,case["original"],
                         main_task=never,adapter=adapter,threshold=theta,max_tokens=160,
                         stop=list(adapter.probe_stop),logprobs=k,seed=42)
                finally:
                    never.cancel()
                after=await drain()
                confidence=adapter.span_confidence(adapter.extract_probe_logprobs(choice["logprobs"]),skip_first=True)
                parse=adapter.parse_probe_tool_call(choice["text"]) if not choice.get("early_stop") else None
                match=bool(parse and parse["name"]==case["call"]["name"] and args_exact_match(parse["arguments"],case["call"]["arguments"]))
                rows.append(dict(task=sample["task"],kind=kind,confidence=confidence,match=match,
                        accepted=bool(match and confidence is not None and confidence>=.9),wall_s=wall,
                        client_tokens=len(choice["logprobs"]["tokens"]),engine_generated=after-before,
                        early_stop=choice.get("early_stop")))
    (work/"transport.json").write_text(json.dumps(rows,indent=2)+"\n")
