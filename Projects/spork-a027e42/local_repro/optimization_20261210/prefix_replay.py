"""OFAT retry-prompt test with a fixed main prefill and per-trial isolated cache."""
import asyncio
import json
import re
import time
from pathlib import Path
import aiohttp
from spork_core.qwen import QwenToolCallAdapter
from spork_core.tool_calls import args_exact_match
from spork_core.vllm_client import VllmClient

async def replay(work, lane, port):
    cases=json.loads((work/"prefix_cases"/(lane+".json")).read_text())
    adapter=QwenToolCallAdapter(None,[])
    url=f"http://127.0.0.1:{port}"
    client=VllmClient(base_url=url+"/v1",model="qwen35-a3b",main_stop_token_ids=(248058,))
    rows=[]
    async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=120)) as session:
        async def hits():
            async with session.get(url+"/metrics") as response:
                response.raise_for_status()
                raw=await response.text()
                return sum(map(float,re.findall(r"^vllm:prefix_cache_hits_total\{[^}]*\} ([\d.eE+-]+)",raw,re.M)))
        async def request(body):
            async with session.post(client.completions_url,json=body) as response:
                response.raise_for_status()
                return await response.json()
        for i,c in enumerate(cases):
            for repeat in range(2):
                order=("original","corrected") if (i+repeat)%2==0 else ("corrected","original")
                for kind in order:
                    salt=f"spork-optimization-prefix-20261210-{lane}-{i}-{repeat}-{kind}"
                    main=client.request_body(c["main_prefix"],max_tokens=1)
                    main["cache_salt"]=salt
                    await request(main)
                    before=await hits()
                    body=client.request_body(c[kind],max_tokens=160,stop=list(adapter.probe_stop),logprobs=5)
                    body.update(cache_salt=salt,return_token_ids=True)
                    start=time.monotonic()
                    res=await request(body)
                    wall=time.monotonic()-start
                    after=await hits()
                    choice=res["choices"][0]
                    parsed=adapter.parse_probe_tool_call(choice["text"])
                    confidence=adapter.span_confidence(adapter.extract_probe_logprobs(choice.get("logprobs")),skip_first=True)
                    dispatch=bool(parsed and confidence is not None and confidence>=.90)
                    exact=bool(parsed and parsed["name"]==c["call"]["name"] and args_exact_match(parsed["arguments"],c["call"]["arguments"]))
                    rows.append(dict(task=c["task"],turn=c["turn"],repeat=repeat,kind=kind,parsed=parsed,
                        confidence=confidence,dispatch=dispatch,exact=exact,used=dispatch and exact,
                        wasted=dispatch and not exact,wall_s=wall,prefix_hits=after-before,
                        usage=res["usage"],token_ids=choice["token_ids"]))
    (work/("prefix_replay_"+lane+".json")).write_text(json.dumps(rows,indent=2)+"\n")
    print(f"Fixed-prefix diagnostic {lane}: {len(cases)} cases, {len(rows)} probes.",flush=True)
