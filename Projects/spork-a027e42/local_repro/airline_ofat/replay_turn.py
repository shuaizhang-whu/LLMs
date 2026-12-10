"""Replay a fixed, historically divergent request twice after the timed trials."""
import hashlib
import json
import re
from pathlib import Path

import aiohttp
from spork_core.qwen import QwenToolCallAdapter
from spork_core.vllm_client import VllmClient

async def replay(lane, url, output):
    here = Path(__file__).resolve().parent
    case = '20-4' if lane == '45' else '15-3'
    prompt = (here/f'fixed-{case}.txt').read_text()
    digest = hashlib.sha256(prompt.encode()).hexdigest()
    assert {digest} == set(json.loads((here/'input_hashes.json').read_text())[case].values())
    client = VllmClient(base_url=url, model='qwen35-a3b', timeout_s=600)
    client.main_stop_token_ids = (248058,)
    rows=[]
    cache_pairs=[]
    async with aiohttp.ClientSession(trust_env=False) as session:
        for _ in range(2):
            answer = await client.stream(session, prompt, max_tokens=8192, seed=42,
                                         stop=list(QwenToolCallAdapter.main_stop))
            rows.append(dict(text=answer['text'],wall_s=answer['wall_s']))
        async def cached_tokens():
            async with session.get(client.root_url+'/metrics') as response:
                response.raise_for_status()
                m=re.search(r'^vllm:prefix_cache_hits_total\{[^}]+\} ([\d.eE+-]+)',await response.text(),re.M)
                return float(m[1])
        for index in range(2):
            # A new salt isolates only the prefix cache. Both requests in a pair
            # use identical model input token IDs and identical greedy settings.
            body=client.request_body(prompt, max_tokens=8192, stop=list(QwenToolCallAdapter.main_stop))
            body.update(cache_salt=f'airline-fixed-{case}-pair-{index}', return_token_ids=True)
            for state in ('cold','warm'):
                before=await cached_tokens()
                async with session.post(client.completions_url,json=body,timeout=aiohttp.ClientTimeout(total=600)) as response:
                    response.raise_for_status()
                    result=await response.json()
                after=await cached_tokens()
                choice=result['choices'][0]
                cache_pairs.append(dict(pair=index,state=state,text=choice['text'],token_ids=choice['token_ids'],
                                        prompt_tokens=result['usage']['prompt_tokens'],cache_counter_delta=after-before))
    (output/'fixed_replay.json').write_text(json.dumps(dict(case=case,prompt_sha256=digest,results=rows,
                                                           cache_pairs=cache_pairs),indent=2)+'\n')
