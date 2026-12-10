"""On one server, alternate isolated and history-primed requests in ABBA order."""
import asyncio,hashlib,json,re,sys
from pathlib import Path
import aiohttp
from spork_core.vllm_client import VllmClient

here=Path(__file__).resolve().parent
async def main():
    url='http://127.0.0.1:'+sys.argv[1]
    client=VllmClient(base_url=url+'/v1',model='qwen35-a3b')
    target=(here.parent/'fixed-20-4.txt').read_text()
    prior=[(here/f'input{k}.txt').read_text() for k in range(1,4)]
    rows=[]
    async with aiohttp.ClientSession(trust_env=False,timeout=aiohttp.ClientTimeout(total=600)) as session:
        async def hits():
            async with session.get(url+'/metrics') as resp:
                resp.raise_for_status()
                return float(re.search(r'^vllm:prefix_cache_hits_total\{[^}]+\} ([\d.eE+-]+)',await resp.text(),re.M)[1])
        async def run(prompt,salt):
            body=client.request_body(prompt,max_tokens=8192,stop=['</tool_call>'])
            body.update(cache_salt=salt,return_token_ids=True)
            async with session.post(client.completions_url,json=body) as resp:
                resp.raise_for_status()
                return await resp.json()
        for i,history in enumerate((False,True,True,False)):
            salt=f'previous-turn-cache-{i}'
            if history:
                for prompt in prior: await run(prompt,salt)
            b=await hits()
            result=await run(target,salt)
            a=await hits()
            c=result['choices'][0]
            rows.append(dict(prior_turns=3 if history else 0,cache_hit_delta=a-b,text=c['text'],
                             token_ids=c['token_ids'],prompt_tokens=result['usage']['prompt_tokens']))
    (here/'comparison.json').write_text(json.dumps(dict(prompt_sha256=hashlib.sha256(target.encode()).hexdigest(),trials=rows),indent=2)+'\n')
asyncio.run(main())
