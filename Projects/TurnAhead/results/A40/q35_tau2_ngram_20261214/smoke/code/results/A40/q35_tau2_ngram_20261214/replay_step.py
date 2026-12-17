"""Compare an incremental generation with a fresh prefill of the identical prefix."""
import json, sys
from pathlib import Path
from urllib.request import Request, urlopen
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained("/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B",local_files_only=True)
t=json.loads(Path(sys.argv[1]).read_text())["failed_generation"]
prefix=t["prompt_token_ids"]
output=t["token_ids"]
print("decode agrees with text (excluding EOS)",tok.decode(output,skip_special_tokens=True).strip()==t["text"].strip())
def complete(ids,budget):
    data=dict(model="qwen35-a3b",prompt=ids,max_tokens=budget,temperature=0,seed=42,
              logprobs=3,return_token_ids=True,skip_special_tokens=False)
    req=Request("http://127.0.0.1:8068/v1/completions",data=json.dumps(data).encode(),headers={"Content-Type":"application/json"})
    with urlopen(req,timeout=80) as r:
        result=json.load(r)["choices"][0]
    return result
start=next(i for i in range(len(output)-30,len(output)) if tok.decode(output[:i]).endswith('1656367028'))
for n in (start-1,start,start+1):
    r=complete(prefix+output[:n],1)
    print("prefix end",tok.decode(output[n-6:n]), "stream",repr(tok.decode(output[n:n+1])),"fresh",repr(r['text']), r["logprobs"]["top_logprobs"][0])
r=complete(prefix+output[:start-24],46)
print("regenerate from before the tool JSON",r['text'])
assert r['text'].count('"arguments"') == 1
result = json.loads('{"name' + r["text"].split('</tool_call>')[0])
assert result == dict(name="get_product_details",arguments={"product_id":"1656367028"})
print("Step replay OK")
