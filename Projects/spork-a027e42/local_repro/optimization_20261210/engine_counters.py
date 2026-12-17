"""Aggregate measured vLLM request and token counters for each timed arm only."""
from collections import Counter
import json
import sys
from pathlib import Path
work=Path(__file__).resolve().parent
summaries={}
for stage in sys.argv[1:]:
    for manifest in (work/"runs"/stage).glob("*/*/manifest.json"):
        dest=manifest.parent
        if not (dest/"verified.ok").exists():
            continue
        arm=dest.name
        summary=summaries.setdefault(arm,Counter())
        summary["n"]+=len(json.loads(manifest.read_text())["ids"])
        before,after=[json.loads((dest/("service_"+label+".json")).read_text())["counters"] for label in ("before","after")]
        for k in after:
            diff=after[k]-before.get(k,0)
            if not k.startswith("vllm:request_success_total"):
                summary[k.split("{")[0].removeprefix("vllm:")]+=diff
            else:
                reason=k.split('finished_reason="')[1].split('"')[0]
                summary["requests_"+reason]+=diff
for s in summaries.values():
    s["generated_per_task"]=s["generation_tokens_total"]/s["n"]
    s["prefix_hit_fraction"]=s["prefix_cache_hits_total"]/s["prefix_cache_queries_total"]
    s["prompt_per_task"]=s["prompt_tokens_total"]/s["n"]
(work/("engine_"+"_".join(sys.argv[1:])+".json")).write_text(json.dumps(summaries,indent=2)+"\n")
