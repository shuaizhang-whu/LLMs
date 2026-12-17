"""Quantify later probes after the author's Qwen prompt builder loses the CoT prefix."""
from collections import Counter
import json
from pathlib import Path
from statistics import median

work=Path(__file__).resolve().parent
out=Counter()
first_sizes=Counter()
times=[]
examples=[]
for phase in ("formal","reverse"):
    for f in (work.parent/"results"/phase).glob("*/*/d1_d2/*.json"):
        r=json.loads(f.read_bytes())
        for t in r["turns"]:
            text=t.get("baseline_text","")
            probes=t.get("probes",[])
            if not probes or not text.startswith("<think>"):
                continue
            first_sizes[(probes[0]["tokens_at_dispatch"],probes[0]["observed_prefix_len"])]+=1
            end=text.find("</think>")
            end=end+len("</think>") if end>=0 else None
            previous_definitely_flat=False
            for p in probes:
                index=p["retry_idx"]
                if index:
                    out["retry_total"]+=1
                # The first SSE chunk can be counted twice. Use a conservative margin;
                # the subset only uses turns with a recorded seven-character initial chunk.
                if probes[0]["observed_prefix_len"]!=7 or probes[0]["tokens_at_dispatch"]!=1:
                    continue
                definitely_flat=end is not None and p["observed_prefix_len"]-7>=end
                if index and definitely_flat:
                    out["retry_after_think"]+=1
                    out["after_think_used"]+=int(bool(t.get("spec_used") and p["dispatched"]))
                if definitely_flat and previous_definitely_flat:
                    out["same_fallback_prompt"]+=1
                    out["same_fallback_dispatched"]+=int(bool(p["dispatched"]))
                    out["same_fallback_used"]+=int(bool(t.get("spec_used") and p["dispatched"]))
                    times.append(p["probe_wall_s"])
                    if len(examples)<4:
                        examples.append([phase,r["domain"],r["task_id"],t["turn"],index,p["probe_wall_s"]])
                previous_definitely_flat=definitely_flat
data=dict(counts=out,first_chunk_patterns=first_sizes.most_common(12),
          flat_probe_seconds=sum(times),flat_median=median(times) if times else None,examples=examples)
(work/"prefix_audit.json").write_text(json.dumps(data,indent=2)+"\n")
print(data)
