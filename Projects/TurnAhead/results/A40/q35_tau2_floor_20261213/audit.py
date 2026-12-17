"""Verify input controls and estimate opportunities on the immutable 2 s comparison."""
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from transformers import AutoTokenizer
from run_q35_tau2_paired import (WEIGHTS, RENDERER, ROOT, load_tau2_tasks, load_system_prompt,
                                load_tools, read_completed, record_path, write_json)

work = Path(__file__).resolve().parent
old = work.parent / "q35_tau2_turnahead_4096_20261211/formal"
manifest = json.loads((old / "manifest.json").read_bytes())
actor = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
renderer = AutoTokenizer.from_pretrained(RENDERER, local_files_only=True)
tasks = load_tau2_tasks(42)
checks = {}
for domain in ("airline", "retail"):
    task = next(t for t in tasks if t["domain"] == domain)
    key = f"{domain}:{task['task_id']}"
    item = next(i for i in manifest["schedule"] if i["group_id"] == key and i["config"] == "spork_optimized")
    record = read_completed(record_path(old, item), item)
    messages = [{"role": "system", "content": load_system_prompt(domain)},
                {"role": "user", "content": task["user_message"]}]
    for name, tokenizer in [("benchmark", renderer), ("native", actor)]:
        def encode(**kwargs):
            text = tokenizer.apply_chat_template(messages, tools=load_tools(domain), tokenize=False,
                                                 add_generation_prompt=True, **kwargs)
            return actor.encode(text, add_special_tokens=False)
        tokens = encode(enable_thinking=True)
        checks[key + "/" + name] = dict(
            input_tokens=len(tokens),
            max_equals_on=tokens == encode(enable_thinking=True, reasoning_effort="max"),
            high_equals_on=tokens == encode(enable_thinking=True, reasoning_effort="high"),
            off_differs=tokens != encode(enable_thinking=False),
            sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())
        if name == "benchmark":
            assert tokens == record["turns"][0]["prompt_token_ids"]
    print(key, checks[key + "/benchmark"], flush=True)
write_json(work/"template_check.json", checks)
print("TEMPLATE_CHECK_COMPLETE", flush=True)

rows = {}
for item in manifest["schedule"]:
    if item["config"].endswith("_optimized"):
        row = read_completed(record_path(old, item), item)
        rows.setdefault((item["group_id"], item["repeat"]), {})[item["config"]] = row
pairs = [(g["spork_optimized"], g["turnahead_optimized"]) for g in rows.values()
         if not any(v["errors"] for v in g.values())]
assert len(pairs) == 297
result = {"paired": len(pairs), "service": manifest["service"],
          "exact_actor_tokens": sum([t["main_token_ids"] for t in a["turns"]] ==
                                    [t["main_token_ids"] for t in b["turns"]] for a,b in pairs),
          "scope": "Fixed SPORK trace. Gross overlapping seconds divided by original 2s wall, without competition, admission or validation costs. Not a speedup estimate."}
for floor in [2.0, 1.0, 0.5]:
    values, residuals = [], []
    for a,b in pairs:
        turns = a["turns"]
        seconds = 0.0
        for index in range(0, min(len(turns)-1, 7), 2):
            t = turns[index]
            if not t["spec_used"]:
                continue
            real = t["real_tool_wall_s"]
            extra = max(2, real) - max(floor, real)
            remaining = (t["main_end_ms"] - t["spec_end_ms"])/1000 + extra
            residuals.append(remaining)
            seconds += min(max(0.0, remaining), turns[index+1]["turn_end_ms"]/1000)
        values.append(seconds)
    result[str(floor)] = dict(n_parents=len(residuals), positive_parents=sum(s>0 for s in residuals),
                              median_remaining_s=median(residuals), mean_overlap_s=mean(values),
                              n_episodes_with_opportunity=sum(v>0 for v in values),
                              fraction_of_2s_wall=sum(values)/sum(a["wall_s"] for a,b in pairs))
print(result)
write_json(work/"reference_windows.json", result)
