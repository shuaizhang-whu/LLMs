"""Run the unchanged author CLI on the registered ordered task subset."""
import json
import sys
import datetime
import urllib.request
from pathlib import Path

work = Path(__file__).resolve().parent
root = work.parents[1]
stage, lane, arm, port = sys.argv[1:5]
valid = {"serial","ref","read","stream","both","cap2"}
assert lane in ("01","67") and arm in valid and stage in ("smoke","pilot","full1","full2")
source = root if arm in ("serial","ref","cap2") else work/"src"
sys.path.insert(0, str(source))
import spork_unified_eval as author
assert Path(author.__file__).resolve().parent == source
original_load = author.load_tau2_tasks
frozen = json.loads((work.parent/"plan.json").read_text())["tasks"]
job = json.loads(Path(sys.argv[5]).read_text()) if len(sys.argv)>5 else None
logical_lane = job["logical_lane"] if job else lane
result_lane = job["result_lane"] if job else lane
ids = json.loads((work/"ids.json").read_text())[logical_lane]
wanted = ["retail:11"] if stage=="smoke" else ids["pilot" if stage=="pilot" else "full"]
if job:
    assert (stage,lane,arm,port)==(job["stage"],"67",job["arm"],"8067")
    assert job["physical_lane"]=="67" and job["port"]==8067
    scheduled = set(job["ids"])
    assert job["ids"] == [k for k in wanted if k in scheduled] and scheduled
    wanted = job["ids"]
def load_subset(seed):
    tasks = original_load(seed)
    lookup = {f"{t['domain']}:{t['task_id']}":t for t in tasks}
    assert list(lookup) == frozen and len(frozen)==155 and seed==42
    return [lookup[key] for key in wanted]
author.load_tau2_tasks = load_subset
destination = work/"runs"/stage/result_lane/arm
args = ["--benchmark","tau2","--model-url",f"http://127.0.0.1:{port}/v1","--model-name","qwen35-a3b",
        "--tokenizer-path","/data/zhangs/LLMs/Models/Qwen3-4B","--configs","baseline" if arm=="serial" else "d1_d2",
        "--enable-thinking","--n","155","--seed","42","--tau2-floor","2","--max-turns","8","--max-tokens","32768",
        "--d2-max-retries","2" if arm=="cap2" else "5","--d2-confidence-threshold","0.90","--d2-retry-token-step","50",
        "--d2-probe-max-tokens","160","--warmup-requests","0","--server-tag",f"A40-{lane}-vllm0191-plain",
        "--server-tp","2","--server-max-model-len","40960","--server-max-num-batched-tokens","4096",
        "--server-parser-mode","client JSON","--results-root",str(destination)]
if arm in ("read","both"):
    args.append("--tau2-versioned-reads")
if arm in ("stream","both"):
    args.append("--d2-stream-gate")
destination.mkdir(parents=True)
(destination/"manifest.json").write_text(json.dumps(dict(source=str(source),stage=stage,lane=lane,arm=arm,
        ids=wanted,argv=args,logical_lane=logical_lane,physical_lane=lane,result_lane=result_lane),indent=2)+"\n")
def service_metrics():
    names = {"vllm:generation_tokens_total", "vllm:prompt_tokens_total", "vllm:prefix_cache_hits_total",
             "vllm:prefix_cache_queries_total","vllm:request_success_total", "vllm:num_preemptions_total"}
    counters = {}
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics",timeout=10) as response:
        for line in response.read().decode().splitlines():
            if line.startswith("#") or line.split("{",1)[0] not in names:
                continue
            key, value = line.rsplit(" ",1)
            counters[key]=float(value)
    return {"time":datetime.datetime.now().astimezone().isoformat(timespec="seconds"),"counters":counters}

if stage == "smoke" and ((lane,arm) in (("01","serial"),("67","both"))):
    import asyncio
    from prefix_replay import replay
    try:
        asyncio.run(replay(work,lane,port))
    except Exception as exc:
        (work/f"prefix_diagnostic_{lane}.error").write_text(repr(exc)+"\n")
        print(f"Isolated prefix diagnostic {lane} needs attention: {exc}",flush=True)
(destination/"service_before.json").write_text(json.dumps(service_metrics(),indent=2)+"\n")
sys.argv = [str(source/"spork_unified_eval.py"),*args]
author.main()
(destination/"service_after.json").write_text(json.dumps(service_metrics(),indent=2)+"\n")
records = [json.loads(f.read_text()) for f in destination.glob("tau2_*/*/*.json")]
assert sorted(f"{r['domain']}:{r['task_id']}" for r in records) == sorted(wanted)
for r in records:
    for t in r["turns"]:
        assert not t.get("error"), (r["task_id"],t.get("error"))
        assert all(not p.get("probe_error") for p in t.get("probes",[])), (r["task_id"], "probe error",t.get("probes"))
        if arm=="cap2":
            assert len(t.get("probes",[]))<=2
        if t.get("spec_used"):
            assert t["hit_args_exact"] and t["gate_match"]
        for p in t.get("probes",[]):
            if p.get("dispatched"):
                assert p["probe_parse_ok"] and p["confidence"]>=.90
    assert r.get("tau2_success") is not None, r["task_id"]
if stage=="smoke":
    assert any(t.get("baseline_has_tool_call") for t in records[0]["turns"])
    if arm!="serial":
        assert any(t.get("spec_used") and (t.get("real_overlap_ms") or 0)>0 for t in records[0]["turns"])
if (stage,lane,arm)==("pilot","67","ref"):
    import asyncio
    from transport import check_transport
    try:
        asyncio.run(check_transport(work,port))
    except Exception as exc:
        (work/"transport.error").write_text(repr(exc)+"\n")
        print(f"Isolated transport diagnostic needs attention: {exc}",flush=True)
(destination/"verified.ok").write_text(str(len(records))+"\n")
