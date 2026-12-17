"""Qwen4-35B-A3B xhigh: canonical tool history for serial, SPORK and raw TurnAhead on the frozen 155 tasks."""
import argparse
import asyncio
import dataclasses
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
from itertools import permutations
import time

import aiohttp
from run_q35_tau2_paired import (ROOT, PORT, SPLIT, CONCLUDE,
    VersionedTau2ToolExecutor, VllmClient, RetryTurnConfig,
    ActorGenerationError, archive_unfinished, check_versioned_branch, complete_record,
    digest, freeze_plan, get_environment, load_system_prompt, load_tau2_tasks, load_tools,
    now, read_completed, record_path, run_timed_retry_turn,
    tau2_action_reward, write_json)

from q4_successor import run_successor_task

from q4_adapter import NativeTokens, WEIGHTS, EFFORT
from audit import adapters as make_adapters

WORK = Path(__file__).resolve().parent
REFERENCE = WORK.parent / "q35_tau2_turnahead_4096_20261211/formal/manifest.json"
STAGES = ("smoke", "formal")
METHODS = ("serial", "spork", "turnahead")
CONTEXT = 32768
SERVICE_CONTEXT = 40960
AUDIT = json.loads((WORK/"effort_check.json").read_text())


def schedule_for(stage, ref):
    base = {r["group_id"]:r for r in ref["schedule"] if not r["repeat"] and r["config"]=="spork_optimized"}
    keys = ref["tasks"]
    if stage == "smoke":
        keys = ["retail:20"]
    orders = list(permutations(METHODS))
    rows = []
    for i,k in enumerate(keys):
        for method in orders[i % len(orders)]:
            rows.append(dict(base[k], config=method, method=method, condition=stage, tool_floor_s=2.,
                             actor_max_tokens=8192))
    if stage != "smoke":
        rows += [dict(r,repeat=1) for r in reversed(rows)]
    assert len(rows) == len({(r["group_id"],r["repeat"],r["config"]) for r in rows}) == {
        "smoke":3, "formal":930}[stage]
    return rows


def prepare():
    ref = json.loads(REFERENCE.read_text())
    tasks = {f"{t['domain']}:{t['task_id']}": t for t in load_tau2_tasks(42)}
    assert list(tasks) == ref["tasks"] and len(tasks) == 155
    assert digest(SPLIT) == ref["split_sha256"]
    assert all(digest(ROOT/"tau2-bench"/p) == h for p,h in ref["data_sha256"].items())
    assert AUDIT["effective_effort"]==EFFORT and set(AUDIT["first_prompt_sha256"])==set(tasks)
    assert AUDIT["max_rejected"] and AUDIT["xhigh_differs_from_high"]==155
    weights_config = {str(WEIGHTS/p):digest(WEIGHTS/p) for p in ("config.json","tokenizer_config.json",
        "tokenization_qwen4.py","encoding_qwen4.py","generation_config.json","model.safetensors.index.json","tiktoken.model")}
    service = dict(ref["service"], version="0.35.0rc1.dev933+gf0bbc81ec", engine_commit="f0bbc81eca236b8fe9b7218f1a76b0d117cf530b",
                   indexer_kv_dtype="bf16", kv_cache_dtype="bfloat16", engram_config={"cpu_offload":True,"dp_shared_memory":False},
                   generation_config="vllm", language_model_only=True, gpu_memory_utilization=.92, hardware="A40")
    service.pop("mamba_cache_mode")
    service.update(speculative_config=None, port=PORT, devices=[6,7], tp=2, hardware="2 x NVIDIA A40")
    service["compilation_config"]={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY"}
    prior_path=WORK.parent / 'q4_tau2_xhigh_no_ngram_20261215/formal/manifest.json'
    prior=json.loads(prior_path.read_text())
    check=json.loads((WORK/'history_check.json').read_text())
    assert check['stats']['new_equal']==73 and check['stats']['fixed']==37
    assert check['previous_manifest']==digest(prior_path)
    assert check['adapter']==digest(WORK/'q4_adapter.py')
    assert service==prior['service'] and weights_config==prior['model_config_sha256']
    prior_path=WORK.parent/'q4_tau2_xhigh_canonical_20261215/formal/manifest.json'
    prior=json.loads(prior_path.read_text())
    assert service==prior['service'] and prior['service']['speculative_config'] is None
    for name in ['q4_adapter.py','q4_successor.py','effort_check.json','gpu_env.sh','env.sh']:
        rel=str((prior_path.parents[1]/name).relative_to(ROOT))
        assert digest(WORK/name)==prior['code_sha256'][rel],name
    service["speculative_config"]=dict(method="ngram",num_speculative_tokens=20,
                                       prompt_lookup_max=20,prompt_lookup_min=2)
    sources = []
    for path, expected in ref["code_sha256"].items():
        if path.startswith("results/"):
            continue
        if digest(ROOT/path) != expected:
            raise ValueError(f"Changed reference source: {path}")
        sources.append(ROOT/path)
    sources.extend(WORK / p for p in ("study.py", "env.sh", "serve.sh", "gpu_env.sh", "run.sh", "q4_adapter.py", "audit.py", "effort_check.json", "report.py", "release.py", "engine.json",
            "q4_successor.py", "replay_history.py", "history_check.json"))
    plans = {}
    for stage in STAGES:
        schedule = schedule_for(stage, ref)
        if stage == "formal":
            previous = prior
            assert schedule == previous["schedule"] and ref["tasks"] == previous["tasks"]
        candidate = dict(ref, model=str(WEIGHTS), renderer=str(WEIGHTS), model_config_sha256=weights_config,
            service=service, created_at=now().isoformat(), stage=stage, schedule=schedule,
            tasks=list(dict.fromkeys(r["group_id"] for r in schedule)),
            reference_manifest=str(REFERENCE), reference_sha256=digest(REFERENCE),
            code_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
            decode=dict(ref["decode"], actor_max_tokens=schedule[0]["actor_max_tokens"],
                        agent_context=CONTEXT, service_max_model_len=SERVICE_CONTEXT, timeout_s=1200,
                        requested_effort="maximum", reasoning_effort_effective=EFFORT, preserve_thinking=False,
                        serial_max_retries=0),
            methods={"serial":"Canonical only, no probes or successor", "spork": ref["methods"]["spork"],
                     "turnahead":ref["methods"]["turnahead"], "optimization":ref["methods"]["optimized"]},
            previous_q4_manifest=str(prior_path), previous_q4_sha256=digest(prior_path),
            diagnostic_replay=None,
            history_policy="fixed-user tau2 only: empty content in tool history, XML keys in runtime schema order",
            cot_tokens="count original IDs strictly before </think>, or null if absent",
            protocol=("Raw vLLM completions. Qwen4 native segmented prompts at xhigh. "
                      "All arms use ngram 20 tokens, lookup 2 through 20. No MTP. CPU-offloaded n-gram embeddings are model weights. "
                      "Same policy, fixed user task, tools and 2s tool latency floor. Preserve actual actor output in turn logs. "
                      "Condition only on ordered XML and observation for completed tool turns. Use strict schema "
                      "validation and native XML confidence gate for both accelerated arms. Same original retry "
                      "timing and same exact successor checks. 155 frozen tasks twice. Three methods rotated "
                      "and reversed on repeat 2, no per-task cache reset. Keep sealed failures."))
        for key in ("decode","methods","data_sha256","split_sha256"):
            assert candidate[key]==prior[key],key
        plans[stage] = freeze_plan(WORK/stage, candidate, ROOT, sources)
        print(f"Prepared {stage}: {len(schedule)} records", flush=True)
    return plans, tasks


async def run_item(session, client, adapter, no_tools, task, item, environment):
    prefetch = item["method"] == "turnahead"
    executor = VersionedTau2ToolExecutor(environment, floor_s=item["tool_floor_s"])
    policy = load_system_prompt(item["domain"])
    messages = [{"role":"system","content":policy},
                {"role":"user","content":task["user_message"]}]
    serial = item["method"] == "serial"
    cfg = RetryTurnConfig(launch_mode="off" if serial else "original", max_retries=0 if serial else 5,
                          probe_max_tokens=160, baseline_max_tokens=item["actor_max_tokens"],
                          context_window_tokens=CONTEXT, stream_json_probe_gate=not serial)
    prompt_ids = adapter.tokenizer.encode(adapter.render_main_prompt(messages, enable_thinking=True),
                                          add_special_tokens=False)
    row = dict(item, turns=[], errors=[], prefetch={}, started_at=now().isoformat(),
               initial_prompt_sha256=hashlib.sha256(json.dumps(prompt_ids).encode()).hexdigest())
    if row["initial_prompt_sha256"] != AUDIT["first_prompt_sha256"][item["group_id"]]:
        raise RuntimeError("Prompt differs from the audited xhigh input")
    started = time.perf_counter()
    try:
        if prefetch:
            await run_successor_task(session, client, adapter, messages, executor, lambda *_: cfg,
                                     mode="raw", max_turns=8, on_turn=row["turns"].append,
                                     trace=row["prefetch"], recover_child_failure=True)
        else:
            for turn in range(1, 9):
                entry = await run_timed_retry_turn(session, client, adapter, messages, executor, turn, cfg)
                row["turns"].append(entry)
                if not entry["baseline_has_tool_call"]:
                    break
        if len(row["turns"]) == 8 and row["turns"][-1]["baseline_has_tool_call"]:
            messages.append({"role":"user","content":CONCLUDE})
            terminal = await run_timed_retry_turn(session, client, no_tools, messages, executor, 9,
                                                  dataclasses.replace(cfg, launch_mode="off", max_retries=0))
            terminal["mode"] = "forced_conclusion"
            row["turns"].append(terminal)
        row["errors"].extend(row["prefetch"].get("errors", []))
    except ActorGenerationError as exc:
        row["errors"].append(str(exc))
        row["failed_generation"] = getattr(exc, "partial_generation", None)
    row["wall_s"] = time.perf_counter() - started
    row["completed_at"] = now().isoformat()
    row["messages"] = messages
    if row["turns"] and not row["turns"][-1]["baseline_has_tool_call"]:
        row["messages"] = messages + [{"role":"assistant","content":row["turns"][-1]["baseline_text"]}]
    row["action_reward"] = tau2_action_reward(task["raw_task"], row["turns"])
    if row["action_reward"] is None:
        raise RuntimeError("Missing ACTION grade")
    return row


async def counters(session,client):
    async with session.get(client.root_url + "/metrics") as response:
        response.raise_for_status()
        lines=(await response.text()).splitlines()
    return {key:sum(float(line.split()[-1]) for line in lines if
                 line.startswith("vllm:spec_decode_num_"+key+"_total{"))
            for key in ("drafts","draft_tokens","accepted_tokens")}

async def run(output, smoke, plan, tasks):
    actor = NativeTokens()
    client = VllmClient(f"http://127.0.0.1:{PORT}/v1", "qwen4-35b-a3b", 1200)
    client.extra_body = {"include_stop_str_in_output":True, "skip_special_tokens":False,
                         "stop_token_ids":[248046,248044]}
    adapters = {d:make_adapters(actor,d) for d in ("airline","retail")}
    prompt_ids_prefix = actor.encode("<|im_start|>system\n") + actor.encode("Reasoning effort is set to xhigh.")
    schedule = plan["schedule"]
    if smoke:
        check_versioned_branch()
    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(force_close=True)) as session:
        async with session.get(client.root_url + "/version") as response:
            response.raise_for_status()
            if (await response.json())["version"] != plan["service"]["version"]:
                raise ValueError("Unexpected serving version")
        async with session.get(client.models_url) as response:
            response.raise_for_status()
            models = (await response.json())["data"]
            if models[0]["max_model_len"] != SERVICE_CONTEXT:
                raise ValueError("Unexpected model context")
            if [(m["id"], m["root"]) for m in models] != [(client.model, str(WEIGHTS))]:
                raise ValueError(f"Unexpected served model: {models}")
        if smoke:
            key = schedule[0]["group_id"]
            adapter = adapters[tasks[key]["domain"]][0]
            messages = [{"role":"system","content":load_system_prompt(tasks[key]["domain"])},
                        {"role":"user","content":tasks[key]["user_message"]}]
            # Native chat segments are encoded once by the evaluator, then submitted as token IDs.
            # Confirm the service decodes those IDs the same way, without a second generation.
            prompt = adapter.render_main_prompt(messages, enable_thinking=True)
            if "Reasoning effort is set to xhigh." not in actor.decode(prompt):
                raise ValueError("xhigh instruction missing")
            async with session.post(client.root_url + "/detokenize", json={"model":client.model,"tokens":prompt}) as response:
                response.raise_for_status()
                if (await response.json())["prompt"] != actor.decode(prompt):
                    raise ValueError("Actor and service disagree on native prompt decoding")
        initial=await counters(session,client)
        smoke_counts={}
        prev=initial
        started = time.perf_counter()
        newly_completed = 0
        for pos, item in enumerate(schedule, start=1):
            path = record_path(output,item)
            completed = read_completed(path, item)
            if completed is not None:
                if any(completed[k] != item[k] for k in ("condition","method","tool_floor_s")):
                    raise ValueError(f"Different condition: {path}")
                continue
            archive_unfinished(path)
            print(f"{now():%F %T} {pos}/{len(schedule)} {item['group_id']} r{item['repeat']+1} {item['config']}", flush=True)
            task = tasks[item["group_id"]]
            row = await run_item(session,client,*adapters[item["domain"]],task,item,get_environment(item["domain"]))
            probes = [probe for turn in row["turns"] for probe in turn.get("probes",[])]
            probe_errors = [probe["probe_error"] for probe in probes if probe.get("probe_error")]
            if probe_errors:
                raise RuntimeError(f"Probe transport or protocol failure: {probe_errors[0]}")
            if any(t["spec_used"] and t["spec_wall_s"] + 0.001 < item["tool_floor_s"]
                   for t in row["turns"]):
                raise RuntimeError("Observed tool duration below configured floor")
            if item["method"]=="serial" and (probes or row["prefetch"] or any(
                    t["spec_used"] or t["spec_wasted"] for t in row["turns"])):
                raise RuntimeError("Speculation detected in baseline")
            requests = list(row["turns"])
            if row.get("failed_generation"):
                requests.append(row["failed_generation"])
            row["context_clipped"] = any(t["generation_settings"]["max_tokens"] != item["actor_max_tokens"]
                                         for t in requests)
            if not row["errors"] and any(t["prompt_token_ids"][:len(prompt_ids_prefix)] != prompt_ids_prefix
                for t in row["turns"]):
                raise ValueError("Unexpected effort header in a main or adopted turn")
            # Count actual generated token IDs after the task timer stops, without re-encoding.
            for turn in row["turns"]:
                ids=turn["main_token_ids"]
                turn["pre_call_or_total_reencoded"]=turn["cot_tokens"]
                turn["cot_tokens"]=ids.index(248069) if 248069 in ids else None
            if smoke:
                now_counts=await counters(session,client)
                smoke_counts[item['method']]={k:now_counts[k]-prev[k] for k in prev}
                prev=now_counts
                print("Smoke speculation",item['method'],smoke_counts[item['method']],flush=True)
            complete_record(path, row)
            trace = row["prefetch"]
            newly_completed += 1
            left = (len(schedule)-pos)*(time.perf_counter()-started)/newly_completed
            eta = now()+datetime.timedelta(seconds=left)
            progress = dict(done=pos,total=len(schedule),group_id=item["group_id"],arm=item["config"],
                            wall_s=round(row["wall_s"],3),adopted=trace.get("adopted",0),errors=row["errors"],
                            timestamp=now().isoformat(),eta=eta.isoformat(timespec="seconds"))
            write_json(output/"progress.json",progress)
            print(json.dumps(progress,ensure_ascii=False),flush=True)
        final=await counters(session,client)
        delta={k:final[k]-initial[k] for k in initial}
        if newly_completed:
            write_json(output/f"ngram_{time.time_ns()}.json",dict(completed=newly_completed,initial=initial,final=final,delta=delta,smoke_counts=smoke_counts))
            if not (delta["draft_tokens"] >= delta["accepted_tokens"] > 0):
                raise RuntimeError(f"Missing ngram speculation counters {delta}")
            if smoke and any(v["accepted_tokens"]<=0 for v in smoke_counts.values()):
                raise RuntimeError(f"Check per-method counters {smoke_counts}")
    if smoke:
        rows = [read_completed(record_path(output,i),i) for i in schedule]
        for r in rows:
            if r["errors"] or r["context_clipped"] or not any(t["baseline_has_tool_call"] for t in r["turns"]):
                raise RuntimeError(f"Smoke failure: {r['config']}")
            if r["method"] != "serial" and not any(t["spec_used"] for t in r["turns"]):
                raise RuntimeError(f"No correct tool prediction in {r['config']} smoke")
        if len({r["initial_prompt_sha256"] for r in rows}) != 1:
            raise ValueError("Smoke initial prompts differ")
        trace = next(r["prefetch"] for r in rows if r["method"]=="turnahead")
        if trace["mode"]!="raw" or not trace["pairs"]:
            raise RuntimeError("Missing TurnAhead trace")
        for p in trace["pairs"]:
            if p.get("adopted") and p.get("child_launch_phase") != "before_parent_completion":
                raise RuntimeError("Unexpected adoption in smoke")
        print("Preflight OK. Early children adopted:",trace["adopted"],flush=True)
    write_json(output/"complete.json", dict(count=len(schedule), completed_at=now().isoformat()))
    print(f"Completed {len(schedule)} records at {now().isoformat()}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    plans, tasks = prepare()
    if args.run:
        with (ROOT/"results"/f"controller_online_{PORT}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            for stage, plan in plans.items():
                print(f"Starting {stage} at {now().isoformat()}", flush=True)
                asyncio.run(run(WORK/stage, stage == "smoke", plan, tasks))


if __name__ == "__main__":
    main()
