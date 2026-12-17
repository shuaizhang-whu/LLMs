"""Three methods on one 8K Qwen3.5-35B-A3B n-gram service, using the Dec 11 protocol."""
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
from run_q35_tau2_paired import (ROOT, WEIGHTS, RENDERER, SPLIT, CONCLUDE,
    PaperJsonAdapter, VersionedTau2ToolExecutor, VllmClient, RetryTurnConfig,
    ActorGenerationError, archive_unfinished, check_versioned_branch, complete_record,
    digest, freeze_plan, get_environment, load_system_prompt, load_tau2_tasks, load_tools,
    now, read_completed, record_path, run_successor_task, run_timed_retry_turn,
    tau2_action_reward, write_json)

WORK = Path(__file__).resolve().parent
REFERENCE = WORK.parent / "q35_tau2_turnahead_4096_20261211/formal/manifest.json"
STAGES = ("smoke", "formal")
METHODS = ("serial", "spork", "turnahead")
PORT = 8068
SERVICE_CONTEXT = 40960
CONTEXT = 32768
SPEC = {"method":"ngram","num_speculative_tokens":20,"prompt_lookup_max":20,"prompt_lookup_min":2}


async def spec_metrics(session,client):
    async with session.get(client.root_url+"/metrics") as r:
        r.raise_for_status()
        lines=(await r.text()).splitlines()
    return {kind: int(sum(float(line.split()[1]) for line in lines
                 if line.startswith("vllm:spec_decode_num_"+kind+"_total{")))
            for kind in ("drafts","draft_tokens","accepted_tokens")}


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
    assert all(digest(p) == h for p,h in ref["model_config_sha256"].items())
    sources = []
    for path, expected in ref["code_sha256"].items():
        if path.startswith("results/"):
            continue
        if digest(ROOT/path) != expected:
            raise ValueError(f"Changed reference source: {path}")
        sources.append(ROOT/path)
    sources.extend(WORK / p for p in ("study.py", "env.sh", "serve.sh", "run.sh", "report.py", "release.py"))
    sources.extend(WORK / p for p in ("upstream.patch","prepare_overlay.py",
                   "overlay/vllm/v1/core/single_type_kv_cache_manager.py",
                   "overlay/vllm/v1/worker/mamba_utils.py","replay_step.py"))
    service = dict(ref["service"],port=PORT,speculative_config=SPEC,async_scheduling=False,
                   vllm_backport="https://github.com/vllm-project/vllm/commit/303916e93d66da301231c9aee80489951a5cd8f6",
                   gdn_restore="Local align fix: restore accepted GDN state before a non-draft step, see prepare_overlay.py",
                   hardware="2 x NVIDIA A40",generation_config="vllm",gpu_memory_utilization=.92)
    plans = {}
    for stage in STAGES:
        schedule = schedule_for(stage, ref)
        candidate = dict(ref, service=service, created_at=now().isoformat(), stage=stage, schedule=schedule,
            tasks=list(dict.fromkeys(r["group_id"] for r in schedule)),
            reference_manifest=str(REFERENCE), reference_sha256=digest(REFERENCE),
            code_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
            decode=dict(ref["decode"], actor_max_tokens=schedule[0]["actor_max_tokens"],
                        agent_context=CONTEXT, service_max_model_len=SERVICE_CONTEXT, timeout_s=1200,
                        serial_max_retries=0),
            methods={"serial":"Agent serial, no probes or successor, server ngram on", "spork": ref["methods"]["spork"],
                     "turnahead":ref["methods"]["turnahead"], "optimization":ref["methods"]["optimized"]},
            protocol=("Standard vLLM 0.19.1 + upstream MambaManager fix #39562. All methods use server n-gram prompt lookup 2..20, 20 draft tokens. "
                      "Synchronous scheduling is required for CPU ngram. 8K generation limit, 2s real-tool "
                      "floor, frozen policy, user message, Qwen3-4B JSON template, actor tokenizer and runtime "
                      "schema checks. Same optimized D1+D2 in SPORK and raw TurnAhead. Canonical agent in Serial. "
                      "155 tasks, two repeats, rotate all permutations and reverse on second pass. Keep all "
                      "sealed failures. Same service, no cache reset between arms."))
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


async def run(output, smoke, plan, tasks):
    from transformers import AutoTokenizer
    actor = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    renderer = AutoTokenizer.from_pretrained(RENDERER, local_files_only=True)
    client = VllmClient(f"http://127.0.0.1:{PORT}/v1", "qwen35-a3b", 1200)
    client.extra_body = {"include_stop_str_in_output":True}
    adapters = {}
    for domain in ("airline","retail"):
        tools = load_tools(domain)
        schemas = {tool.name: tool.openai_schema for tool in get_environment(domain).get_tools()}
        adapters[domain] = PaperJsonAdapter(actor, renderer, tools, [schemas[t["function"]["name"]] for t in tools])
    no_tools = PaperJsonAdapter(actor, renderer, [], [])
    schedule = plan["schedule"]
    if smoke:
        check_versioned_branch()
    async with aiohttp.ClientSession(trust_env=False, connector=aiohttp.TCPConnector(force_close=True)) as session:
        async with session.get(client.root_url + "/version") as response:
            response.raise_for_status()
            if (await response.json())["version"] != "0.19.1":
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
            adapter = adapters[tasks[key]["domain"]]
            messages = [{"role":"system","content":load_system_prompt(tasks[key]["domain"])},
                        {"role":"user","content":tasks[key]["user_message"]}]
            prompt = adapter.render_main_prompt(messages, enable_thinking=True)
            async with session.post(client.root_url + "/tokenize", json={"model":client.model,"prompt":prompt}) as response:
                response.raise_for_status()
                if (await response.json())["tokens"] != actor.encode(prompt, add_special_tokens=False):
                    raise ValueError("Local actor tokenizer disagrees with vLLM")
        if smoke:
            origin = await spec_metrics(session,client)
            print("Preflight ngram metrics",origin,flush=True)
            if not (output/"ngram_initial.json").is_file():
                write_json(output/"ngram_initial.json", origin)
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
            row = await run_item(session,client,adapters[item["domain"]],no_tools,task,item,get_environment(item["domain"]))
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
            if smoke:
                row["ngram_cumulative"] = await spec_metrics(session, client)
                print("After",item["method"],row["ngram_cumulative"],flush=True)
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
        totals = await spec_metrics(session,client)
        write_json(output/"ngram_cumulative.json",totals)
    if smoke:
        rows = [read_completed(record_path(output,i),i) for i in schedule]
        for r in rows:
            if r["errors"] or r["context_clipped"] or not any(t["baseline_has_tool_call"] for t in r["turns"]):
                raise RuntimeError(f"Smoke failure: {r['config']}")
            if r["method"] != "serial" and not any(t["spec_used"] for t in r["turns"]):
                raise RuntimeError(f"No correct tool prediction in {r['config']} smoke")
        if len({r["initial_prompt_sha256"] for r in rows}) != 1:
            raise ValueError("Smoke initial prompts differ")
        previous = json.loads((output/"ngram_initial.json").read_text())["accepted_tokens"]
        for row in rows:
            accepted = row["ngram_cumulative"]["accepted_tokens"]
            if accepted <= previous:
                raise RuntimeError(f"No ngram tokens accepted in preflight for {row['method']}")
            previous = accepted
        trace = next(r["prefetch"] for r in rows if r["method"]=="turnahead")
        if trace["mode"] != "raw" or not trace["pairs"]:
            raise RuntimeError("Missing TurnAhead trace")
        print("Preflight OK, verified accepted ngram tokens in each method. Adopted children:", trace["adopted"],flush=True)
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
