"""Paired 2 s prompt diagnostic and fixed-prompt floor sweep, using the Dec 11 protocol."""
import argparse
import asyncio
import dataclasses
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import random
import time

import aiohttp
from run_q35_tau2_paired import (ROOT, WEIGHTS, RENDERER, PORT, SPLIT, CONCLUDE,
    PaperJsonAdapter, VersionedTau2ToolExecutor, VllmClient, RetryTurnConfig,
    ActorGenerationError, archive_unfinished, check_versioned_branch, complete_record,
    digest, freeze_plan, get_environment, load_system_prompt, load_tau2_tasks, load_tools,
    now, read_completed, record_path, run_successor_task, run_timed_retry_turn,
    tau2_action_reward, write_json)

WORK = Path(__file__).resolve().parent
REFERENCE = WORK.parent / "q35_tau2_turnahead_4096_20261211/formal/manifest.json"
CHECK = ("Before each decision, carefully check the relevant policy conditions, the user's "
         "constraints, and the evidence from previous tool results. Verify the planned action "
         "and its arguments against that evidence. Resolve any conflicts or missing prerequisites "
         "before acting. Keep the final reply concise.")
STAGES = ("smoke", "prompt", "formal")


def schedule_for(stage, original):
    # Retain the four positions and reverse order of the reference schedule.
    # Each task sees both methods and conditions in each repeat.
    names = ["spork", "turnahead", "spork_optimized", "turnahead_optimized"]
    if stage == "prompt":
        rng = random.Random(42)
        selected = set()
        for domain in ("airline", "retail"):
            keys = sorted({r["group_id"] for r in original
                           if r["domain"] == domain and r["split"] == "train"})
            selected.update(rng.sample(keys, 4))
    rows = []
    for row in original:
        slot = names.index(row["config"])
        method = "spork" if slot % 2 == 0 else "turnahead"
        if stage == "smoke" and (row["group_id"] != "retail:20" or row["repeat"] or slot >= 2):
            continue
        if stage == "prompt":
            if row["group_id"] not in selected or row["repeat"]:
                continue
            condition = "original" if slot < 2 else "check"
            floor = 2.0
        else:
            condition = "500ms" if slot < 2 else "1000ms"
            floor = .5 if slot < 2 else 1.0
        rows.append(dict(row, config=f"{method}_{condition}_optimized",
                         condition=condition, method=method, tool_floor_s=floor))
    keys = {(r["group_id"], r["repeat"], r["config"]) for r in rows}
    assert len(rows) == len(keys) == {"smoke": 2, "prompt": 32, "formal": 1240}[stage]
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
            if path.endswith("/serve.sh"):
                assert digest(WORK/"serve.sh") == expected
            continue
        if digest(ROOT/path) != expected:
            raise ValueError(f"Changed reference source: {path}")
        sources.append(ROOT/path)
    sources.extend(WORK / p for p in ("study.py", "env.sh", "serve.sh", "run.sh"))
    plans = {}
    for stage in STAGES:
        schedule = schedule_for(stage, ref["schedule"])
        candidate = dict(ref, created_at=now().isoformat(), stage=stage, schedule=schedule,
            tasks=list(dict.fromkeys(r["group_id"] for r in schedule)),
            reference_manifest=str(REFERENCE), reference_sha256=digest(REFERENCE),
            code_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources},
            decode=dict(ref["decode"], tool_floor_s=sorted({r["tool_floor_s"] for r in schedule})),
            prompt_append={"check": CHECK} if stage == "prompt" else {},
            methods={"spork": ref["methods"]["spork"], "turnahead": ref["methods"]["turnahead"],
                     "both": ref["methods"]["optimized"]},
            protocol=("Both methods use identical optimized D1+D2, actual tool schemas, fixed JSON template, "
                      "thinking enabled, plain completions, no effort field. No per-task reset or warmup. "
                      "Clock includes forced conclusion, validation, cancellation and cleanup. "
                      "Prompt diagnostic: 4 train tasks/domain, seed 42, original vs policy check at 2s, "
                      "one repeat, exploratory only. Formal: 155 frozen IDs x 2 repeats x 2 methods x "
                      "2 tool floors, original prompt, order reversed on repeat 2. Pair on task and repeat "
                      "within condition. Keep divergent trajectories. Report mean, author P95, errors, "
                      "ACTION full over all scheduled records and token/action matches. Bootstrap by task "
                      "within domain, keeping repeats together. No selection based on measured gains."))
        plans[stage] = freeze_plan(WORK/stage, candidate, ROOT, sources)
        print(f"Prepared {stage}: {len(schedule)} records", flush=True)
    return plans, tasks


async def run_item(session, client, adapter, no_tools, task, item, environment):
    prefetch = item["method"] == "turnahead"
    executor = VersionedTau2ToolExecutor(environment, floor_s=item["tool_floor_s"])
    policy = load_system_prompt(item["domain"])
    if item["condition"] == "check":
        policy += "\n\n" + CHECK
    messages = [{"role":"system","content":policy},
                {"role":"user","content":task["user_message"]}]
    cfg = RetryTurnConfig(launch_mode="original", probe_max_tokens=160, baseline_max_tokens=8192,
                          context_window_tokens=32768, stream_json_probe_gate=True)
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
    row["action_reward"] = tau2_action_reward(task["raw_task"], row["turns"])
    if row["action_reward"] is None:
        raise RuntimeError("Missing ACTION grade")
    return row


async def run(output, smoke, plan, tasks):
    from transformers import AutoTokenizer
    actor = AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True)
    renderer = AutoTokenizer.from_pretrained(RENDERER, local_files_only=True)
    client = VllmClient(f"http://127.0.0.1:{PORT}/v1", "qwen35-a3b", 900)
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
    if smoke:
        rows = [read_completed(record_path(output,i),i) for i in schedule]
        if any(r["errors"] or not any(t["spec_used"] for t in r["turns"]) for r in rows):
            raise RuntimeError("Smoke requires successful matched tool dispatch on both arms")
        if len({r["initial_prompt_sha256"] for r in rows}) != 1:
            raise ValueError("Smoke initial prompts differ")
        for row in rows:
            if row["config"].startswith("turnahead") and not any(
                    p.get("adopted") and p.get("child_launch_phase") == "before_parent_completion"
                    for p in row["prefetch"]["pairs"]):
                raise ValueError(f"No verified early child in {row['config']} precheck")
    write_json(output/"complete.json", dict(count=len(schedule), completed_at=now().isoformat()))
    print(f"Completed {len(schedule)} records at {now().isoformat()}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    with (ROOT/"results"/f"controller_online_{PORT}.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plans, tasks = prepare()
        if args.run:
            for stage, plan in plans.items():
                print(f"Starting {stage} at {now().isoformat()}", flush=True)
                asyncio.run(run(WORK/stage, stage == "smoke", plan, tasks))


if __name__ == "__main__":
    main()
