"""Paired TurnAhead and D1+D2 evaluation on the same plain vLLM service."""
import argparse
import asyncio
import dataclasses
import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from spork_core.benchmarks.tau2 import get_environment, load_system_prompt, load_tools
from spork_core.evaluation_artifacts import (archive_unfinished, complete_record, digest, freeze_plan,
                                            read_completed, record_path, write_json)
from spork_core.executors import Tau2ToolExecutor, VersionedTau2ToolExecutor
from spork_core.qwen import render_prompt
from spork_core.qwen35_json import JsonQwen35Adapter
from spork_core.successor_task import run_successor_task
from spork_core.timed_retry import ActorGenerationError, run_timed_retry_turn
from spork_core.turn_runner import RetryTurnConfig
from spork_core.vllm_client import VllmClient
from spork_unified_eval import load_tau2_tasks, tau2_action_reward

WORKSPACE = ROOT.parents[1]
WEIGHTS = WORKSPACE / "Models/Qwen/Qwen3.5-35B-A3B"
RENDERER = WORKSPACE / "Models/Qwen3-4B"
SPLIT = ROOT / "prefix_data/datasets/controller_stage3_20261008_213013_wi87e7du/task_split.json"
REFERENCE = ROOT.parent / "spork-a027e42/local_repro/plan.json"
ARMS = ("spork", "turnahead", "spork_optimized", "turnahead_optimized")
CONCLUDE = ("You have used all your available tool calls. Based on the information you have gathered, "
            "please provide your final answer now. State it as: FINAL ANSWER: <your concise answer>")
PORT = 8067


class PaperJsonAdapter(JsonQwen35Adapter):
    """Render the paper's prompt text, encode with the served model, validate against real tool schemas."""
    def __init__(self, actor_tokenizer, renderer, prompt_tools, runtime_tools):
        super().__init__(actor_tokenizer, runtime_tools)
        self.renderer = renderer
        self.tools = prompt_tools

    def render_main_prompt(self, messages, *, enable_thinking):
        return render_prompt(self.renderer, messages, self.tools, enable_thinking)


def now():
    return datetime.datetime.now().astimezone()


def make_schedule(ids, split, smoke):
    if smoke:
        # Training case with a correct tool returning well before its parent ends.
        return [dict(split["retail:20"], config=a, repeat=0) for a in ARMS]
    # Use blocks of 38/39 distinct tasks between arms. Each arm visits each
    # position per round, and each task sees the opposite order on repeat 2.
    blocks = [ids[index::4] for index in range(4)]
    schedule = []
    for repeat in range(2):
        for block_index in (range(4) if repeat == 0 else reversed(range(4))):
            arm_order = [ARMS[(offset + block_index) % 4] for offset in (0, 1, 3, 2)]
            keys = blocks[block_index]
            if repeat:
                keys = keys[::-1]
                arm_order.reverse()
            for arm in arm_order:
                schedule.extend(dict(split[key], config=arm, repeat=repeat) for key in keys)
    return schedule


def prepare(output, smoke):
    reference = json.loads(REFERENCE.read_text())
    ids = reference["tasks"]
    split = {t["group_id"]: t for t in json.loads(SPLIT.read_text())["tasks"]}
    tasks = {f"{t['domain']}:{t['task_id']}": t for t in load_tau2_tasks(42)}
    if list(tasks) != ids or set(split) != set(ids) or len(ids) != 155:
        raise ValueError("The local data and both frozen 155-task lists disagree")
    data_hashes = {}
    for historical_path, expected in reference["inputs"].items():
        relative = historical_path.split("/tau2-bench/", 1)[1]
        local = ROOT / "tau2-bench" / relative
        data_hashes[relative] = digest(local)
        if data_hashes[relative] != expected:
            raise ValueError(f"Local tau2 data differ from the reference: {relative}")
    schedule = make_schedule(ids, split, smoke)
    sources = [Path(__file__).resolve(), ROOT / "spork_unified_eval.py", ROOT / "tau2_tool_parser.py",
               output.parent / "serve.sh", output.parent / "run.sh",
               *(ROOT / "spork_core").glob("*.py"), ROOT / "spork_core/benchmarks/tau2.py"]
    candidate = dict(created_at=now().isoformat(), model=str(WEIGHTS), renderer=str(RENDERER),
                     model_config_sha256={str(p): digest(p) for folder in (WEIGHTS, RENDERER)
                         for name in ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja")
                         if (p := folder / name).is_file()},
                     stage="smoke" if smoke else "formal", tasks=ids, task_split=str(SPLIT),
                     schedule=schedule, data_sha256=data_hashes, split_sha256=digest(SPLIT),
                     reference_plan_sha256=digest(REFERENCE), service=dict(port=PORT, devices=[6,7], tp=2,
                         dtype="BF16", version="0.19.1", max_num_batched_tokens=4096, max_num_seqs=16,
                         http="plain vLLM", speculative_config=None, prefix_caching=True, mamba_cache_mode="align"),
                     decode=dict(seed=42, temperature=0, thinking=True, actor_max_tokens=8192,
                         service_max_model_len=40960, agent_context=32768, tool_turns=8,
                         forced_conclusion=True, tool_floor_s=2, d2_max_retries=5, confidence=.90,
                         first_probe="first received token", retry_step=50, probe_max_tokens=160),
                     methods={"spork":"TurnAhead D1+D2 single-turn path; no successor",
                              "turnahead":"raw complete successor with exact prompt/call/state/observation/settings validation",
                              "optimized":"versioned read-only tools plus monotone low-confidence / obsolete-probe cancellation"},
                     protocol="Single fixed user message, original 4B JSON template, 35B actor tokenizer, actual tool schema validation. "
                         "Fresh task DB each episode. No per-task cache reset/warmup. Each failed attempt is sealed. "
                         "Clock covers all turns, forced conclusion, child validation, cancellation and tool worker draining; grading outside. "
                         "For each comparison use identical task ID and repeat, report failures and ACTION over all scheduled attempts. "
                         "Primary contrast optimized TurnAhead vs identically optimized SPORK. Secondary stock pair and internal transfer. "
                         "P95 sorted[floor(.95*N)]; stratified paired bootstrap by task, repeats kept together. "
                         "Strict token-level child validation, standard serving; different trajectories are retained.",
                     code_sha256={str(p.relative_to(ROOT)): digest(p) for p in sources})
    return freeze_plan(output, candidate, ROOT, sources), tasks


def check_versioned_branch():
    for domain in ("airline", "retail"):
        parent = VersionedTau2ToolExecutor(get_environment(domain), floor_s=0)
        if domain == "airline":
            key = next(k for k,v in parent.env.tools.db.reservations.items() if v.status != "cancelled")
            read = {"name": "get_reservation_details", "arguments": {"reservation_id":key}}
            write = {"name": "cancel_reservation", "arguments":{"reservation_id":key}}
        else:
            key = next(iter(parent.env.tools.db.users))
            read = {"name":"get_user_details","arguments":{"user_id":key}}
            write = {"name":"modify_user_address","arguments":dict(user_id=key,address1="110 Example Rd",
                      address2="",city="Seattle",state="WA",country="USA",zip="98101")}
        before = parent.env.get_db_hash()
        snapshot = parent.execute_speculative(read)
        child = parent.fork_at(snapshot.state)
        child.execute(write)
        if not (snapshot.state is parent.env and parent.env.get_db_hash() == before != child.env.get_db_hash()):
            raise ValueError(f"Isolated child modified the published {domain} state")
        parent.adopt_successor(child)
        if parent.execute(read)[0] == snapshot.text:
            raise ValueError(f"{domain} failed to adopt the child's write")


async def run_item(session, client, adapter, no_tools, task, item, environment):
    optimized = item["config"].endswith("_optimized")
    prefetch = item["config"].startswith("turnahead")
    executor_cls = VersionedTau2ToolExecutor if optimized else Tau2ToolExecutor
    executor = executor_cls(environment, floor_s=2.)
    messages = [{"role":"system","content":load_system_prompt(item["domain"])},
                {"role":"user","content":task["user_message"]}]
    cfg = RetryTurnConfig(launch_mode="original", probe_max_tokens=160, baseline_max_tokens=8192,
                          context_window_tokens=32768, stream_json_probe_gate=optimized)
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
            if read_completed(path,item) is not None:
                continue
            archive_unfinished(path)
            print(f"{now():%F %T} {pos}/{len(schedule)} {item['group_id']} r{item['repeat']+1} {item['config']}", flush=True)
            task = tasks[item["group_id"]]
            row = await run_item(session,client,adapters[item["domain"]],no_tools,task,item,get_environment(item["domain"]))
            complete_record(path,row)
            probes = [probe for turn in row["turns"] for probe in turn.get("probes",[])]
            probe_errors = [probe["probe_error"] for probe in probes if probe.get("probe_error")]
            if probe_errors:
                raise RuntimeError(f"Probe transport or protocol failure: {probe_errors[0]}")
            trace = row["prefetch"]
            if smoke and (row["errors"] or not any(t["spec_used"] for t in row["turns"])):
                raise RuntimeError(f"Smoke failed to complete a strictly matched tool dispatch: {path}")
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
        if len({r["initial_prompt_sha256"] for r in rows}) != 1:
            raise ValueError("Smoke initial prompts differ")
        for row in rows:
            if row["config"].startswith("turnahead") and not any(
                    p.get("adopted") and p.get("child_launch_phase") == "before_parent_completion"
                    for p in row["prefetch"]["pairs"]):
                raise ValueError(f"No verified early child in {row['config']} precheck")
    print(f"Completed {len(schedule)} records at {now().isoformat()}",flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("smoke","formal"), required=True)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    smoke = args.stage == "smoke"
    plan,tasks = prepare(output,smoke)
    print(f"Frozen {len(plan['schedule'])} runs in {output}",flush=True)
    if args.run:
        with (ROOT/"results"/f"controller_online_{PORT}.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            asyncio.run(run(output,smoke,plan,tasks))


if __name__ == "__main__":
    main()
