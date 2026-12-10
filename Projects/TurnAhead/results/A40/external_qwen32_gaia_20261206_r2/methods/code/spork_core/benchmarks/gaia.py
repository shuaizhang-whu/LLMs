"""GAIA 2023 validation using SPORK's search/browse-only tool protocol."""
from dataclasses import replace
import time
import json
import os
import random
import re

from pathlib import Path
from urllib.parse import urlsplit

import requests

from spork_core.qwen import QwenToolCallAdapter
from spork_unified_eval import GAIA_SYSTEM, GAIA_TOOLS, _format_search_results, em_score, f1_score, extract_final_answer
from .external import ExternalExecutor, NGRAM, verify_server
from spork_core.successor_task import run_successor_task
from spork_core.timed_retry import run_timed_retry_turn

WORKLOADS = ("gaia",)


def task_plan(workload, seed, requested):
    path = Path(os.environ["SPORK_GAIA_DATASET"]).resolve(strict=True)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        rows = pq.read_table(path, columns=["task_id", "Question", "Final answer", "file_name"]).to_pylist()
    else:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    tasks = {}
    for row in rows:
        item = {k:row[k] for k in ("task_id", "Question", "Final answer")}
        if any(not str(v or "").strip() for v in item.values()) or str(item["Final answer"]).strip()=="?":
            raise ValueError("GAIA validation requires IDs, questions and visible validation labels")
        item["file_name"] = row.get("file_name") or ""
        tasks[item["task_id"]] = item
    if len(tasks) != 165 or len(rows) != 165:
        raise ValueError("Expected all 165 unique official GAIA validation tasks")
    keys = list(tasks)
    random.Random(seed).shuffle(keys)
    if requested:
        keys = requested.split(",")
        if len(set(keys)) != len(keys) or not set(keys) <= tasks.keys():
            raise ValueError("Invalid GAIA task selection")
    return [dict(domain=workload, group_id=k, task_id=k, split="validation") for k in keys], tasks, [path]


def web_request(method, url, **kwargs):
    # Direct Exa first; Jina requires the A40 HTTP proxy. Retry only transient
    # connection failures or selected server errors. Caller times both attempts.
    search = method == "POST"
    for attempt in range(2):
        with requests.Session() as session:
            session.trust_env = not search or attempt == 1
            try:
                response = session.request(method, url, **kwargs)
                if attempt == 0 and response.status_code in (502, 503, 504):
                    response.raise_for_status()
                return response
            except (requests.ConnectionError, requests.Timeout, requests.HTTPError) as exc:
                if attempt == 1:
                    raise
                print(f"Retrying {method} {urlsplit(url).hostname} after {type(exc).__name__}", flush=True)
                time.sleep(1)


class WebTools:
    def __init__(self, task_id):
        self.task_id = task_id

    def get_db_hash(self):
        return self.task_id

    def get_user_db_hash(self):
        return None

    def invoke(self, name, args):
        start = time.perf_counter()
        error = None
        try:
            result = self.fetch(name, args)
        except Exception as exc:
            error = type(exc).__name__ + ": " + str(exc)
            result = "Error: " + error
        if audit := os.environ.get("SPORK_GAIA_TOOL_LOG"):
            event = dict(task=self.task_id, tool=name, args=args, elapsed_s=time.perf_counter()-start,
                         error=error, preview=result[:2400])
            with open(audit, "a") as f:
                f.write(json.dumps(event, ensure_ascii=False) + "\n")
        return result[:10000]

    def fetch(self, name, args):
        if name == "search":
            query = args.get("query")
            if not isinstance(query, str) or not query.strip():
                return "Missing search query"
            payload = {"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"web_search_exa",
                       "arguments":{"query":query,"numResults":8}}}
            r = web_request("POST", "https://mcp.exa.ai/mcp", json=payload, timeout=35,
                              headers={"Accept":"application/json, text/event-stream"})
            r.raise_for_status()
            if "text/event-stream" in r.headers.get("Content-Type",""):
                response = json.loads(next(line[6:] for line in r.content.decode().splitlines() if line.startswith("data: ")))
            else:
                response = r.json()
            if "error" in response or response["result"].get("isError"):
                raise RuntimeError(str(response)[:500])
            text = "\n".join(c["text"] for c in response["result"]["content"] if c["type"]=="text")
            results = []
            for item in re.split(r"(?m)(?=^Title: )", text):
                title = re.search(r"(?m)^Title: (.+)", item)
                url = re.search(r"(?m)^URL: (https?://[^\s]+)", item)
                if title and url:
                    snippet = item.partition("Highlights:")[2] or item[url.end():]
                    results.append(dict(title=title[1], url=url[1], snippet=snippet.strip()[:900]))
            if not results:
                raise ValueError("Search response contained no usable result links")
            return _format_search_results(results, 8)[:10000]
        if name == "browse_with_goal":
            url = args.get("url")
            if not isinstance(url,str) or urlsplit(url).scheme not in ("https","http") or not urlsplit(url).hostname:
                return "Expected a web URL"
            r = web_request("GET", "https://r.jina.ai/" + url, timeout=65)
            r.raise_for_status()
            text = r.text.strip()
            if not text:
                raise ValueError("Reader returned empty content")
            if len(text)<=10000:
                return text
            # Focus the excerpt on the stated goal while retaining the page header.
            words = set(re.findall(r"\w{4,}", str(args.get("goal","")).casefold()))
            chunks = [text[i:i+8500] for i in range(0,len(text),8500)]
            excerpt = max(chunks, key=lambda c:len(words.intersection(re.findall(r"\w{4,}",c.casefold()))))
            return (text[:1000]+"\n"+excerpt)[:10000]
        return "Unknown tool"


def setup(workload, tokenizer, case, floor):
    return (QwenToolCallAdapter(tokenizer, GAIA_TOOLS),
            [{"role":"system","content":GAIA_SYSTEM},{"role":"user","content":case["Question"]}],
            ExternalExecutor(WebTools(case["task_id"]), floor), [])


async def run_case(session, client, adapter, messages, executor, make_cfg, arm,
                   later_messages, max_turns, checkpoint, trace):
    def save(entry):
        checkpoint({**entry, "user_turn": 0})

    _, trace = await run_successor_task(session, client, adapter, messages, executor,
        make_cfg, mode="raw" if arm == "raw" else "baseline", max_turns=max_turns, on_turn=save, trace=trace)
    if trace["turn_limit_reached"] and not trace["errors"]:
        conclusion = list(messages)
        conclusion.append({"role":"user", "content":"You have used all your available tool calls. Based on the information you have gathered, please provide your final answer now. State it as: FINAL ANSWER: <your concise answer>"})
        cfg = replace(make_cfg(conclusion, max_turns+1), launch_mode="off", max_retries=0, d3_set=None)
        entry = await run_timed_retry_turn(session, client, type(adapter)(adapter.tokenizer, []),
                                          conclusion, executor, max_turns+1, cfg)
        entry["mode"] = "forced_conclusion"
        trace["forced_conclusion"] = True
        save(entry)


def score(workload, case, record):
    pred = ""
    if not record["errors"] and record["turns"]:
        last = record["turns"][-1]
        if not last["baseline_has_tool_call"]:
            pred = extract_final_answer(last.get("final_answer") or "")
    gold = str(case["Final answer"])
    return {"em":float(bool(pred) and em_score(pred,gold)), "f1":f1_score(pred,gold) if pred else 0.}
