"""Queue the two GAIA methods behind the existing GPU 6/7 pilot."""
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
runtime = root / "runtime"
sys.path.insert(0, str(runtime))
from spork_core.evaluation_artifacts import planned_records, write_json

pilot = root / "recovery_1207/pilot/nospec"
formal = root / "methods"
arm = ["bash", str(runtime / "scripts/run_gaia_queue_arm.sh"), "methods"]
prior = root.parent / "external_qwen32_serial_ngram_20261206/hotpotqa"

def load(path):
    return json.loads(path.read_bytes())

def log(message):
    print(datetime.now().astimezone().isoformat(timespec="seconds"), message, flush=True)

def verify_plans():
    import pyarrow.parquet as pq
    data = Path((root / "dataset.path").read_text().strip())
    tag = data.parents[2] / ".cache/huggingface/download/2023/validation/metadata.parquet.metadata"
    revision, checksum = tag.read_text().splitlines()[:2]
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    if revision != "682dd723ee1e1697e00360edccf2366dc8418dd9" or digest != checksum:
        raise ValueError("Local GAIA metadata does not match the pinned download")
    ids = pq.read_table(data, columns=["task_id"]).column("task_id").to_pylist()
    subprocess.run(arm, check=True)
    m, pm = load(formal/"manifest.json"), load(pilot/"manifest.json")
    expected = {(gid, cfg, 0) for gid in ids for cfg in ("spork","raw")}
    scheduled = [(x["group_id"], x["config"], x["repeat"]) for x in m["schedule"]]
    if len(set(ids)) != 165 or len(ids) != 165 or len(scheduled) != 330 or set(scheduled) != expected:
        raise ValueError("Incorrect formal schedule")
    for key in ("providers", "input_sha256", "model", "code_sha256", "serving_profile", "max_turns", "max_tokens", "tool_floor_s"):
        if m[key] != pm[key]:
            raise ValueError("Different pilot and formal configuration: " + key)
    if m["tasks"][:3] != pm["tasks"] or m["serving_profile"]["visible_devices"] != "6,7":
        raise ValueError("Unexpected pilot IDs or device pair")
    log(f"Parquet SHA-256 verified; 165 unique tasks ({m['attached_tasks']} with attachments); 330 formal trials prepared")

def wait_pilot():
    while True:
        # Wait for the evaluator to exit and release its service locks as well as the last seal.
        panes = subprocess.check_output(["tmux","list-panes","-a","-F","#{session_name}:#{window_name}"],text=True).splitlines()
        if "train:gaia-小样本" not in panes:
            if not (pilot/"summary.json").is_file() or not load(pilot/"summary.json")["complete"]:
                raise RuntimeError("GAIA pilot stopped before completion; see pilot.log")
            return
        time.sleep(30)

def gate():
    m = load(pilot/"manifest.json")
    rows, unsealed = planned_records(pilot,m)
    problems = []
    if len(rows) != 3 or unsealed or any(r["errors"] or not {"em","f1"} <= r.get("benchmark_score",{}).keys() for r in rows):
        problems.append("Expected three sealed, error-free and scored pilot records")
    path = root/"recovery_1207/pilot/nospec.tools.jsonl"
    events = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    if not events:
        problems.append("No GAIA pilot tool calls observed")
    counts = Counter(e["tool"] for e in events)
    def bad(e):
        t = e["preview"].strip()
        return (e["error"] or not t or t.startswith(("Error:", "Expected a web URL","Missing search query","Unknown tool"))
                or re.search(r"(?im)^(?:warning: )?(?:target url returned error (?:403|429|5\d\d)|too many requests|rate limit exceeded)",t))
    failed = [e for e in events if bad(e)]
    if failed:
        problems.append(f"{len(failed)} tool requests failed or returned a block page")
    if not all(e["elapsed_s"] >= 0 for e in events):
        problems.append("Missing tool timing")
    # Check a known answer using both providers, even when the model only chose search.
    from spork_core.benchmarks.gaia import WebTools
    import urllib.parse
    web = WebTools("service-check")
    started = time.monotonic()
    search = web.fetch("search", {"query":"James Webb Space Telescope NASA launch date"})
    search_s = time.monotonic() - started
    links = re.findall(r"\((https?://[^\s)]+)\)", search)
    nasa = next((u for u in links if (urllib.parse.urlsplit(u).hostname or "").endswith(".nasa.gov")), None)
    if not nasa:
        problems.append("Known search did not return a NASA source")
    started = time.monotonic()
    page = web.fetch("browse_with_goal",{"url":nasa or "https://science.nasa.gov/mission/webb/launch/","goal":"James Webb Space Telescope launch date December 25 2021"})
    browse_s = time.monotonic() - started
    if "webb" not in page.lower() or "2021" not in page or bad({"error":None,"preview":page}):
        problems.append("Reader failed the known NASA content check")
    report = dict(passed=not problems, problems=problems, cases=len(rows), calls=dict(counts),
                  tool_failures=len(failed), elapsed_seconds={k:[e["elapsed_s"] for e in events if e["tool"]==k] for k in counts},
                  controls=dict(search_s=search_s,browse_s=browse_s,nasa_url=nasa),
                  scores=[r.get("benchmark_score") for r in rows])
    write_json(root/"recovery_1207/gate67.json",report)
    if problems:
        raise RuntimeError(" | ".join(problems))
    log(f"Pilot passed: {len(rows)} trials; observed calls {dict(counts)}; NASA search and browse passed")

def main():
    os.environ.pop("GAIA_PILOT",None)
    with (root/"methods67.queue.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not load(prior/"summary.json")["complete"]:
            raise RuntimeError("HotpotQA is incomplete")
        log("Re-running all three pilot IDs after restoring web access")
        subprocess.run(["bash",str(root/"recovery_1207/run_pilot.sh"),"nospec","--run"],env={**os.environ,"GAIA_PILOT":"1"},check=True)
        verify_plans()
        log("Waiting for HotpotQA and the existing three-case GAIA pilot on GPU 6/7")
        wait_pilot()
        if not load(prior/"summary.json")["complete"]:
            raise RuntimeError("HotpotQA is incomplete")
        try:
            gate()
        except Exception as exc:
            if not (root/"recovery_1207/gate67.json").exists():
                write_json(root/"recovery_1207/gate67.json",{"passed":False,"error":str(exc)})
            raise
        log("Starting GAIA SPORK and TurnAhead on port 8034")
        with (root/"methods.eval.log").open("a") as out:
            subprocess.run(arm+["--run"],stdout=out,stderr=subprocess.STDOUT,check=True)
        if not load(formal/"summary.json")["complete"]:
            raise RuntimeError("Formal evaluator exited before all records were completed")
        log("Completed 330 formal trials")

if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        log(f"STOP: {type(exc).__name__}: {exc}")
        raise
