"""Take a live sample at first evaluation and each quarter hour for four hours."""
import argparse
import json
import subprocess
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from urllib import error, request
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1] / "results/A40"
BEIJING = ZoneInfo("Asia/Shanghai")
STEM = "external_qwen32_"
FIRST = ROOT / f"{STEM}bfcl_v1.launch.log"


def command(*args):
    proc = subprocess.run(args, text=True, capture_output=True, timeout=10)
    return (proc.stdout or proc.stderr).strip()


def snapshot(index):
    try:
        with request.urlopen("http://127.0.0.1:8033/health", timeout=5) as reply:
            health = reply.status
    except (OSError, error.URLError) as exc:
        health = str(exc)
    datasets = {}
    for bench in ("bfcl", "hotpotqa"):
        folder = ROOT / f"{STEM}{bench}_v1"
        counts = Counter(p.name.removesuffix(".json.seal").rsplit("_", 1)[-1] for p in (folder / "records").glob("*.json.seal"))
        state = folder / "in_progress.json"
        result_lines = (ROOT / f"{STEM}{bench}_v1.launch.log").read_text().splitlines()
        outcomes = [json.loads(line) for line in result_lines if line.startswith('{"wall_s":') and line.endswith("}")]
        row = {"sealed": counts, "failed": sum(bool(r["errors"]) for r in outcomes),
               "turn_limits": sum(bool(r["turn_limit"]) for r in outcomes)}
        if state.exists():
            record = json.loads(state.read_text())
            row.update(task=record["task_id"], arm=record["config"], turns=len(record["turns"]),
                       stage=record.get("stage"), errors=record["errors"])
        datasets[bench] = row
    return dict(check=index, beijing=datetime.now(BEIJING).isoformat(timespec="seconds"),
                health=health, benchmarks=datasets,
                gpus=command("nvidia-smi", "-i", "4,5", "--query-gpu=index,utilization.gpu,memory.used",
                             "--format=csv,noheader,nounits").splitlines(),
                panes=command("tmux", "list-panes", "-a", "-F", "#S:#W #{pane_current_command} #{pane_dead}").splitlines(),
                train=command("tmux", "capture-pane", "-p", "-t", "train:evaluation").rstrip().splitlines()[-5:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    target = args.directory / "monitor.jsonl"
    if target.exists():
        raise SystemExit(f"Existing monitor log {target}")
    while not (FIRST.exists() and "] test multi_turn_base_" in FIRST.read_text()):
        time.sleep(2)
    start = time.monotonic()
    with target.open("x", buffering=1) as log:
        for i in range(17):
            time.sleep(max(0, start + 900 * i - time.monotonic()))
            row = snapshot(i)
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(row["beijing"], i, row["health"], row["benchmarks"], flush=True)


if __name__ == "__main__":
    main()
