"""Select the frozen per-GPU airline subset before the original evaluation loop."""
import json
import os
from pathlib import Path
import spork_unified_eval as upstream

load_all = upstream.load_tau2_tasks
plan = json.loads((Path(__file__).resolve().parents[1] / "plan.json").read_text())["tasks"]


def load_subset(seed):
    tasks = load_all(seed)
    assert [f"{r['domain']}:{r['task_id']}" for r in tasks] == plan
    if os.environ["AIRLINE_STAGE"] == "smoke":
        return [t for t in tasks if t["domain"] == "retail" and str(t["task_id"]) == "11"]
    shard = tasks[:78] if os.environ["AIRLINE_LANE"] == "45" else tasks[78:]
    return [t for t in shard if t["domain"] == "airline"]


upstream.load_tau2_tasks = load_subset
upstream.main()

if os.environ["AIRLINE_STAGE"] == "timed":
    import asyncio
    import sys
    from replay_turn import replay
    output = Path(sys.argv[sys.argv.index('--results-root') + 1]).parent
    url = sys.argv[sys.argv.index('--model-url') + 1]
    asyncio.run(replay(os.environ['AIRLINE_LANE'], url, output))
