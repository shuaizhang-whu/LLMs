import json
import statistics
import sys
import time
from pathlib import Path

work = Path(__file__).resolve().parent
sys.path.insert(0, str(work/"src"))
from spork_core.benchmarks.tau2 import get_environment
from spork_core.executors import Tau2ToolExecutor, VersionedTau2ToolExecutor
from spork_core.gated_probe import rejects
from spork_core.qwen import QwenToolCallAdapter

summary = {}
for domain in ("airline", "retail"):
    original = Tau2ToolExecutor(get_environment(domain),floor_s=0)
    candidate = VersionedTau2ToolExecutor(get_environment(domain),floor_s=0)
    if domain == "airline":
        rid = next(k for k,v in original.env.tools.db.reservations.items() if v.status != "cancelled")
        read = {"name":"get_reservation_details","arguments":{"reservation_id":rid}}
        write = {"name":"cancel_reservation","arguments":{"reservation_id":rid}}
    else:
        uid = next(iter(original.env.tools.db.users))
        read = {"name":"get_user_details","arguments":{"user_id":uid}}
        write = {"name":"modify_user_address","arguments":dict(user_id=uid,address1="110 Example Rd",
                 address2="",city="Seattle",state="WA",country="USA",zip="98101")}
    assert read["name"] in candidate.read_names and write["name"] not in candidate.read_names
    db_before = original.env.get_db_hash()
    assert db_before == candidate.env.get_db_hash() and db_before
    measures = []
    for exe in (original,candidate):
        wall = []
        for _ in range(5):
            start = time.perf_counter()
            r = exe.execute_speculative(read)
            wall.append(time.perf_counter()-start)
        measures.append(statistics.median(wall))
        assert exe.env.get_db_hash() == db_before
    assert candidate.execute_speculative(read).text == original.execute_speculative(read).text
    pending = candidate.execute_speculative(write)
    assert pending.state.get_db_hash() != db_before and candidate.env.get_db_hash() == db_before
    old_version = candidate.env
    read_before = candidate.execute_speculative(read)
    expected = original.execute(write)[0]
    assert expected == candidate.execute(write)[0] == pending.text
    assert old_version.get_db_hash() == db_before
    assert original.env.get_db_hash() == candidate.env.get_db_hash() == pending.state.get_db_hash()
    read_after = candidate.execute_speculative(read)
    assert read_after.text != read_before.text and read_after.text == original.execute(read)[0]
    candidate.commit_speculative(read_after)
    assert old_version.get_db_hash() == db_before and candidate.env.get_db_hash() == original.env.get_db_hash()
    initial = VersionedTau2ToolExecutor(old_version, floor_s=0)
    initial.commit_speculative(pending)
    assert initial.env.get_db_hash() == original.env.get_db_hash()
    bad = {"name":read["name"],"arguments":{"bad_argument":True}}
    assert original.execute_speculative(bad).text == candidate.execute_speculative(bad).text
    summary[domain] = {"read_call":read["name"], "write_call":write["name"],
                       "author_read_s":measures[0],"candidate_read_s":measures[1],
                       "eligible_read_tools":sorted(candidate.read_names)}
adapter = QwenToolCallAdapter(None,[])
counts = {"probes":0,"decisive_low":0,"early_false_reject":0}
for phase in ("formal","reverse"):
    for path in (work.parent/"results"/phase).glob("*/*/d1_d2/*.json"):
        for turn in json.loads(path.read_text())["turns"]:
            for p in turn.get("probes",[]):
                lp = p.get("probe_logprobs") or {}
                threshold = p["effective_theta"]
                final = adapter.span_confidence(adapter.extract_probe_logprobs(lp),skip_first=True)
                assert final == p["confidence"]
                first = next((n for n in range(1,len(lp.get("tokens",[]))+1)
                              if rejects(adapter,{k:v[:n] for k,v in lp.items()},threshold)),None)
                assert bool(first) == (final is not None and final<threshold)
                counts["probes"] += 1
                counts["decisive_low"] += first is not None
summary["gate_replay"] = counts
print(json.dumps(summary,indent=2),flush=True)
(work/"verification.json").write_text(json.dumps(summary,indent=2)+"\n")
