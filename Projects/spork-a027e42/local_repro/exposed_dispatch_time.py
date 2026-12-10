"""Observe dispatch overhead when the controller actually waited for accepted work."""
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent / "results"
groups = {d: [] for d in ("airline", "retail")}
accepted = dict.fromkeys(groups, 0)
adjusted_walls = []
for phase in ("stock", "stock_repeat"):
    for path in (ROOT / phase).glob("*/*/d1_d2/*.json"):
        task = json.loads(path.read_text())
        exposed_s = 0
        for t in task["turns"]:
            if not t.get("spec_used"):
                continue
            domain = task["domain"]
            accepted[domain] += 1
            # Hold actor timing, tool calls and all trials fixed. Give each
            # accepted call an ideal completion exactly one tool duration after
            # dispatch. A turn can end only after the actor has also finished.
            ideal_end_ms = max(t["main_end_ms"], t["spec_dispatch_ms"] + 1000 * t["spec_wall_s"])
            exposed_s += max(0, t["spec_end_ms"] - ideal_end_ms) / 1000
            if t["spec_end_ms"] - t["main_end_ms"] > 100:
                span = (t["spec_end_ms"] - t["spec_dispatch_ms"]) / 1000
                groups[domain].append(span - t["spec_wall_s"])
        adjusted_walls.append(task["wall_s"] - exposed_s)
data = {d: dict(accepted=accepted[d], waited_over_100ms=len(samples),
                excess_median_s=median(samples),
                excess_p25_s=sorted(samples)[len(samples)//4],
                excess_p75_s=sorted(samples)[len(samples)*3//4])
        for d, samples in groups.items()}
assert len(adjusted_walls) == 310
serial_p95 = json.loads((ROOT / "comparison_stock_combined.json").read_text())["all"]["arms"]["baseline"]["p95_s"]
illustrative_p95 = sorted(adjusted_walls)[int(0.95 * len(adjusted_walls))]
data["fixed_trace_sensitivity"] = dict(n=310, baseline_p95_s=serial_p95,
                                       idealized_d1_d2_p95_s=illustrative_p95,
                                       idealized_reduction=1 - illustrative_p95 / serial_p95)
(ROOT / "exposed_dispatch_time.json").write_text(json.dumps(data, indent=2) + "\n")
