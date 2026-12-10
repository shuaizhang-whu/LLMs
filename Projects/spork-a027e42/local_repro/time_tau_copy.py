"""Measure the exact author-side environment copy on both A40 host workloads."""
import copy
import json
import platform
import statistics
import time
from pathlib import Path

from spork_core.benchmarks.tau2 import get_environment

timings = {}
for domain in ("airline", "retail"):
    environment = get_environment(domain)
    samples = []
    for _ in range(12):
        start = time.perf_counter()
        snapshot = copy.deepcopy(environment)
        samples.append(time.perf_counter() - start)
        del snapshot
    timings[domain] = {"samples_s": samples, "median_s": statistics.median(samples)}
target = Path(__file__).resolve().parent / "results" / "tau_environment_copy.json"
target.write_text(json.dumps({"host": platform.node(), "timings": timings}, indent=2) + "\n")
