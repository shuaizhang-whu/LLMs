"""Matched analysis of sealed records using the December 11 metrics and task bootstrap."""
import argparse
import json
from pathlib import Path
import runpy
from statistics import mean, median

WORK = Path(__file__).resolve().parent
REF = WORK.parent / "q35_tau2_turnahead_4096_20261211"
analysis = runpy.run_path(str(REF/"report.py"))
read_completed, record_path, write_json, extract, aggregate, compare = (
    analysis[name] for name in ("read_completed", "record_path", "write_json", "extract", "aggregate", "compare"))
METHODS = ("spork", "turnahead")
THINK_END = 248069  # Qwen3.5-35B-A3B tokenizer_config.json, </think>
TOOL_OPEN = 248058  # Valid tool calls can close reasoning implicitly in this adapter.


def load_records(directory, reference=False):
    plan = json.loads((directory/"manifest.json").read_text())
    data = {}
    for item in plan["schedule"]:
        if reference and not item["config"].endswith("_optimized"):
            continue
        condition = "2000ms_ref" if reference else item["condition"]
        method = item["config"].split("_")[0]
        key = item["group_id"], item["repeat"]
        row = read_completed(record_path(directory, item), item)
        if row is None:
            raise RuntimeError(f"Unfinished record in {directory}: {item}")
        turns = row["turns"]
        tkn = [t["main_token_ids"] for t in turns if t["baseline_has_tool_call"]]
        # Compare only matched calls eligible to have a successor under fixed-pair scheduling.
        parents = [turns[i] for i in range(0, min(7, len(turns)-1), 2) if turns[i]["spec_used"]]
        entry = extract(row)
        entry.update(
            thought_tokens=[ids.index(THINK_END) for ids in tkn if THINK_END in ids],
            implicit_tokens=[ids.index(TOOL_OPEN) for ids in tkn if THINK_END not in ids and TOOL_OPEN in ids],
            missing_think_end=sum(THINK_END not in ids for ids in tkn),
            post_dispatch=[(t["main_end_ms"]-t["spec_dispatch_ms"])/1000 for t in parents],
            after_return=[(t["main_end_ms"]-t["spec_end_ms"])/1000 for t in parents])
        data.setdefault(condition, {}).setdefault(key, {})[method] = entry
    for groups in data.values():
        for pair in groups.values():
            if set(pair) != set(METHODS) or pair["spork"]["prompt"] != pair["turnahead"]["prompt"]:
                raise ValueError("Inconsistent paired inputs")
    return data


def windows(rows):
    good = [row for row in rows if not row["errors"]]
    thought = [n for row in good for n in row["thought_tokens"]]
    all_boundaries = thought + [n for row in good for n in row["implicit_tokens"]]
    remaining = [s for row in good for s in row["post_dispatch"]]
    delta = [s for row in good for s in row["after_return"]]
    return dict(tool_thinking_count=len(thought),
        explicit_or_implicit_count=len(all_boundaries),
        explicit_or_implicit_mean_tokens=mean(all_boundaries) if all_boundaries else None,
        explicit_or_implicit_median_tokens=median(all_boundaries) if all_boundaries else None,
        missing_think_end=sum(row["missing_think_end"] for row in good),
        tool_thinking_mean_tokens=mean(thought) if thought else None,
        tool_thinking_median_tokens=median(thought) if thought else None,
        matched_parent_count=len(delta), positive_parents=sum(s > 0 for s in delta),
        median_generation_after_dispatch_s=median(remaining) if remaining else None,
        median_generation_end_minus_return_s=median(delta) if delta else None,
        gross_positive_window_s=sum(max(0, s) for s in delta),
        started=sum(r["started"] for r in good), adopted=sum(r["adopted"] for r in good),
        early_adopted=sum(r["early_adopted"] for r in good),
        adopted_child_lead_s=sum(r["child_lead_s"] for r in good),
        wasted_child_tokens=sum(r["wasted_child_tokens"] for r in good))


def summarize(data, pilot=False):
    names = list(data)
    universe = set(data[names[0]])
    common = []
    for key in sorted(universe):
        hashes = {data[c][key]["spork"]["prompt"] for c in names}
        if len(hashes) != (2 if pilot else 1):
            raise ValueError(f"Unexpected prompt variation for {key}")
        if all(not data[c][key][m]["errors"] for c in names for m in METHODS):
            common.append(key)
    out = {}
    for name, groups in data.items():
        assert set(groups) == universe
        aligned = {k:groups[k] for k in common}
        row = dict(all_scheduled={m:aggregate([p[m] for p in groups.values()]) for m in METHODS},
                   paired=compare(groups,*METHODS,with_ci=not pilot),
                   common=compare(aligned,*METHODS),
                   mechanism_common={m:windows([p[m] for p in aligned.values()]) for m in METHODS},
                   by_domain={domain:compare({k:v for k,v in groups.items() if k[0].startswith(domain+":")},
                       *METHODS) for domain in ("airline","retail")})
        out[name] = row
    return out


def main(stage):
    if stage == "reference":
        metrics = summarize(load_records(REF/"formal", True))
    else:
        metrics = summarize(load_records(WORK/"prompt"), pilot=True)
        if stage == "all":
            formal = load_records(WORK/"formal")
            metrics.update(summarize({**load_records(REF/"formal", True), **formal}))
    dest = WORK/("metrics.json" if stage == "all" else stage+"_metrics.json")
    write_json(dest, metrics)
    for key, obj in metrics.items():
        p = obj["paired"]
        print(f"{key} pairs {p['paired']}, mean saving {p.get('mean_saving_pct')}%, P95 saving {p.get('p95_saving_pct')}%")
    print(f"Saved {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["reference", "prompt", "all"], default="all")
    main(parser.parse_args().stage)
