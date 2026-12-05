"""Isolate server/probe effects at the first malformed XML turn with the frozen input IDs."""
import asyncio
import json
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer

from spork_core.benchmarks.tau2 import load_tools
from spork_core.prefix_replay import PrefixHttpClient, StreamState
from spork_core.qwen35_native import NativeQwen35Adapter
from scripts.run_successor_full_eval import reset_trial_cache


async def main():
    here = Path(__file__).resolve().parent
    old = here.parents[1] / "results/A40/q35_moe_airline_retail_v1/main/records"
    summary = []
    model = "/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B"
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    http = PrefixHttpClient("http://127.0.0.1:8035/v1", model)
    async with aiohttp.ClientSession(trust_env=False) as session:
        for case in ["retail_11_r0", "airline_19_r0"]:
            actor = NativeQwen35Adapter(tok, load_tools(case.split("_")[0]))
            g = json.loads((old / (case + "_spork.json")).read_text())["failed_generation"]
            origin = json.loads((old / (case + "_Origin.json")).read_text())["turns"][g["turn"] - 1]
            assert origin["prompt_token_ids"] == g["prompt_token_ids"]
            for probe in [False, True]:
                await reset_trial_cache(session, http)
                ids = g["prompt_token_ids"]
                await http.complete(session, ids, max_tokens=1, seed=42)
                state = StreamState()
                generation = asyncio.create_task(http.stream(session, ids, state,
                                max_tokens=8192, seed=42, stop=actor.main_stop))
                prediction = None
                if probe:
                    while not state.token_ids and not generation.done():
                        await asyncio.wait_for(state.changed.wait(), timeout=90)
                        state.changed.clear()
                    if not generation.done():
                        first = state.token_ids[:1]
                        branch = actor.prediction_prompt_ids(ids, first, tok.decode(first, skip_special_tokens=False))
                        choice = await http.complete(session, branch, max_tokens=160, seed=42,
                                                     stop=actor.probe_stop, logprobs=5)
                        prediction = actor.parse_probe_tool_call(choice["text"])
                await generation
                call = actor.parse_main_tool_call(state.text)
                summary.append(dict(case=case, turn=g["turn"], prompt_sha256=g["prompt_sha256"],
                    concurrent_probe=probe, prediction=prediction, finish=state.finish_reason,
                    tokens=len(state.token_ids), matches_old_origin_ids=state.token_ids==origin["main_token_ids"],
                    matches_old_spork_ids=state.token_ids==g["token_ids"], call=call, text=state.text))
                (here / "xml_replay.json").write_text(json.dumps(summary, indent=2))
                print(case, probe, state.finish_reason, call, flush=True)


asyncio.run(main())
