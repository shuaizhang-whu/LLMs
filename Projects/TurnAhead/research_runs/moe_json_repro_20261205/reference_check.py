"""Bounded upstream HTTP runner check on the failed retail case, using local JSON chat formatting."""
import asyncio
import hashlib
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import aiohttp
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
UPSTREAM = PROJECT.parent / "spork"
sys.path.insert(0, str(UPSTREAM))
import spork_unified_eval as upstream
from spork_core.benchmarks.tau2 import get_environment, load_system_prompt, load_tools


async def main():
    model = "/data/zhangs/LLMs/Models/Qwen/Qwen3.5-35B-A3B"
    tok = AutoTokenizer.from_pretrained(model, local_files_only=True)
    template_source = Path("/data/zhangs/LLMs/Models/Qwen3-32B/tokenizer_config.json")
    tok.chat_template = json.loads(template_source.read_text())["chat_template"]
    client = upstream.VllmClient("http://127.0.0.1:8035/v1", model, timeout_s=900)
    client.main_stop_token_ids = (248058,)
    domain = "retail"
    task = next(t for t in upstream.load_tau2_tasks(42)
                if t["domain"] == domain and str(t["task_id"]) == "11")
    adapter = upstream.QwenToolCallAdapter(tok, load_tools(domain))
    args = SimpleNamespace(d2_max_retries=5, d2_confidence_threshold=.9, d2_retry_token_step=50,
        d2_snap_to_sentence=True, d2_probe_max_tokens=160, d2_probe_timeout_s=0,
        d2_theta_decay_per_retry=0, d2_min_tokens_first_probe=0, d2_continue_after_dispatch=False)
    cfg = upstream.TurnConfig(enable_thinking=True, baseline_max_tokens=8192,
                              context_window_tokens=40960, seed=42)
    report = dict(task="retail:11", model=model, runner=str(upstream.__file__),
                  template=str(template_source), template_sha256=hashlib.sha256(tok.chat_template.encode()).hexdigest(),
                  tool_floor_s=2, configs={})
    async with aiohttp.ClientSession(trust_env=False) as session:
        for mode in ["baseline", "d1_d2"]:
            executor = upstream.Tau2ToolExecutor(get_environment(domain), floor_s=2)
            messages = [{"role":"system","content":load_system_prompt(domain)},
                        {"role":"user","content":task["user_message"]}]
            prompt = adapter.render_main_prompt(messages, enable_thinking=True)
            assert '<function=' not in prompt and '{"name":' in prompt
            async with session.post("http://127.0.0.1:8035/spork/reset_prefix_cache", json={}) as r:
                assert (await r.json())["success"]
            await client.complete(session, prompt, max_tokens=1, seed=42)
            t0 = time.perf_counter()
            turns = await upstream.run_task(args, session, client, adapter, executor, messages, mode, cfg)
            report["configs"][mode] = dict(wall_s=time.perf_counter()-t0, turns=turns,
                reward=upstream.tau2_action_reward(task["raw_task"], turns))
            (HERE / "upstream_retail_11.json").write_text(json.dumps(report, indent=2))
            print(mode, [t["baseline_tool_name"] for t in turns], flush=True)


asyncio.run(main())
