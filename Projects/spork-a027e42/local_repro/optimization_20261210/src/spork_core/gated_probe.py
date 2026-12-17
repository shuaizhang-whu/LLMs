"""Stream the author JSON probe; stop when its scored span cannot pass the gate."""
import asyncio
import json
import time

import aiohttp


def rejects(adapter, logprobs, threshold):
    confidence = adapter.span_confidence(adapter.extract_probe_logprobs(logprobs), skip_first=True)
    return confidence is not None and confidence < threshold


async def complete_probe(client, session, prompt, *, main_task, adapter, threshold, **kwargs):
    body = client.request_body(prompt, stream=True, **kwargs)
    start = time.monotonic()

    async def read():
        for attempt in range(3):
            choice = {"text": "", "logprobs": {"tokens": [], "token_logprobs": [], "top_logprobs": []}}
            try:
                async with session.post(client.completions_url, json=body,
                                        timeout=aiohttp.ClientTimeout(total=client.timeout_s)) as response:
                    response.raise_for_status()
                    async for line in response.content:
                        if not line.startswith(b"data:"):
                            continue
                        data = line[5:].strip()
                        if data == b"[DONE]":
                            return choice
                        packet = json.loads(data)
                        if "error" in packet:
                            raise RuntimeError(str(packet["error"]))
                        if not packet.get("choices"):
                            continue
                        delta = packet["choices"][0]
                        choice["text"] += delta.get("text") or ""
                        lp = choice["logprobs"]
                        check_span = len(lp["token_logprobs"]) < 16
                        for key in lp:
                            lp[key].extend((delta.get("logprobs") or {}).get(key) or [])
                        if check_span and rejects(adapter, lp, threshold):
                            choice["early_stop"] = "low_confidence"
                            return choice
                    raise ConnectionError("probe stream closed before DONE")
            except (aiohttp.ClientError, asyncio.TimeoutError, ConnectionError, RuntimeError) as exc:
                if attempt == 2:
                    raise RuntimeError(f"streaming probe failed after 3 attempts: {exc}") from exc
                await asyncio.sleep(2 ** attempt)

    pending = asyncio.create_task(read())
    try:
        await asyncio.wait((pending, main_task), return_when=asyncio.FIRST_COMPLETED)
        if pending.done():
            return pending.result(), time.monotonic() - start
        return {"text": "", "logprobs": {}, "early_stop": "main_finished"}, time.monotonic() - start
    finally:
        if not pending.done():
            pending.cancel()
            await asyncio.gather(pending, return_exceptions=True)
