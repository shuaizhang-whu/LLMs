"""Stop a JSON prediction when the actor ends or its strict confidence gate fails."""
import asyncio
import json
import time

import aiohttp


async def complete_gated(http, session, ids, adapter, threshold, main_task, **kwargs):
    body = http.body(ids, stream=True, **kwargs)
    started = time.perf_counter()
    scores = {"tokens": [], "token_logprobs": [], "top_logprobs": []}
    choice = {"text": "", "token_ids": [], "logprobs": scores, "usage": {},
              "finish_reason": None}

    async def consume():
        async with session.post(http.base_url + "/completions", json=body,
                                timeout=aiohttp.ClientTimeout(total=http.timeout_s)) as response:
            if response.status != 200:
                raise RuntimeError(f"JSON probe HTTP {response.status}: {(await response.text())[:1000]}")
            async for raw in response.content:
                if not raw.startswith(b"data:"):
                    continue
                data = raw[5:].strip()
                if data == b"[DONE]":
                    if choice["finish_reason"] is None:
                        raise RuntimeError("JSON probe ended without a finish reason")
                    return
                packet = json.loads(data)
                if packet.get("error"):
                    raise RuntimeError(str(packet["error"]))
                if packet.get("usage"):
                    choice["usage"] = packet["usage"]
                for delta in packet.get("choices") or []:
                    choice["text"] += delta.get("text") or ""
                    choice["token_ids"].extend(delta.get("token_ids") or [])
                    if delta.get("finish_reason"):
                        choice["finish_reason"] = delta["finish_reason"]
                    # The JSON gate takes the minimum log probability at positions
                    # 2 through 16. Later values can only lower that minimum.
                    if len(scores["token_logprobs"]) < 16:
                        for field in scores:
                            scores[field].extend((delta.get("logprobs") or {}).get(field) or [])
                        confidence = adapter.span_confidence(adapter.extract_probe_logprobs(scores), skip_first=True)
                        if confidence is not None and confidence < threshold:
                            choice.update(finish_reason="early_stop", early_stop="low_confidence")
                            return
            raise ConnectionError("JSON probe stream closed before DONE")

    reader = asyncio.create_task(consume())
    try:
        await asyncio.wait((reader, main_task), return_when=asyncio.FIRST_COMPLETED)
        if reader.done():
            await reader
        else:
            choice.update(finish_reason="early_stop", early_stop="main_finished")
    finally:
        if not reader.done():
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
    choice["wall_s"] = time.perf_counter() - started
    return choice
