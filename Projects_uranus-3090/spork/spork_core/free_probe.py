"""ETA-style one-token free probe, used only to admit extra Actor work.

The caller supplies a real visible prefix closed with </think>, without a
forced tool-call opener. This neither ends nor edits the canonical Actor.
"""
import asyncio
import math
import time
import uuid

from .qwen import TOOL_CALL_OPEN_TOKEN_ID


async def free_tool_gate(http, session, prompt_ids, parent, *, seed, stop, stats, threshold=.90,
                         tool_call_open_token_id=TOOL_CALL_OPEN_TOKEN_ID):
    if not .5 < threshold <= 1:
        raise ValueError('The selected-token gate requires a threshold above one half')
    evidence = {'request_id': 'successor-free-' + uuid.uuid4().hex,
                'prompt_tokens': len(prompt_ids), 'max_tokens': 1, 'threshold': threshold}
    stats['admission'] = evidence
    start = time.perf_counter()
    check = asyncio.create_task(http.complete(
        session, prompt_ids, max_tokens=1, seed=seed, stop=stop, logprobs=5,
        request_id=evidence['request_id']), name='spork-successor-free-probe')
    choice = {}
    try:
        done, _ = await asyncio.wait((check, parent), return_when=asyncio.FIRST_COMPLETED)
        if parent in done:
            stats['status'] = 'parent_finished_during_admission'
            return False
        choice = await check
        ids = choice.get('token_ids', [])
        probability = 0.
        if ids and ids[0] == tool_call_open_token_id:
            logprobs = (choice.get('logprobs') or {}).get('token_logprobs') or []
            if not logprobs or logprobs[0] is None or not math.isfinite(logprobs[0]):
                raise ValueError('Free probe did not return a finite chosen-token logprob')
            probability = math.exp(logprobs[0])
        # With greedy decoding and threshold > .5, a different top token
        # necessarily fails the threshold. No full top-20 distribution is needed.
        admitted = probability >= threshold
        evidence.update(selected_tool_probability=probability, admitted=admitted,
                        probability_is_lower_bound=not bool(ids and ids[0] == tool_call_open_token_id))
        if not admitted:
            stats['status'] = 'admission_rejected'
        return admitted
    except asyncio.CancelledError:
        stats['status'] = 'admission_cancelled'
        raise
    finally:
        if not check.done():
            check.cancel()
        await asyncio.gather(check, return_exceptions=True)
        # A request may have finished simultaneously with the parent. Keep its
        # actual cost even though it is too late to admit the successor.
        if not choice and not check.cancelled() and check.exception() is None:
            choice = check.result()
        evidence.update(text=choice.get('text', ''), token_ids=choice.get('token_ids', []),
                        usage=choice.get('usage', {}), finish_reason=choice.get('finish_reason'),
                        logprobs=choice.get('logprobs'), cancelled=check.cancelled(),
                        wall_s=time.perf_counter() - start,
                        token_count_is_lower_bound=not bool(choice.get('usage')))
