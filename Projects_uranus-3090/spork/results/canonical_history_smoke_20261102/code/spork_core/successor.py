"""One uncommitted successor Actor, using a real isolated tool result.

Inspired by ProSpect's exact-input reuse and observation-overlap work. This
does not predict an observation, truncate reasoning, or execute successor tools.
Only a fully verified parent may promote the Actor. Before promotion it has no
D3 registration, so the parent's server-wide D3 clear cannot erase its drafts.
"""
from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import time
import uuid
from dataclasses import dataclass

from .prefix_replay import PrefixHttpClient, StreamState, same_call, formal_action_started


def environment_stamp(env):
    if env is None:
        return None
    return {"agent_db": env.get_db_hash(), "user_db": env.get_user_db_hash()}


def actor_request(http, adapter, messages, cfg):
    prompt = adapter.render_main_prompt(messages, enable_thinking=cfg.enable_thinking)
    ids = adapter.tokenizer.encode(prompt, add_special_tokens=False)
    budget = min(cfg.baseline_max_tokens, cfg.context_window_tokens - len(ids))
    if budget <= 0:
        raise ValueError("The successor Actor prompt fills the context window")
    # Compare the complete inference payload, excluding only the routing ID.
    return http.body(ids, max_tokens=budget, seed=cfg.seed,
                     stop=adapter.main_stop, stream=True)


def request_hash(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


@dataclass
class StartedActor:
    request: dict
    request_id: str
    state: StreamState
    task: asyncio.Task
    started_at: float

    async def close(self):
        if not self.task.done():
            self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


class SuccessorSlot:
    """Task-local ownership of at most one provisional Actor.

    The caller must close the slot in a finally block. resolve() transfers a
    verified Actor to the next turn; otherwise close() drains cancellation.
    Tool threads belong to the existing turn runner and are never abandoned.
    """

    def __init__(self, session, client, adapter, messages, executor, cfg, *, max_unconfirmed_tokens=0,
                 admission='none'):
        if type(max_unconfirmed_tokens) is not int or max_unconfirmed_tokens < 0:
            raise ValueError('The unconfirmed token budget must be a nonnegative integer')
        if admission not in ('none', 'recheck', 'free'):
            raise ValueError('Unknown successor admission policy')
        self.admission = admission
        self.session, self.adapter, self.executor, self.cfg = session, adapter, executor, cfg
        self.http = PrefixHttpClient(client.base_url, client.model, client.timeout_s)
        self.messages = copy.deepcopy(messages)
        self.source = environment_stamp(getattr(executor, "env", None))
        self.source_at_commit = None
        self.destination = None
        self.call = None
        self.actor = None
        self.watcher = None
        self.limiter = None
        self.max_unconfirmed_tokens = max_unconfirmed_tokens
        self.closed = False
        self.started_at = time.perf_counter()
        self.stats = {"status": "not_dispatched", "launched": False, "adopted": False,
                      "admission_policy": admission,
                      "actor_only_before_adoption": True,
                      "unconfirmed_token_budget": max_unconfirmed_tokens,
                      "budget_is_client_received_soft_limit": True}

    def on_dispatch(self, tool_task, call, predicted_assistant, parent_main, *,
                    parent_state=None, prompt_ids=None):
        if self.watcher is not None:
            raise RuntimeError("Only one successor is allowed per parent turn")
        self.call = copy.deepcopy(call)
        self.watcher = asyncio.create_task(
            self._launch(tool_task, predicted_assistant, parent_main, parent_state, prompt_ids),
            name="spork-successor-launch")

    async def _admit(self, parent_main, parent_state, prompt_ids):
        """Check an unforced continuation before admitting extra work.

        Inspired by ETA's free probe, but used only to admit extra work. Unlike
        ETA's one-token probability probe, recheck generates a bounded complete
        action and checks its arguments too. The free variant uses just the
        one-token probability probe. Neither changes the real Actor.
        """
        if parent_state is None or prompt_ids is None:
            raise ValueError('Recheck needs the live parent token stream')
        if (parent_main.done() or parent_state.finish_reason is not None
                or '</think>' in parent_state.text or formal_action_started(parent_state.text)):
            self.stats['status'] = 'admission_too_late'
            return False
        visible = list(parent_state.token_ids)
        ids = list(prompt_ids) + visible + self.adapter.tokenizer.encode(
            '\n</think>\n\n', add_special_tokens=False)
        budget = min(self.cfg.probe_max_tokens, self.cfg.context_window_tokens - len(ids))
        if budget <= 0:
            self.stats['status'] = 'admission_context_full'
            return False
        if self.admission == 'free':
            from .free_probe import free_tool_gate
            try:
                return await free_tool_gate(self.http, self.session, ids, parent_main,
                                            seed=self.cfg.seed, stop=self.adapter.main_stop,
                                            stats=self.stats,
                                            tool_call_open_token_id=self.adapter.tool_call_open_token_id)
            finally:
                self.stats['admission']['visible_parent_token_ids'] = visible
        state = StreamState()
        rid = 'successor-admission-' + uuid.uuid4().hex
        start = time.perf_counter()
        check = asyncio.create_task(self.http.stream(
            self.session, ids, state, max_tokens=budget, seed=self.cfg.seed,
            stop=self.adapter.main_stop, request_id=rid), name='spork-successor-admission')
        admitted = False
        evidence = {'request_id': rid, 'prompt_tokens': len(ids),
                    'visible_parent_token_ids': visible, 'max_tokens': budget}
        self.stats['admission'] = evidence
        try:
            done, _ = await asyncio.wait((check, parent_main), return_when=asyncio.FIRST_COMPLETED)
            if parent_main in done:
                self.stats['status'] = 'parent_finished_during_admission'
                return False
            await check
            call = self.adapter.parse_main_tool_call(state.text)
            admitted = state.finish_reason == 'stop' and same_call(call, self.call)
            evidence.update(call=call, agrees=admitted)
            if not admitted:
                self.stats['status'] = 'admission_rejected'
            return admitted
        finally:
            if not check.done():
                check.cancel()
            await asyncio.gather(check, return_exceptions=True)
            evidence.update(text=state.text, token_ids=list(state.token_ids), usage=state.usage,
                            finish_reason=state.finish_reason, cancelled=check.cancelled(),
                            wall_s=time.perf_counter() - start,
                            token_count_is_lower_bound=not bool(state.usage))

    async def _launch(self, tool_task, predicted_assistant, parent_main, parent_state, prompt_ids):
        from .turn_runner import _append_tool_messages

        try:
            execution = await asyncio.shield(tool_task)
            if self.closed or parent_main.done():
                self.stats["status"] = "parent_already_finished"
                return
            if self.source is None or execution.state is None:
                self.stats["status"] = "no_isolated_environment"
                return
            if self.admission != 'none' and not await self._admit(parent_main, parent_state, prompt_ids):
                return
            self.destination = environment_stamp(execution.state)
            messages = copy.deepcopy(self.messages)
            # Match the declared history protocol on both branches. The final
            # verifier still compares the entire tokenized request exactly.
            _append_tool_messages(messages, predicted_assistant, execution.text,
                                  history_mode=self.cfg.tool_history_mode, canonical_call=self.call)
            request = actor_request(self.http, self.adapter, messages, self.cfg)
            if self.closed or parent_main.done():
                self.stats["status"] = "parent_finished_during_preparation"
                return
            state = StreamState()
            rid = "successor-" + uuid.uuid4().hex
            start = time.perf_counter()
            task = asyncio.create_task(self.http.stream(
                self.session, request["prompt"], state, max_tokens=request["max_tokens"],
                seed=request["seed"], stop=request["stop"], request_id=rid), name="spork-successor-actor")
            self.actor = StartedActor(request, rid, state, task, start)
            if self.max_unconfirmed_tokens:
                self.limiter = asyncio.create_task(self._limit(parent_main), name='spork-successor-budget')
            self.stats.update(status="running", launched=True, request_id=rid,
                              launch_ms=(start - self.started_at) * 1000,
                              request_sha256=request_hash(request),
                              prompt_tokens=len(request["prompt"]), max_tokens=request["max_tokens"],
                              source_state=self.source, destination_state=self.destination)
        except asyncio.CancelledError:
            raise
        except Exception as error:
            # A speculative preparation failure cannot corrupt the parent.
            self.stats.update(status="launch_error", error=f"{type(error).__name__}: {error}")

    async def _limit(self, parent_main):
        """Cancel expensive unconfirmed work; do not adopt a truncated prefix.

        The inference request retains the original full budget. Cancellation
        uses received SSE token counts, so in-flight work can exceed this soft
        threshold. A later confirmed turn starts its normal request from scratch.
        """
        actor = self.actor
        while True:
            actor.state.changed.clear()
            if actor.task.done() or parent_main.done() or actor.state.finish_reason is not None:
                return
            if len(actor.state.token_ids) >= self.max_unconfirmed_tokens:
                self.stats.update(status='budget_cancelled', budget_cancelled=True,
                                  received_tokens_at_budget_cancel=len(actor.state.token_ids))
                await actor.close()
                return
            await actor.state.changed.wait()

    async def _stop_limiter(self):
        if self.limiter is not None:
            if not self.limiter.done():
                self.limiter.cancel()
            await asyncio.gather(self.limiter, return_exceptions=True)

    def before_parent_commit(self):
        self.source_at_commit = environment_stamp(getattr(self.executor, "env", None))

    async def resolve(self, entry, messages, next_cfg):
        if self.watcher is not None:
            await asyncio.shield(self.watcher)
        await self._stop_limiter()
        actor = self.actor
        if actor is None:
            return None
        actual = actor_request(self.http, self.adapter, messages, next_cfg)
        actual_call = {"name": entry.get("baseline_tool_name"),
                       "arguments": entry.get("baseline_tool_args")}
        checks = {
            "parent_completed": entry.get("completion_valid") is True,
            "parent_used_isolated_result": entry.get("spec_used") is True,
            "action": same_call(actual_call, self.call),
            "source_state": self.source_at_commit == self.source,
            "destination_state": environment_stamp(getattr(self.executor, "env", None)) == self.destination,
            "full_request": actual == actor.request,
        }
        healthy = not actor.task.cancelled()
        if actor.task.done() and healthy:
            healthy = actor.task.exception() is None and actor.state.finish_reason == "stop"
        checks["candidate_healthy"] = healthy
        self.stats.update(checks=checks, actual_request_sha256=request_hash(actual),
                          tokens_before_adoption=len(actor.state.token_ids),
                          decision_ms=(time.perf_counter() - self.started_at) * 1000)
        if all(checks.values()):
            self.stats.update(status="adopted", adopted=True,
                              lead_ms=(time.perf_counter() - actor.started_at) * 1000)
            # The next turn now owns this task, including its cancellation.
            self.actor = None
            return actor
        self.stats["status"] = "budget_cancelled" if self.stats.get('budget_cancelled') else "rejected"
        await self.close()
        return None

    async def _close(self):
        self.closed = True
        if self.watcher is not None:
            if not self.watcher.done():
                self.watcher.cancel()
            await asyncio.gather(self.watcher, return_exceptions=True)
        await self._stop_limiter()
        if self.actor is not None:
            actor = self.actor
            if self.stats['status'] == 'running':
                self.stats['status'] = 'cancelled_without_parent_confirmation'
            start = time.perf_counter()
            await actor.close()
            self.stats.update(discarded_received_tokens=len(actor.state.token_ids),
                              discarded_usage=actor.state.usage,
                              discarded_finish_reason=actor.state.finish_reason,
                              discarded_actor_wall_s=(actor.state.finished_at or time.perf_counter()) - actor.started_at,
                              discarded_retention_wall_s=time.perf_counter() - actor.started_at,
                              cancellation_ms=(time.perf_counter() - start) * 1000,
                              discarded_token_count_is_lower_bound=not bool(actor.state.usage))
            if not actor.task.cancelled() and actor.task.exception() is not None:
                self.stats["candidate_error"] = repr(actor.task.exception())
            self.actor = None

    async def close(self):
        task = asyncio.create_task(self._close())
        interrupted = False
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                interrupted = True
        task.result()
        if interrupted:
            raise asyncio.CancelledError
