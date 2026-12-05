"""CPU transport tests: exact-input reuse, stale state, and cancellation."""
import asyncio
import copy
import json
import time
import unittest
from dataclasses import replace
from unittest.mock import patch

from spork_core.executors import SpeculativeToolExecution
from spork_core.prefix_replay import PrefixHttpClient, StreamState
from spork_core.qwen import QwenToolCallAdapter, FORK_PREFIX, TOOL_CALL_OPEN_TOKEN_ID
from spork_core.successor import SuccessorSlot, environment_stamp
from spork_core.timed_retry import run_timed_retry_turn
from spork_core.turn_runner import RetryTurnConfig, _append_tool_messages
from test_launch_timing import CharTokenizer, Client

CALL = {"name": "lookup", "arguments": {"key": "a"}}
CALL_TEXT = '<tool_call>\n' + json.dumps(CALL)


class Env:
    def __init__(self, value=0):
        self.value = value

    def get_db_hash(self):
        return str(self.value)

    def get_user_db_hash(self):
        return "user"


class Executor:
    last_real_wall_s = last_floor_sleep_s = 0.

    def __init__(self):
        self.env = Env()
        self.executions = 0

    def execute_speculative(self, call):
        self.executions += 1
        return SpeculativeToolExecution('observation', 0., 0., 0., Env(1))

    def commit_speculative(self, execution):
        self.env = execution.state

    def execute(self, call):
        self.executions += 1
        self.env.value += 1
        return 'observation', 0.


class Adapter(QwenToolCallAdapter):
    def __init__(self):
        super().__init__(CharTokenizer(), [])

    def render_main_prompt(self, messages, **kwargs):
        return json.dumps({"messages": messages, "tools": self.tools})

    def span_confidence(self, logprobs, **kwargs):
        return 1.


async def blocked_stream(http, session, prompt, state, **kwargs):
    try:
        state.text = 'unfinished reasoning'
        state.token_ids = list(state.text.encode())
        state.changed.set()
        await asyncio.Event().wait()
    finally:
        state.finished_at = time.perf_counter()
        state.changed.set()


class SlotTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.adapter, self.executor = Adapter(), Executor()
        self.messages = [{"role": "user", "content": "lookup a"}]
        self.cfg = RetryTurnConfig(launch_mode="original")
        self.slot = SuccessorSlot(None, Client(), self.adapter, self.messages, self.executor, self.cfg)
        self.parent = asyncio.create_task(asyncio.Event().wait())
        self.patch = patch.object(PrefixHttpClient, 'stream', new=blocked_stream)
        self.patch.start()
        task = asyncio.create_task(asyncio.to_thread(self.executor.execute_speculative, CALL))
        self.slot.on_dispatch(task, CALL, CALL_TEXT, self.parent)
        await self.slot.watcher
        await asyncio.sleep(0)
        self.slot.before_parent_commit()
        self.executor.commit_speculative(task.result())
        self.actual = copy.deepcopy(self.messages)
        _append_tool_messages(self.actual, '<think>unseen complete reasoning</think>\n\n' + CALL_TEXT,
                              'observation')
        self.entry = dict(completion_valid=True, spec_used=True,
                          baseline_tool_name=CALL['name'], baseline_tool_args=CALL['arguments'])

    async def asyncTearDown(self):
        await self.slot.close()
        self.parent.cancel()
        await asyncio.gather(self.parent, return_exceptions=True)
        self.patch.stop()

    async def test_exact_request_promotes_without_executing_next_tool(self):
        actor = await self.slot.resolve(self.entry, self.actual, self.cfg)
        self.assertIsNotNone(actor)
        self.assertEqual(self.executor.executions, 1)
        self.assertTrue(all(self.slot.stats['checks'].values()))
        await actor.close()

    async def test_equivalent_action_with_different_assistant_text_is_rejected(self):
        self.actual[-2]['content'] = self.actual[-2]['content'].replace('"key": "a"', '"key":"a"')
        actor = self.slot.actor
        self.assertIsNone(await self.slot.resolve(self.entry, self.actual, self.cfg))
        self.assertTrue(self.slot.stats['checks']['action'])
        self.assertFalse(self.slot.stats['checks']['full_request'])
        self.assertTrue(actor.task.done())

    async def test_different_seed_and_budget_are_rejected(self):
        for cfg in (replace(self.cfg, seed=99), replace(self.cfg, baseline_max_tokens=10)):
            from spork_core.successor import actor_request
            self.assertNotEqual(actor_request(self.slot.http, self.adapter, self.actual, cfg),
                                self.slot.actor.request)
        self.assertIsNone(await self.slot.resolve(self.entry, self.actual, replace(self.cfg, seed=99)))

    async def test_destination_change_is_rejected(self):
        self.executor.env.value = 999
        self.assertIsNone(await self.slot.resolve(self.entry, self.actual, self.cfg))
        self.assertFalse(self.slot.stats['checks']['destination_state'])

    async def test_source_change_is_rejected(self):
        self.slot.source_at_commit = environment_stamp(Env(99))
        self.assertIsNone(await self.slot.resolve(self.entry, self.actual, self.cfg))
        self.assertFalse(self.slot.stats['checks']['source_state'])

    async def test_parent_mismatch_discards_even_if_prompt_matches(self):
        self.entry['spec_used'] = False
        self.assertIsNone(await self.slot.resolve(self.entry, self.actual, self.cfg))
        self.assertGreater(self.slot.stats['discarded_received_tokens'], 0)
        self.assertTrue(self.slot.stats['discarded_token_count_is_lower_bound'])

    async def test_failed_candidate_is_not_promoted(self):
        await self.slot.actor.close()
        self.assertIsNone(await self.slot.resolve(self.entry, self.actual, self.cfg))
        self.assertFalse(self.slot.stats['checks']['candidate_healthy'])


class LiveRunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_parent_and_adopted_actor_use_real_runner(self):
        await self._parent_and_adopted_actor('none')

    async def test_parent_and_adopted_actor_with_free_gate(self):
        await self._parent_and_adopted_actor('free')

    async def _parent_and_adopted_actor(self, admission):
        adapter, executor, messages = Adapter(), Executor(), [{"role": "user", "content": "lookup a"}]
        cfg = RetryTurnConfig(launch_mode='original', max_retries=1, main_request_id='parent')
        child_started = asyncio.Event()
        requests = []

        async def stream(http, session, prompt, state, **kwargs):
            requests.append((prompt, kwargs['request_id']))
            try:
                state.text = '<think>\n'
                state.token_ids = list(state.text.encode())
                state.first_output_at = time.perf_counter()
                state.changed.set()
                if kwargs['request_id'] == 'parent':
                    await asyncio.wait_for(child_started.wait(), 1.)
                    state.text += 'parent reasoning</think>\n\n' + CALL_TEXT
                else:
                    child_started.set()
                    state.text += 'next reasoning</think>\n\nDone.'
                state.token_ids = list(state.text.encode())
                state.finish_reason = 'stop'
            finally:
                state.finished_at = time.perf_counter()
                state.changed.set()

        async def complete(*args, **kwargs):
            if kwargs.get('request_id', '').startswith('successor-free-'):
                return {'text': '<tool_call>', 'token_ids': [TOOL_CALL_OPEN_TOKEN_ID],
                        'logprobs': {'token_logprobs': [0.]}, 'finish_reason': 'length',
                        'usage': {'completion_tokens': 1}}
            return {'text': CALL_TEXT[len(FORK_PREFIX):], 'logprobs': {}, 'token_ids': [1],
                    'finish_reason': 'stop', 'usage': {'completion_tokens': 1}}

        slot = SuccessorSlot(None, Client(), adapter, messages, executor, cfg, admission=admission)
        with patch.object(PrefixHttpClient, 'stream', new=stream), \
                patch.object(PrefixHttpClient, 'complete', new=complete):
            try:
                parent = await run_timed_retry_turn(None, Client(), adapter, messages, executor, 1, cfg,
                                                    successor=slot)
                child = await slot.resolve(parent, messages, cfg)
                self.assertIsNotNone(child)
                next_cfg = replace(cfg, main_request_id=child.request_id)
                entry = await run_timed_retry_turn(None, Client(), adapter, messages, executor, 2, next_cfg,
                                                  prestarted=child)
            finally:
                await slot.close()
        self.assertEqual(len(requests), 2, 'promotion must not start a duplicate Actor')
        self.assertEqual(executor.executions, 1, 'unconfirmed child must not execute tools')
        self.assertTrue(entry['main_prestarted'])
        self.assertFalse(entry['baseline_has_tool_call'])

    async def test_truncation_keeps_round_and_budget_evidence(self):
        async def truncated(http, session, prompt, state, **kwargs):
            state.text = '<think>still thinking'
            state.token_ids = list(state.text.encode())
            state.finish_reason = 'length'
            state.finished_at = time.perf_counter()
            state.changed.set()

        cfg = RetryTurnConfig(launch_mode='off', baseline_max_tokens=8192, context_window_tokens=128)
        with patch.object(PrefixHttpClient, 'stream', new=truncated):
            with self.assertRaisesRegex(RuntimeError, 'Incomplete Actor') as ctx:
                await run_timed_retry_turn(None, Client(), Adapter(), [], Executor(), 3, cfg)
        evidence = ctx.exception.spork_evidence
        self.assertEqual(evidence['turn'], 3)
        self.assertEqual(evidence['budget_limited_by'], 'context')
        self.assertTrue(evidence['main_token_ids'])


class BudgetTests(unittest.IsolatedAsyncioTestCase):
    async def test_budget_cancels_candidate_but_preserves_parent_and_normal_fallback(self):
        adapter, executor = Adapter(), Executor()
        cfg = RetryTurnConfig(launch_mode='original', baseline_max_tokens=8192)
        messages = [{'role': 'user', 'content': 'lookup a'}]
        slot = SuccessorSlot(None, Client(), adapter, messages, executor, cfg, max_unconfirmed_tokens=8)
        parent = asyncio.create_task(asyncio.Event().wait())
        tool = asyncio.create_task(asyncio.to_thread(executor.execute_speculative, CALL))
        with patch.object(PrefixHttpClient, 'stream', new=blocked_stream):
            try:
                slot.on_dispatch(tool, CALL, CALL_TEXT, parent)
                await slot.watcher
                await asyncio.wait_for(slot.limiter, 1.)
                self.assertFalse(parent.done())
                self.assertTrue(slot.actor.task.cancelled())
                self.assertEqual(slot.actor.request['max_tokens'], 8192, 'do not change the model request budget')
                slot.before_parent_commit()
                executor.commit_speculative(tool.result())
                _append_tool_messages(messages, CALL_TEXT, 'observation')
                entry = dict(completion_valid=True, spec_used=True,
                             baseline_tool_name=CALL['name'], baseline_tool_args=CALL['arguments'])
                self.assertIsNone(await slot.resolve(entry, messages, cfg), 'cancelled prefixes must not be adopted')
                self.assertEqual(slot.stats['status'], 'budget_cancelled')
                self.assertGreaterEqual(slot.stats['discarded_received_tokens'], 8)
                self.assertEqual(executor.executions, 1)
            finally:
                await slot.close()
                parent.cancel()
                await asyncio.gather(parent, return_exceptions=True)

    async def test_confirmation_stops_limiter_before_transferring_actor(self):
        adapter, executor = Adapter(), Executor()
        cfg = RetryTurnConfig(launch_mode='original')
        messages = [{'role':'user', 'content':'lookup a'}]
        slot = SuccessorSlot(None, Client(), adapter, messages, executor, cfg, max_unconfirmed_tokens=100)
        parent = asyncio.create_task(asyncio.Event().wait())
        tool = asyncio.create_task(asyncio.to_thread(executor.execute_speculative, CALL))
        with patch.object(PrefixHttpClient, 'stream', new=blocked_stream):
            try:
                slot.on_dispatch(tool, CALL, CALL_TEXT, parent)
                await slot.watcher
                slot.before_parent_commit()
                executor.commit_speculative(tool.result())
                _append_tool_messages(messages, CALL_TEXT, 'observation')
                entry = dict(completion_valid=True, spec_used=True,
                             baseline_tool_name=CALL['name'], baseline_tool_args=CALL['arguments'])
                actor = await slot.resolve(entry, messages, cfg)
                self.assertIsNotNone(actor)
                self.assertTrue(slot.limiter.done())
                self.assertFalse(actor.task.done())
                await actor.close()
            finally:
                await slot.close()
                parent.cancel()
                await asyncio.gather(parent, return_exceptions=True)


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def check_case(self, text, *, parent_finishes=False, truncated=False):
        adapter, executor = Adapter(), Executor()
        cfg = RetryTurnConfig(launch_mode='original')
        slot = SuccessorSlot(None, Client(), adapter, [], executor, cfg, admission='recheck')
        parent = asyncio.create_task(asyncio.Event().wait())
        state = StreamState(text='still deciding', token_ids=[101, 102, 103])
        tool = asyncio.create_task(asyncio.to_thread(executor.execute_speculative, CALL))
        requests = []

        async def stream(http, session, prompt, target, **kwargs):
            requests.append((prompt, kwargs))
            if not kwargs['request_id'].startswith('successor-admission-'):
                return await blocked_stream(http, session, prompt, target, **kwargs)
            try:
                if parent_finishes:
                    parent.cancel()
                    await asyncio.Event().wait()
                target.text = text
                target.token_ids = list(text.encode())
                target.finish_reason = 'length' if truncated else 'stop'
                target.usage = {'completion_tokens': len(target.token_ids)}
            finally:
                target.finished_at = time.perf_counter()
                target.changed.set()

        with patch.object(PrefixHttpClient, 'stream', new=stream):
            try:
                slot.on_dispatch(tool, CALL, CALL_TEXT, parent, parent_state=state, prompt_ids=[99])
                await asyncio.wait_for(slot.watcher, 1.)
                await asyncio.sleep(0)
                self.assertEqual(requests[0][0][:4], [99, 101, 102, 103])
                self.assertNotIn('<tool_call>', bytes(requests[0][0][4:]).decode())
                self.assertEqual(executor.executions, 1)
                return copy.deepcopy(slot.stats), len(requests)
            finally:
                await slot.close()
                parent.cancel()
                await asyncio.gather(parent, return_exceptions=True)

    async def test_agreeing_unforced_call_admits_actor(self):
        stats, requests = await self.check_case(CALL_TEXT)
        self.assertTrue(stats['launched'])
        self.assertTrue(stats['admission']['agrees'])
        self.assertEqual(requests, 2)

    async def test_noncall_and_changed_arguments_block_extra_actor(self):
        for text in ('Please confirm.', CALL_TEXT.replace('"a"', '"b"')):
            stats, requests = await self.check_case(text)
            self.assertFalse(stats['launched'])
            self.assertEqual(stats['status'], 'admission_rejected')
            self.assertEqual(requests, 1)
            self.assertGreater(stats['admission']['usage']['completion_tokens'], 0)

    async def test_truncated_probe_is_not_an_admission(self):
        stats, requests = await self.check_case(CALL_TEXT, truncated=True)
        self.assertFalse(stats['launched'])
        self.assertEqual(requests, 1)

    async def test_parent_completion_cancels_probe_and_does_not_launch_actor(self):
        stats, requests = await self.check_case('', parent_finishes=True)
        self.assertEqual(stats['status'], 'parent_finished_during_admission')
        self.assertTrue(stats['admission']['cancelled'])
        self.assertFalse(stats['launched'])
        self.assertEqual(requests, 1)


if __name__ == '__main__':
    unittest.main()
