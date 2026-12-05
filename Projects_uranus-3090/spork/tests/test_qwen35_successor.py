"""CPU checks for the Qwen3.5 completion wire format and D3 boundary."""
import asyncio
import json
from types import SimpleNamespace
import unittest

import numpy as np

from spork_core.prefix_replay import prediction_prompt_ids
from spork_core.qwen import (
    Qwen35CompletionAdapter, QwenToolCallAdapter, completion_adapter,
)
from spork_core.timed_retry import _predict, _validate
from spork_core.turn_runner import RetryTurnConfig, _append_tool_messages
from spork_core.vllm029_d3 import D3Bridge


TOOLS = [{"type": "function", "function": {"name": "exchange", "parameters": {
    "type": "object", "properties": {"order_id": {"type": "string"},
        "items": {"type": "array"}, "count": {"type": "integer"},
        "confirmed": {"type": "boolean"}}}}}]
CALL = {"name": "exchange", "arguments": {
    "order_id": "00123", "items": ["001", "002"], "count": 2, "confirmed": True}}
XML = ('<tool_call>\n<function=exchange>\n<parameter=order_id>\n00123\n</parameter>'
       '\n<parameter=items>\n["001", "002"]\n</parameter>'
       '\n<parameter=count>\n2\n</parameter>'
       '\n<parameter=confirmed>\ntrue\n</parameter>\n</function>')


class Tokenizer:
    def __init__(self, opener=248058):
        self.opener = opener

    def encode(self, text, **kwargs):
        result = []
        while text:
            for marker, token in (("<tool_call>", self.opener), ("</tool_call>", self.opener+1)):
                if text.startswith(marker):
                    result.append(token)
                    text = text[len(marker):]
                    break
            else:
                result.append(ord(text[0]))
                text = text[1:]
        return result


class FormatTests(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Tokenizer()
        self.adapter = completion_adapter(self.tokenizer, TOOLS)

    def test_real_wire_body_and_stripped_stop_are_parseable(self):
        self.assertIsInstance(self.adapter, Qwen35CompletionAdapter)
        for suffix in ("", "\n</tool_call>"):
            self.assertEqual(self.adapter.parse_main_tool_call('</think>\n'+XML+suffix), CALL)
            self.assertEqual(self.adapter.parse_probe_tool_call(XML[len(self.adapter.fork_prefix):]+suffix), CALL)
        self.assertEqual(self.adapter.parse_main_tool_call(
            '<tool_call>'+self.adapter.format_d3_draft(CALL)), CALL)
        _validate(self.adapter, RetryTurnConfig(launch_mode='original'))

    def test_incomplete_duplicate_and_wrongly_typed_arguments_are_rejected(self):
        cases = [XML.removesuffix('</function>'),
                 XML.replace('</function>', '<parameter=count>3</parameter></function>'),
                 XML.replace('\n2\n', '\ntrue\n'),
                 XML.replace('["001", "002"]', "['001', '002']"),
                 XML.replace('</function>', '<parameter=broken>incomplete</function>')]
        for text in cases:
            with self.subTest(text=text):
                self.assertIsNone(self.adapter.parse_main_tool_call(text))
                self.assertIsNone(self.adapter.parse_probe_tool_call(text[len(self.adapter.fork_prefix):]))

    def test_exact_prefix_and_new_tool_boundary(self):
        prompt, visible = [9, 8], [7, 6]
        ids = prediction_prompt_ids(self.tokenizer, prompt, visible, 'reasoning',
                                    fork_prefix=self.adapter.fork_prefix)
        expected_suffix = self.tokenizer.encode('\n</think>\n\n<tool_call>\n<function=')
        self.assertEqual(ids, prompt+visible+expected_suffix)
        metric = self.adapter.token_metrics(XML)
        self.assertTrue(metric['tool_call_parse_ok'])
        self.assertFalse(metric['tool_call_closed'])
        self.assertGreater(metric['tool_call_tokens'], 0)
        self.assertEqual(self.adapter.format_d3_draft(CALL)[0], '\n')

    def test_observed_nested_xml_cannot_be_committed_as_a_string(self):
        text = XML.replace('00123\n</parameter>', '<parameter=order_id>\n00123\n</parameter>')
        self.assertIsNone(self.adapter.parse_main_tool_call(text))
        self.assertIsNone(self.adapter.parse_probe_tool_call(text[len(self.adapter.fork_prefix):]))

    def test_unknown_tools_arguments_and_missing_required_fields_are_rejected(self):
        tools = json.loads(json.dumps(TOOLS))
        tools[0]['function']['parameters']['required'] = ['order_id']
        adapter = completion_adapter(self.tokenizer, tools)
        for text in (XML.replace('function=exchange', 'function=unknown'),
                     XML.replace('parameter=order_id', 'parameter=unknown'),
                     XML.replace('<parameter=order_id>\n00123\n</parameter>', '')):
            self.assertIsNone(adapter.parse_main_tool_call(text))

    def test_qwen3_keeps_its_original_wire_format(self):
        adapter = completion_adapter(Tokenizer(151657), TOOLS)
        self.assertIs(type(adapter), QwenToolCallAdapter)
        text = '<tool_call>\n'+json.dumps(CALL)
        self.assertEqual(adapter.parse_main_tool_call(text), CALL)
        self.assertEqual(adapter.fork_prefix, '<tool_call>\n{"name": "')

    def test_canonical_history_handles_implicit_think_and_stripped_tool_closer(self):
        parent, provisional, legacy = [], [], []
        actual = 'reasoning without the opening think tag</think>\n\n' + XML
        _append_tool_messages(parent, actual, 'observation', history_mode='canonical', canonical_call=CALL)
        reordered = dict(CALL, arguments=dict(reversed(list(CALL['arguments'].items()))))
        _append_tool_messages(provisional, XML+'\n', 'observation',
                              history_mode='canonical', canonical_call=reordered)
        self.assertEqual(parent, provisional)
        self.assertEqual(parent[0]['content'], '')
        self.assertEqual(parent[0]['tool_calls'][0]['function']['arguments']['order_id'], '00123')
        _append_tool_messages(legacy, actual, 'observation')
        self.assertIn('reasoning without', legacy[0]['content'])
        self.assertNotIn('tool_calls', legacy[0])

    def test_canonical_history_keeps_action_and_observation_differences(self):
        original, changed_call, changed_observation = [], [], []
        _append_tool_messages(original, XML, 'observation', history_mode='canonical', canonical_call=CALL)
        different = dict(CALL, arguments={**CALL['arguments'], 'count': 3})
        _append_tool_messages(changed_call, XML, 'observation', history_mode='canonical', canonical_call=different)
        _append_tool_messages(changed_observation, XML, 'different', history_mode='canonical', canonical_call=CALL)
        self.assertNotEqual(original, changed_call)
        self.assertNotEqual(original, changed_observation)


class PredictionTests(unittest.IsolatedAsyncioTestCase):
    async def test_live_predict_uses_xml_opener_and_typed_arguments(self):
        adapter = completion_adapter(Tokenizer(), TOOLS)
        requests = []

        class Http:
            async def complete(self, session, ids, **kwargs):
                requests.append(ids)
                return {'text': XML[len(adapter.fork_prefix):],
                        'logprobs': {'token_logprobs': [0., -.01]}}

        call, confidence, _, _ = await _predict(
            None, Http(), adapter, [100], [101], 'reasoning', RetryTurnConfig())
        self.assertEqual(call, CALL)
        self.assertGreater(confidence, .9)
        self.assertEqual(requests[0], [100, 101]+adapter.tokenizer.encode(
            '\n</think>\n\n<tool_call>\n<function='))


class BridgeTests(unittest.TestCase):
    def test_each_tokenizer_uses_its_own_boundary_and_sampler_accounting(self):
        for opener in (151657, 248058):
            class Drafter:
                k, max_model_len = 20, 100

                def propose(self, num_speculative_tokens, sampled_token_ids,
                            num_tokens_no_spec, token_ids_cpu, slot_mappings=None):
                    return [[]]

            rid = 'cmpl-test-0'
            runner = SimpleNamespace(drafter=Drafter(), requests={rid: None},
                input_batch=SimpleNamespace(req_ids=[rid]),
                _bookkeeping_sync=lambda *_: [None, None, None, [[11, 12, 99]], None, [rid]])
            bridge = D3Bridge(runner)
            bridge.register('test', [10, 11, 12], 1, opener)
            wrong = 248058 if opener == 151657 else 151657
            result = bridge.propose(20, [[10]], [3], np.array([[5, wrong, 10]]))
            self.assertEqual(result, [[]])
            result = bridge.propose(20, [[10]], [3], np.array([[5, opener, 10]]))
            self.assertEqual(result, [[11, 12]])
            bridge.bookkeeping(SimpleNamespace(scheduled_spec_decode_tokens={rid: [11, 12]}))
            counts = bridge.snapshot()
            self.assertEqual(counts['accepted_draft_tokens'], 2)
            self.assertEqual(counts['verified_injections'], 1)
            self.assertEqual(counts['accounting_errors'], 0)


if __name__ == '__main__':
    unittest.main()
