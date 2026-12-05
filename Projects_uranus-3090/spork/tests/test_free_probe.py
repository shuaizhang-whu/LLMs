import asyncio
import math
import unittest

from spork_core.free_probe import free_tool_gate
from spork_core.qwen import TOOL_CALL_OPEN_TOKEN_ID


class FreeProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_one_token_admission_and_explicit_rejections(self):
        for token, probability, expected in ((TOOL_CALL_OPEN_TOKEN_ID, .99, True),
                                              (TOOL_CALL_OPEN_TOKEN_ID, .6, False),
                                              (785, .99, False)):
            requests = []

            class Http:
                async def complete(self, session, ids, **kwargs):
                    requests.append((ids, kwargs))
                    return dict(token_ids=[token], text='candidate', finish_reason='length',
                                logprobs={'token_logprobs': [math.log(probability)]},
                                usage={'completion_tokens': 1})

            parent = asyncio.create_task(asyncio.Event().wait())
            stats = {}
            try:
                result = await free_tool_gate(Http(), None, [1, 2, 3], parent,
                                             seed=42, stop=(), stats=stats)
                self.assertEqual(result, expected)
                self.assertFalse(parent.done(), 'admission must not truncate the parent')
                self.assertEqual(requests[0][1]['max_tokens'], 1)
                self.assertEqual(stats['admission']['usage']['completion_tokens'], 1)
            finally:
                parent.cancel()
                await asyncio.gather(parent, return_exceptions=True)

    async def test_parent_finish_cancels_and_drains_pending_probe(self):
        drained = asyncio.Event()
        parent = asyncio.create_task(asyncio.sleep(0))

        class Http:
            async def complete(self, *args, **kwargs):
                try:
                    await asyncio.Event().wait()
                finally:
                    drained.set()

        stats = {}
        result = await free_tool_gate(Http(), None, [1], parent, seed=42, stop=(), stats=stats)
        self.assertFalse(result)
        self.assertTrue(drained.is_set())
        self.assertTrue(stats['admission']['cancelled'])
        self.assertEqual(stats['status'], 'parent_finished_during_admission')


if __name__ == '__main__':
    unittest.main()
