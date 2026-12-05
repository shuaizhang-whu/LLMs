"""CPU regressions for no-D3 transport and unbiased full-run accounting."""
import ast
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.check_controller_online import checksum
from scripts.run_controller_full_eval import dump
from scripts.run_successor_smoke import analyze, run_live_task, MODE_SETTINGS, ablation_comparisons
from spork_core.prefix_replay import COUNTERS
from spork_core.turn_runner import RetryTurnConfig


class PlainServerStatusTests(unittest.TestCase):
    def test_plain_status_is_available_but_registration_still_fails(self):
        # Extract the pure status selector without importing/initializing vLLM.
        source = Path(__file__).resolve().parents[1] / 'launch_vllm_spork_http.py'
        tree = ast.parse(source.read_text())
        selector = next(node for node in tree.body if isinstance(node, ast.FunctionDef)
                        and node.name == 'select_worker')
        namespace = {}
        exec(compile(ast.Module(body=[selector], type_ignores=[]), str(source), 'exec'), namespace)
        select = namespace['select_worker']
        worker = dict(has_drafter=False, patched=False, active_requests=0,
                      pending_verifications=0, **dict.fromkeys(COUNTERS, 0))
        result = select([worker, worker], allow_no_drafter=True)
        self.assertEqual(result['status'], 'ok')
        self.assertIs(result['has_drafter'], False)
        self.assertEqual(result['verified_injections'], 0)
        self.assertEqual(select([worker, worker])['error'], 'no_drafter')
        self.assertEqual(select([], allow_no_drafter=True)['status'], 'error')
        error = dict(worker, status='error', error='worker_failed')
        self.assertEqual(select([worker, error], allow_no_drafter=True)['error'], 'worker_failed')
        active = dict(worker, has_drafter=True, patched=True, verified_injections=3)
        self.assertEqual(select([worker, active])['verified_injections'], 3)


class NoD3RunnerTests(unittest.IsolatedAsyncioTestCase):
    async def test_both_methods_disable_all_d3_callbacks(self):
        async def turn(session, client, adapter, messages, executor, index, cfg, **kwargs):
            self.assertIsNone(cfg.d3_set)
            self.assertIsNone(cfg.d3_clear)
            self.assertTrue(cfg.main_request_id.startswith('spork-'))
            return dict(main_token_ids=[1], baseline_tool_name=None, baseline_has_tool_call=False)

        cfg = RetryTurnConfig(d3_set=object(), d3_clear=object())
        with patch('spork_unified_eval._SporkSidecar', side_effect=AssertionError('D3 sidecar constructed')), \
                patch('scripts.run_successor_smoke.run_timed_retry_turn', side_effect=turn):
            for mode in MODE_SETTINGS:
                turns = []
                await run_live_task(None, None, None, None, [], mode, cfg, 1, turns, d3_enabled=False)
                self.assertEqual(len(turns), 1)


class FullAccountingTests(unittest.TestCase):
    def test_each_ablation_keeps_its_own_valid_population(self):
        good = dict(turns=[{'main_token_ids': [1]}], errors=[], wall_s=10,
                    action_reward={'reward': 1}, turn_limit_reached=False)
        failed = dict(good, errors=['length'], action_reward=None, wall_s=100)
        groups = {('task', 0): {'spork': failed, 'canonical_off': good,
                              'canonical_spork': good, 'canonical_successor': dict(good, wall_s=8)}}
        report = ablation_comparisons(groups, list(groups[('task', 0)]), 'canonical_spork')
        primary = report['canonical_successor_vs_canonical_spork']
        self.assertEqual(primary['matched_pairs'], 1)
        self.assertEqual(primary['matched_speedup'], 1.25)
        self.assertEqual(report['canonical_spork_vs_spork']['failed_pairs'], 1)
        self.assertEqual(report['canonical_spork_vs_canonical_off']['matched_pairs'], 1)

    def test_failed_and_mismatched_pairs_remain_in_overall_results(self):
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            tasks = [dict(group_id=f'retail:{i}', split='test') for i in range(3)]
            manifest = dict(tasks=tasks, schedule=[], modes=['spork', 'successor'],
                            d3_enabled=False, batch_invariance_required=False,
                            trajectory_mismatch_policy='record')
            for i, task in enumerate(tasks):
                for mode in manifest['modes']:
                    item = dict(task, repeat=0, config=mode, result=f'{i}_{mode}.json')
                    manifest['schedule'].append(item)
                    failed = i == 2 and mode == 'successor'
                    turn = dict(main_token_ids=[2 if i == 1 and mode == 'successor' else 1])
                    row = dict(item, turns=[] if failed else [turn],
                               errors=['length'] if failed else [],
                               wall_s=1 if failed else (10 if mode == 'spork' else 6),
                               action_reward=None if failed else {'reward': 1.},
                               turn_limit_reached=False, d3_counters=dict.fromkeys(COUNTERS, 0))
                    dump(output / item['result'], row)
                    dump((output / item['result']).with_suffix('.complete.json'),
                         {'sha256': checksum(output / item['result'])})
            report = analyze(output, manifest)
            self.assertEqual(report['finished'], 6)
            self.assertEqual(report['finished_pairs'], 3)
            self.assertEqual(len(report['pairs']), 1)
            self.assertEqual(len(report['mismatched_pairs']), 1)
            self.assertEqual(len(report['failed_pairs']), 1)
            self.assertEqual(report['speedup'], 10/6)
            target = report['overall']['successor']
            self.assertEqual(target['runs'], 3)
            self.assertEqual(target['failed_runs'], 1)
            self.assertEqual(target['action_reward_scored_runs'], 2)
            self.assertEqual(target['action_reward_unscored_runs'], 1)
            self.assertEqual(target['mean_wall_s_all'], 13/3)
            self.assertEqual(report['splits']['test']['outcomes_by_mode']['successor'], target)
            self.assertIn('条件子集', (output / 'summary.md').read_text())


if __name__ == '__main__':
    unittest.main()
