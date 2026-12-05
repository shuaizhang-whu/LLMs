"""CPU checks that a diagnostic cannot silently relax the formal evaluation."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts.check_controller_online import get_status
from scripts.run_successor_smoke import validate_diagnostic_scope


class DiagnosticScopeTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(non_invariant_diagnostic=True, split='train',
                                    tasks=['airline:6', 'retail:65'], repetitions=2,
                                    max_turns=2, modes=['spork', 'successor'])
        self.tasks = [{'split': 'train'}, {'split': 'train'}]

    def test_small_explicit_train_check_is_allowed(self):
        validate_diagnostic_scope(self.args, self.tasks)

    def test_full_or_unbounded_check_is_rejected(self):
        for field, value in [('split', 'all'), ('split', 'test'), ('tasks', None),
                             ('repetitions', 3), ('max_turns', 8),
                             ('modes', ['spork', 'successor_free'])]:
            with self.subTest(field=field, value=value):
                args = SimpleNamespace(**{**vars(self.args), field: value})
                with self.assertRaisesRegex(ValueError, 'cannot run the full evaluation'):
                    validate_diagnostic_scope(args, self.tasks)
        for tasks in ([], self.tasks*2, [{'split': 'test'}]):
            with self.assertRaises(ValueError):
                validate_diagnostic_scope(self.args, tasks)

    def test_formal_mode_keeps_its_original_task_scope(self):
        self.args.non_invariant_diagnostic = False
        self.args.split = 'all'
        self.args.max_turns = 8
        validate_diagnostic_scope(self.args, [{'split': 'test'}]*155)


class StatusTests(unittest.TestCase):
    def request_status(self, changes=None, **kwargs):
        status = {'has_drafter': True, 'active_requests': 0, 'pending_verifications': 0,
                  'server_config': {'batch_invariant_requested': False}}
        status.update(changes or {})
        opener = Mock()
        opener.open.side_effect = [io.StringIO(json.dumps({'data': [{'id': 'Qwen3.5-9B'}]})),
                                   io.StringIO(json.dumps(status))]
        with patch('scripts.check_controller_online.urllib.request.build_opener', return_value=opener):
            return get_status({'model_url': 'http://127.0.0.1:8016/v1',
                               'model': 'Qwen3.5-9B'}, **kwargs)

    def test_formal_default_still_requires_batch_invariance(self):
        with self.assertRaisesRegex(ValueError, 'batch-invariant'):
            self.request_status()

    def test_diagnostic_reports_actual_mode_without_claiming_invariance(self):
        result = self.request_status(require_batch_invariant=False)
        self.assertIs(result['server_config']['batch_invariant_requested'], False)

    def test_diagnostic_still_requires_idle_d3_server(self):
        for changes in ({'has_drafter': False}, {'active_requests': 1},
                        {'pending_verifications': 1}):
            with self.assertRaises(ValueError):
                self.request_status(changes, require_batch_invariant=False)

    def test_no_d3_evaluation_accepts_plain_but_rejects_native_speculation(self):
        result = self.request_status({'has_drafter': False},
                                     require_batch_invariant=False, require_d3=False)
        self.assertIs(result['has_drafter'], False)
        with self.assertRaisesRegex(ValueError, 'drafter mode'):
            self.request_status(require_batch_invariant=False, require_d3=False)

    def test_no_d3_does_not_bypass_idle_or_error_checks(self):
        for changes in ({'active_requests': 1}, {'pending_verifications': 1},
                        {'status': 'error', 'error': 'worker_failed'}):
            with self.assertRaises(ValueError):
                self.request_status({'has_drafter': False, **changes},
                                    require_batch_invariant=False, require_d3=False)


if __name__ == '__main__':
    unittest.main()
