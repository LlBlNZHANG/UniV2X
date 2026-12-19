"""Local unit checks; these do not establish full-model CUDA correctness."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from benchmark_univ2x import (FusionTimer, install_baseline_compat, parse_args,
                             prediction_snapshot, resolve_workers, summarize, write_report)


class StatisticsTests(unittest.TestCase):
    def test_workers_inherit_server_config_and_allow_explicit_zero(self):
        self.assertEqual(resolve_workers(None, {'workers_per_gpu': 8}), 8)
        self.assertEqual(resolve_workers(0, {'workers_per_gpu': 8}), 0)
        self.assertEqual(resolve_workers(4, {'workers_per_gpu': 8}), 4)
        with self.assertRaises(ValueError):
            resolve_workers(None, {})

    def test_mean_and_interpolated_percentile(self):
        result = summarize([1, 2, 3, 4, 100])
        self.assertEqual(result['count'], 5)
        self.assertEqual(result['mean_ms'], 22)
        self.assertAlmostEqual(result['p95_ms'], 80.8)

    def test_empty_and_single_frame(self):
        self.assertIsNone(summarize([]))
        self.assertEqual(summarize([15])['std_ms'], 0)
        self.assertEqual(summarize([15])['p95_ms'], 15)

    def test_bad_measurements_are_not_published(self):
        for bad in (float('nan'), float('inf'), -1):
            with self.assertRaises(ValueError):
                summarize([1, bad])

    def test_frame_limit_cannot_consist_only_of_warmup(self):
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args(['c.py', 'm.pth', '--out', 'r.json', '--frames', '5', '--warmup', '5'])
        args = parse_args(['c.py', 'm.pth', '--out', 'r.json', '--frames', '1', '--warmup', '0', '--smoke'])
        self.assertTrue(args.smoke)
        self.assertIsInstance(args.frames, int)

    def test_failed_run_is_saved_without_success_statistics(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'failure.json'
            write_report(path, {'status': 'failed', 'frames': [], 'statistics': None})
            result = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(result['status'], 'failed')
            self.assertIsNone(result['statistics'])


class CompatibilityTests(unittest.TestCase):
    def test_baseline_only_kwargs_do_not_change_outputs(self):
        class Baseline:
            def __init__(self, pc_range, embed_dims=256):
                self.dim = embed_dims

            def forward(self, value, threshold=0.3):
                return value + threshold

        expected = Baseline([]).forward(2)
        changes = install_baseline_compat(Baseline)
        self.assertEqual(len(changes), 2)
        model = Baseline([], match_loss_weight=0.05)
        self.assertEqual(model.forward(2, gamma=1, complement_thr=0.3), expected)
        with self.assertRaises(TypeError):
            model.forward(2, misspelled_argument=1)


class HookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
        except ImportError:
            raise unittest.SkipTest('torch unavailable')
        cls.torch = torch

    def test_hooks_preserve_predictions_reset_per_frame_and_restore(self):
        torch = self.torch

        class Fusion(torch.nn.Module):
            def _compute_score_matrix(self, veh, inf):
                return veh @ inf.t()

            def forward(self, inf, veh):
                return self._compute_score_matrix(veh, inf) @ inf

        module = Fusion()
        veh, inf = torch.ones(3, 4), torch.ones(2, 4)
        expected = module(inf, veh)
        ticks = iter([1.0, 1.002, 2.0, 2.005])
        syncs = []
        original = module._compute_score_matrix
        with FusionTimer(module, lambda: syncs.append(True), lambda: next(ticks)) as timer:
            timer.start_frame()
            actual = module(inf, veh)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(len(timer.calls), 1)
            self.assertAlmostEqual(timer.calls[0]['latency_ms'], 2)
            self.assertEqual(timer.calls[0]['matrix_veh_queries'], 3)
            self.assertEqual(timer.calls[0]['matrix_inf_queries'], 2)
            timer.start_frame()
            module(inf, veh)
            self.assertEqual(len(timer.calls), 1)
            self.assertAlmostEqual(timer.calls[0]['latency_ms'], 5)
        self.assertEqual(module._compute_score_matrix, original)
        self.assertEqual(len(syncs), 4)
        self.assertTrue(torch.equal(module(inf, veh), expected))

    def test_nonfinite_planning_output_fails_validation(self):
        result = [{'planning': {'result_planning': {'sdc_traj': self.torch.tensor([float('nan')])}}}]
        with self.assertRaises(RuntimeError):
            prediction_snapshot(result, self.torch)


if __name__ == '__main__':
    unittest.main(verbosity=2)
