"""Regression tests for the direct per-width Wave budgets."""

from importlib import import_module
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class DirectBudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[4]
        directory = root / "third_party/hcu/backend/wave_generator"
        with patch.object(sys, "path", [str(directory), *sys.path]):
            cls.worker = import_module("live_widths")

    def test_direct_budget_per_width(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, FLAGTREE_LAYOUT_TUNING_PASS="wave-unified-ttgir"):
            root = Path(directory)
            for w in (2, 4):
                (root / f"w{w}.ttgir").write_text("ordinary")
            for budget in ((), (5, 5), (1, 4), (4, 4), (3, 7), (12, 1)):
                k, x = budget or (5, 5)
                def freeze(options, width, head, *modules):
                    self.assertEqual((options.k, options.x), (k, x))
                    self.assertFalse(options.online_checkpoint)
                    self.assertIsNone(options.solve_seconds)
                    self.assertEqual(options.rank_state_budget, self.worker.PREFIX_RANK_STATES)
                    return [head], {"ranks_exact": True}
                with patch.object(self.worker, "freeze_width", side_effect=freeze) as calls:
                    self.worker.generate(root, None, [2, 4], wave_budget=budget)
                    self.assertEqual(calls.call_count, 2)
                report = self.worker.read(root / "generated.json")
                for item in report["widths"].values():
                    self.assertEqual((item["k"], item["x"]), (k, x))
                    self.assertNotIn("prefix_stages", item)

    def test_failed_search_preserves_only_ordinary(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, FLAGTREE_LAYOUT_TUNING_PASS="wave-unified-ttgir"):
            root = Path(directory)
            (root / "w4.ttgir").write_text("ordinary")
            with patch.object(self.worker, "freeze_width", side_effect=ValueError("writeback")) as calls:
                self.worker.generate(root, None, [4], wave_budget=(10, 3))
                self.assertEqual(calls.call_count, 1)
            report = self.worker.read(root / "generated.json")
            self.assertEqual([v["proposal_role"] for v in report["rows"]["4"]], ["t0"])
            self.assertEqual(report["widths"]["4"]["state"], "fallback")

    def test_invalid_budgets(self):
        for budget in ((0, 5), (2, -1), (1, True), (1,), (2, 3, 4)):
            with self.assertRaises(ValueError):
                self.worker.effective_wave_budget("wave-unified-ttgir", wave_budget=budget)

    def test_legacy_worker_keeps_existing_time_limits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "w4.ttgir").write_text("ordinary")
            with patch.dict(os.environ, FLAGTREE_LAYOUT_TUNING_PASS="wave-unified"):
                with patch.object(self.worker, "freeze_width", return_value=([], {"ranks_exact": True})) as freeze:
                    self.worker.generate(root, None, [4], wave_budget=(1, 4))
                options = freeze.call_args.args[0]
                self.assertEqual((options.k, options.x), (16, 12))
                self.assertTrue(options.online_checkpoint)
                self.assertEqual(options.solve_seconds, 15.0)
                self.assertFalse(hasattr(options, "rank_state_budget"))

if __name__ == "__main__":
    unittest.main()
