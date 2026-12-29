"""Check arithmetic, panel boundaries and the separate sensitivity ranking."""
import unittest
from dataclasses import replace
from . import attention, smem
from .__main__ import rank


class ProfileTests(unittest.TestCase):

    def test_attention_lengths(self):
        self.assertEqual(len(set(attention.LAYOUTS.values())), 28)
        layout = attention.LAYOUTS["v17"]
        r = attention.explain(layout, 64, 448)
        self.assertAlmostEqual(r["time_us"], r["fixed_us"] + 7 * r["tile_us"])
        self.assertLess(r["time_us"], attention.explain(attention.LAYOUTS["v14"], 64, 448)["time_us"])
        self.assertEqual(attention.explain(layout, 64, 64)["fixed_us"], r["fixed_us"])
        with self.assertRaises(ValueError):
            attention.explain(replace(layout, vec_k=1), 64, 448)

    def test_reduction_partition(self):
        self.assertEqual(len(smem.LAYOUTS), 22)
        r = smem.explain(smem.ORIGINAL, 3, 48)
        self.assertEqual((r["capacity"], r["exchange_steps"]), (2, 260))
        self.assertAlmostEqual(r["time_us"], r["baseline_us"])
        layout = smem.Layout(4, 4)
        row = smem.explain(layout, 78, 96)
        self.assertGreater(row["time_us"], row["baseline_us"])
        self.assertEqual(row, smem.explain(replace(layout, reverse=True), 78, 96))
        self.assertEqual(len({tuple(l.aliases()) for l in smem.LAYOUTS}), 22)

    def test_reject_unverified_shapes_and_ir(self):
        for fn, args in [(attention.explain, (attention.LAYOUTS["v0"], 65, 64)), (attention.score, ("tt.dot", 64, 448)),
                         (smem.explain, (smem.ORIGINAL, 3, 49)), (smem.Layout, (2, 3)),
                         (smem.score, ("tt.reduce", 3, 48))]:
            with self.subTest(fn=fn), self.assertRaises(ValueError):
                fn(*args)

    def test_layout_ranking(self):
        for name, args, size in (("attention", (64, 448), 28), ("smem", (78, 96), 22)):
            rows = rank(name, *args)
            self.assertEqual(len(rows), size)
            self.assertEqual(len({r["tag"] for r in rows}), size)
            times = [r["time_us"] for r in rows]
            self.assertEqual(times, sorted(times))
        with self.assertRaises(ValueError):
            rank("unknown", 64, 448)
