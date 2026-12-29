"""Standard-library regression tests for diagnostic-only data."""
from collections import Counter
import csv
import json
from statistics import mean
import unittest

from ..bench import diagnose
from ..bench.__main__ import replay, summary
from ..bench.cases import DATA


class BenchTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.rows, cls.folds, cls.windows = replay()

    def test_replay(self):
        with (DATA / "timings.csv").open(encoding="utf-8", newline="") as f:
            archived = {(r["task"], r["layout"]): r for r in csv.DictReader(f)}
        self.assertEqual(len(archived), 72)
        for r in self.rows:
            expected = archived.pop((r["task"], r["layout"]))
            measured = mean(float(expected[k]) for k in ("b1_us", "b2_us"))
            self.assertAlmostEqual(r["measured_us"], measured)
            for key in ("heldout_us", "frozen_us"):
                self.assertAlmostEqual(r[key], float(expected["expected_" + key]), delta=1e-8)
            self.assertAlmostEqual(r["frozen_us"], r["read_us"] + r["write_us"] + r["path_us"])
        self.assertFalse(archived)
        self.assertAlmostEqual(summary(self.rows)["task_holdout"]["mape_pct"], 4.08371102)

    def test_heldout_selection(self):
        results = summary(self.rows)
        self.assertEqual(results["task_holdout"]["within_10pct"], 67)
        self.assertEqual(results["task_holdout"]["worst_case"], "COLSUM_C")
        self.assertAlmostEqual(results["heldout_top1"]["mean_regret_pct"], 3.70774319)
        self.assertAlmostEqual(results["heldout_top1"]["max_regret_pct"], 15.72171438)
        self.assertEqual(results["heldout_top4_set"]["max_regret_pct"], 0.0)

    def test_byte_owners(self):
        # Independently expand all lane coordinates for each of the nine layouts.
        for key, windows in self.windows.items():
            family, split = divmod("ABCDEFGHI".index(key), 3)
            tr, tc, v = ((16, 4, 2), (8, 8, 2), (16, 4, 4))[family]
            wc = 2**split
            expected = {}
            for warp in range(4):
                for lane in range(64):
                    for row in range(warp // wc * tr + lane // tc, 64, tr * (4 // wc)):
                        for j in range((warp % wc * tc + lane % tc) * v, 64, tc * wc * v):
                            for b in range(4 * v):
                                expected[(64 * row + j) * 4 + b] = warp
            actual, d64 = {}, []
            self.assertEqual([x["offset"] for x in windows], list(range(0, 16384, 64)))
            for x in windows:
                counts = Counter()
                b = x["offset"]
                for owner, start, end in x["spans"]:
                    self.assertEqual(start, b)
                    self.assertGreater(end, start)
                    counts[owner] += end - start
                    actual.update(dict.fromkeys(range(start, end), owner))
                    b = end
                self.assertEqual(b, x["offset"] + 64)
                self.assertEqual(tuple(sorted(counts)), x["writers"])
                d64.append(1 - sum((n / 64)**2 for n in counts.values()))
            self.assertEqual(actual, expected)
            self.assertEqual({r["D64"] for r in self.rows if r["layout"] == key}, {mean(d64)})

    def test_local_chains(self):
        self.assertEqual(len(self.folds), 72)
        for r in self.rows:
            folds = [f for f in self.folds if f["case"] == r["case"]]
            task = r["task"]
            expected = [] if task in ("COPY", "ADD1") else ["arith.addf"]
            if "SOFTMAX" in task:
                expected.insert(0, "arith.maximumf")
            self.assertEqual([f["combiner"] for f in folds], expected)
            self.assertEqual(len({f["op_id"] for f in folds}), len(folds))
            for f in folds:
                self.assertEqual(f["g"] * (1 + f["s"]), 16)
                self.assertEqual(f["D_I"], 4 * f["g"] * f["s"])
                if not f["s"]:
                    self.assertEqual((f["R_L"], f["R_I"]), (0, 0))
        costs = {f["case"]: (f["R_L"], f["R_I"], f["D_I"]) for f in self.folds}
        self.assertEqual(costs["COLSUM_E"], (3, 3, 48))
        self.assertEqual(costs["COLSUM_F"], (7, 1, 56))
        self.assertEqual(costs["COLSUM_A"], (0, 0, 0))
        self.assertEqual(costs["COLSUM_C"], costs["COLRMSNORM_C"])

    def test_profile_and_scope(self):
        profile = json.loads((DATA.parent / "profile.json").read_bytes())
        self.assertIsNone(profile["unit"])
        for f in self.folds:
            self.assertEqual(profile["instructions"][f["combiner"]], {"dep_latency": None, "issue_interval": None})
        self.assertIsNone(diagnose("invalid IR"))
        self.assertIsNone(diagnose(None))
