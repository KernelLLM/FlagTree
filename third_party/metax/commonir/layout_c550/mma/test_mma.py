import unittest

from . import estimate, generate, score
from .graph import GRAPH


class TestMMA(unittest.TestCase):

    def test_full_panel_and_fragment_replication(self):
        pool = generate(length=2048)
        self.assertEqual(len({row["tag"] for row in pool}), 15)
        for row in pool:
            orientation = row["tag"].split("_")[1]
            self.assertEqual(row["mma_per_warp_step"], {"m4n1": 80, "m2n2": 44, "m1n4": 26}[orientation])
            self.assertAlmostEqual(row["time_us"], 1 + max(row["terms_us"].values()))
        self.assertEqual(pool[0]["tag"], "vb4_m1n4")
        self.assertGreater(pool[0]["time_us"], 0)

    def test_replication_preserves_global_traffic(self):
        native = estimate("v4_m4n1", 64)["terms_us"]
        changed = estimate("v4_m1n4", 64)["terms_us"]
        for key in ("request", "memory"):
            self.assertEqual(native[key], changed[key])
        self.assertLess(changed["chain"], native["chain"])
        self.assertLess(changed["matrix"], native["matrix"])
        logical = [estimate("v4_" + layout, 64, physical=False) for layout in ("m4n1", "m2n2", "m1n4")]
        self.assertEqual(len({r["time_us"] for r in logical}), 1)

    def test_state_dependencies(self):
        ready = {"state"}
        for node in GRAPH:
            self.assertNotIn(node.id, ready)
            self.assertTrue(set(node.deps) <= ready)
            self.assertIn(node.when, {"start", "step", "next"})
            ready.add(node.id)
        self.assertIn("226", ready)

    def test_fail_closed(self):
        for length in (16.0, 32, 2049):
            with self.assertRaises(ValueError):
                estimate("v4_m4n1", length)
        with self.assertRaises(ValueError):
            estimate("v4_m1n8", 2048)
        with self.assertRaises(ValueError):
            score("module {}", 2048)
