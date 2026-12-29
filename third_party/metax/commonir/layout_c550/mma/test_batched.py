import unittest

from . import batched


class TestBatchedState(unittest.TestCase):

    def test_integer_waves_and_carried_dots(self):
        case = batched.estimate("vb4kg2_m1n4", 4, 2048)
        self.assertEqual(case["shared_bytes"], 53248)
        self.assertEqual(case["waves"], 3)
        self.assertEqual(case["carried_dots"], (202, 225))
        self.assertGreater(case["service_us"], 0)
        self.assertGreater(case["backedge_us"], 0)
        self.assertLess(case["no_wait_us"], case["time_us"])
        short = batched.estimate("vb4kg2_m1n4", 4, 64)
        self.assertAlmostEqual(case["backedge_us"] / short["backedge_us"], 127 / 3)

    def test_ties(self):
        pool = batched.generate(4, 2048)
        self.assertEqual(len({row["tag"] for row in pool}), 27)
        self.assertEqual([r["tag"] for r in pool[:2]], ["vb4kg2_m1n4", "vb4kg4_m1n4"])
        self.assertEqual(pool[0]["time_us"], pool[1]["time_us"])
        self.assertLess(pool[1]["time_us"], pool[2]["time_us"])

    def test_wave_costs(self):
        for length in batched.LENGTHS:
            for batch in (1, 4, 13):
                pool = batched.generate(batch, length)
                times = [r["time_us"] for r in pool]
                self.assertEqual(times, sorted(times))
                for r in pool:
                    self.assertEqual(r["time_us"], 1 + r["waves"] * (r["service_us"] + r["backedge_us"]))

    def test_domain(self):
        for b, t in ((0, 64), (14, 2048), (4, 16), (4, 512.0)):
            with self.assertRaises(ValueError):
                batched.generate(b, t)
        with self.assertRaises(ValueError):
            batched.score("module {}", 4, 2048)
