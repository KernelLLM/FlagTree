"""Checks for the fixed TTGIR contract, graph features and cost equation."""
import math
import unittest

from ..bench.cases import cases
from ..v2 import explain, graph, model, score


class ModelTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ir = {(task, layout): text for task, layout, text, _ in cases()}

    def test_single_formula(self):
        p = model._default()
        w = p["weights"]
        for case, text in self.ir.items():
            with self.subTest(case=case):
                x = explain(text)["features"]
                mapped = math.exp(w["lane_gap"] * x["lane_gap"] + w["span_gap"] * x["span_gap"])
                work = max(x["early"], x["dominates"])
                log_amp = 2 * x["D64"] * (w["shared_work"] * work + w["shared_private"] * x["private"])
                expected = p["ref_us"] * (mapped * (1 + math.exp(log_amp)) / 2 + w["tree"] * x["tree"])
                self.assertAlmostEqual(score(text), expected, places=8)

    def test_kernel_name_and_debug_locations(self):
        ir = self.ir["COPY", "D"]
        before = score(ir)
        self.assertEqual(before, model._default()["ref_us"])
        self.assertEqual(score(ir.replace("@copy_k", "@renamed")), before)
        self.assertEqual(score(ir.replace("gpu.barrier", 'gpu.barrier loc("copy.py":7:1)')), before)

    def test_reject_unsupported(self):
        ir = self.ir["COPY", "C"]
        for old, new in (
            ("order = [1, 0]", "order = [0, 1]"),
            ("warpsPerCTA = [1, 4]", "warpsPerCTA = [1, 8]"),
            ('"ttg.num-warps" = 4', '"ttg.num-warps" = 8'),
            ("!tt.ptr<f32>", "!tt.ptr<f16>"),
            ("4096 : i32", "2048 : i32"),
            ("tt.load %3 :", "tt.load %3, %mask :"),
            ("tt.store %1, %4", "tt.store %3, %4"),
            ("gpu.barrier", ""),
            ("gpu.barrier", "gpu.barrier\n    gpu.barrier"),
        ):
            with self.subTest(change=new):
                self.assertIn(old, ir)
                self.assertIsNone(score(ir.replace(old, new)))
        for invalid in (None, b"", "", "module {}", self.ir["COLSUM", "B"].split("^bb0")[0]):
            self.assertIsNone(score(invalid))

    def test_graph_data_and_control_edges(self):
        ops = graph.build(self.ir["ADD1", "B"])["ops"]
        self.assertEqual([op["kind"] for op in ops], ["load", "barrier", "alu", "store"])
        self.assertEqual([op["order"] for op in ops], [[], [0], [1], [1]])
        self.assertEqual([op["data"] for op in ops], [[], [], [0], [2]])
        rms = graph.build(self.ir["RMSNORM", "B"])["ops"]
        self.assertEqual(rms[1]["data"], [0])  # x*x uses one producer
        self.assertEqual(rms[8]["data"], [0, 7])  # x bypasses the reduction
        self.assertEqual(explain(self.ir["RMSNORM", "B"])["features"]["tree"], 0.25)

    def test_store_domination_and_known_tie(self):
        colsum = explain(self.ir["COLSUM", "C"])
        rms = explain(self.ir["COLRMSNORM", "C"])
        softmax = explain(self.ir["COLSOFTMAX", "C"])
        for result, expected in ((colsum, (False, True, True)), (rms, (True, True, False)), (softmax, (False, True,
                                                                                                       False))):
            x = result["features"]
            self.assertEqual((x["early"], x["private"], x["dominates"]), expected)
        self.assertEqual(colsum["time_us"], rms["time_us"])
        self.assertGreater(colsum["time_us"], softmax["time_us"])
