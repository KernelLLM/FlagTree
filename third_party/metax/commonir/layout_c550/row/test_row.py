"""Regression checks for the portable C550 graph and candidate generator."""
from dataclasses import replace
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import Layout, explain, generate, optimize_layout, score, select
from .__main__ import EXAMPLES, LAUNCH, main
from .engine import Event, schedule
from .model import OFFSETS


class RowTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.seed = (EXAMPLES / "l2norm.ttgir").read_text(encoding="utf8")
        cls.pool = generate(cls.seed, **LAUNCH)

    def test_default_selection(self):
        stream = io.StringIO()
        with patch("sys.argv", ["row"]), contextlib.redirect_stdout(stream):
            main()
        result = json.loads(stream.getvalue())
        self.assertEqual(len(result["candidates"]), 18)
        self.assertEqual(result["cost_us"], min(r["cost_us"] for r in result["candidates"]))
        self.assertEqual(result["selected"], dict(v=1, l=32, u=1, stats="none"))

    def test_search_changes_only_header(self):
        self.assertEqual(self.pool[0].ir, self.seed)
        self.assertEqual(sum(c.initial for c in self.pool), 1)
        self.assertEqual(len({c.ir for c in self.pool}), len(self.pool))
        self.assertEqual({c.ir.partition("\n")[2] for c in self.pool}, {self.seed.partition("\n")[2]})
        best = select(self.pool)
        self.assertEqual(best.layout, Layout(1, 32, 1))
        self.assertEqual(best.cost_us, score(best.ir, **LAUNCH))
        renamed = self.seed.replace("@row_l2norm_kernel", "@other")
        self.assertEqual(optimize_layout(renamed, **LAUNCH).layout, best.layout)

    def test_trace_preserves_reuse_and_dependencies(self):
        report = explain(self.seed, cta=0, **LAUNCH)
        self.assertAlmostEqual(report["us"], score(self.seed, **LAUNCH))
        self.assertEqual(report["packets"], 8)
        self.assertEqual(report["windows"], 192)
        product = next(op for op in report["ssa"] if op["name"] == "arith.mulf")
        self.assertEqual(product["args"][0], product["args"][1])
        self.assertEqual(len(product["parents"]), 1)
        timeline = report["timeline"]
        squares = [e for e in timeline if e["op"] == product["id"]]
        self.assertEqual(len(squares), 16)
        self.assertEqual(len({e["parents"] for e in squares}), 4)
        for event in timeline:
            for parent in event["parents"]:
                self.assertLessEqual(timeline[parent]["end"], event["start"])

    def test_exchange_and_memory_demand(self):
        split = next(c for c in self.pool if c.layout == Layout(1, 2, 4))
        report = explain(split.ir, cta=0, **LAUNCH)
        self.assertIn("partial_st", {e["kind"] for e in report["timeline"]})
        self.assertGreater(split.exchange_us, 0)
        self.assertGreater(split.request_us, self.pool[0].request_us)
        self.assertEqual(report["active"], "M")
        self.assertEqual(report["us"], report["request"])

    def test_export_from_ir_without_measurements(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            source = folder / "input.ttgir"
            source.write_bytes(self.seed.encode())
            dest = folder / "prediction"
            argv = ["row", str(source), "--shape", "4194304", "32", "--grid", "131072", "--out", str(dest)]
            with patch("sys.argv", argv), contextlib.redirect_stdout(io.StringIO()):
                main()
                self.assertEqual((dest / "selected.ttgir").read_bytes(), select(self.pool).ir.encode())
                self.assertEqual(len(json.loads((dest / "selection.json").read_bytes())["candidates"]), 18)
                with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                    main()

    def test_protocol_and_refusals(self):
        base = score(self.seed, **LAUNCH)
        self.assertAlmostEqual(score(self.seed, timer="event", **LAUNCH) - base, OFFSETS["event"])
        for change in (dict(grid=4), dict(alignment=8), dict(disjoint=False), dict(timer="unknown"),
                       dict(device="unknown")):
            options = LAUNCH | change
            self.assertIsNone(score(self.seed, **options))
            with self.assertRaises(ValueError):
                generate(self.seed, **options)
        self.assertIsNone(score(self.seed.replace("math.rsqrt", "math.unsupported"), **LAUNCH))

    def test_dependency_and_port_have_different_release_times(self):
        a = Event("first", "alu", (0, ), (), 9, 2)
        b = replace(a, kind="second", warps=(1, ))
        c = replace(a, kind="child", parents=(0, ))
        t = schedule((a, b, c))["events"]
        self.assertEqual([e["start"] for e in t], [0, 2, 9])
        with self.assertRaises(ValueError):
            schedule((replace(a, parents=(1, )), replace(b, parents=(0, ))))


if __name__ == "__main__":
    unittest.main()
