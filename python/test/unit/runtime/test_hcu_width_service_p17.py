"""Paired Normal width service and its existing unified admission entry."""

import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from triton.backends.hcu.layout_opt.models.control import width_service, width_slots
from triton.backends.hcu.layout_opt.models.control.shared_loop_cost import Bounds
from triton.backends.hcu.layout_opt.policy import decision, nonmatrix_width, width_cost


def profile(bandwidth=4096.):
    return dict(partitions=4, caps=dict(compute_units=2, wave_size=64, memory_segment_bytes=32),
                parameters=dict(global_batch_interval=3., global_bandwidth=bandwidth,
                                global_latency=3., local_compute_rate=64.))


def observation(width, copies, compute, resident):
    read = dict(region="f/0.0", mask=None, elements=16, element_bytes=4, segment_bytes=32,
                packets=2 * copies, active=(16, 16), copies=copies,
                active_groups=(2 * copies, 2 * copies), projected_segments=(2 * copies, 2 * copies),
                projected_bytes=(64 * copies, 64 * copies))
    store = read | dict(copies=1, packets=2, active_groups=(2, 2), projected_segments=(2, 2),
                        projected_bytes=(64, 64))
    return dict(width=width, normal=f"normal-{width}", abi=f"abi-{width}", context="same-launch",
                access=dict(logical="same-ssa", sites=[dict(masked=False), dict(masked=False)],
                            layouts=[("projection",), ("projection",)], limits=set(), conversions=0),
                requests=[read, store], read=[True, False], populations=[(16, 16), (16, 16)],
                work={"f/0.0": dict(valu_ns_cu=compute, unclassified_scalar_wave_groups=0,
                                    global_wave_packets=2 * copies + 2, global_payload_bytes=64 * (copies + 1))},
                tree=dict(kind="root", region_id="f/0.0", children=[]), launch_groups=[], local={}, collectives=[],
                resident=dict.fromkeys(("packed", "unpacked"), resident))


class TestNarrowWidthService(unittest.TestCase):
    def test_modular_combiner_requires_unflagged_integer_text(self):
        graph = dict(nodes=[dict(id=2, operation="tt.reduce"), dict(id=3, operation="arith.addi"),
                            dict(id=4, operation="tt.reduce.return"), dict(id=5, operation="tt.return")],
                     blocks=[dict(parent_operation=2, operations=[3, 4])])
        templ = ('module attributes {"ttg.num-warps" = 4 : i32} {\n'
                 '  tt.func public @f(%v: tensor<2xi32>) {\n'
                 '    %r = "tt.reduce"(%v) <{axis = 0 : i32}> ({\n'
                 '    ^bb0(%a: i32, %b: i32):\n'
                 '      %x = arith.addi %a, %b%s : i32\n'
                 '      tt.reduce.return %x : i32\n'
                 '    }) : (tensor<2xi32>) -> i32\n'
                 '    tt.return\n  }\n}')
        self.assertEqual(width_slots.modular_reductions(graph, templ.replace("%s", "")), {2})
        self.assertEqual(width_slots.modular_reductions(graph, templ.replace("%s", " overflow<nsw>")), set())

    def test_strict_gain_covers_different_residency_and_incomplete_batch(self):
        old, new = observation(4, 4, 20., 2), observation(1, 1, 1., 3)
        result = width_service.compare(old, new, profile(), 9)
        self.assertTrue(result["qualifies"])
        self.assertGreater(result["minimum_speedup"], 1.)
        self.assertTrue(all(s["margin_ns"] > 0 for s in result["scenarios"]))
        last = next(s for s in result["scenarios"] if s["quota"] == 3)
        self.assertEqual(last["batches"][0][-1]["ctas"], 1)
        self.assertEqual(last["batches"][1][-1]["ctas"], 3)
        self.assertEqual(last["batches"][1][-1]["hot_ctas"], 2)
        json.dumps(result, allow_nan=False)

    def test_common_link_can_hide_compute_gain(self):
        old, new = observation(4, 1, 20., 2), observation(1, 1, 1., 2)
        result = width_service.compare(old, new, profile(0.125), 1)
        self.assertFalse(result["qualifies"])
        self.assertEqual(result["minimum_speedup"], 1.)
        self.assertEqual([s["delta"] for s in result["scenarios"] if s["mode"] == "overlap"],
                         [[0., 0.], [0., 0.]])

    def test_unpaired_mask_and_loss_of_capacity_are_blocked(self):
        old, new = observation(4, 4, 20., 2), observation(1, 1, 1., 3)
        new["requests"][0]["mask"] = "other-predicate"
        with self.assertRaisesRegex(ValueError, "unpaired-width-mask"):
            width_service.compare(old, new, profile(), 9)
        new["requests"][0]["mask"] = None
        new["resident"]["unpacked"] = 1
        with self.assertRaisesRegex(ValueError, "lost-width-resident"):
            width_service.compare(old, new, profile(), 9)

    def test_partition_tail_keeps_heaviest_feasible_wave_cohort(self):
        rows = [(1, Bounds(16., 16., 16.)), (4, Bounds(0., 0., 0.))]
        self.assertEqual(width_service._compute(rows, 3, 2, 2, 4), [0., 16.])

    def test_common_cta_classes_do_not_hide_a_slow_branch(self):
        old, new = observation(4, 4, 20., 2), observation(1, 1, 1., 3)
        entry = "f/0.0"
        guard = entry + "/scf.if.0"
        active, other = guard + "/0.0", guard + "/1.0"
        root = dict(kind="root", region_id=entry, children=[
            dict(kind="branch", region_id=guard, taken_arm=None, children=[
                dict(kind="sequence", region_id=r, children=[]) for r in (active, other)])])
        groups = [dict(ctas=1, taken={guard: i}) for i in (0, 1)]
        for arm, slow in ((old, 0.), (new, 200.)):
            arm.update(tree=root, launch_groups=groups)
            arm["work"] = {active: arm["work"][entry], other: dict(valu_ns_cu=slow, unclassified_scalar_wave_groups=0,
                                                                   global_wave_packets=0, global_payload_bytes=0)}
            for r in arm["requests"]:
                r["region"] = active
        proof = width_service.compare(old, new, profile(), 2)
        self.assertEqual(proof["launch_groups"], groups)
        self.assertFalse(proof["qualifies"])
        new["launch_groups"] = [dict(ctas=2, taken={guard: 0})]
        with self.assertRaisesRegex(ValueError, "unpaired-width-normal-service"):
            width_service.compare(old, new, profile(), 2)

    def test_real_width_entry_routes_service_without_a_pressure_win(self):
        def row(w):
            return dict(num_warps=w, trial=0, materialized_input_sha256=f"input-{w}",
                        source="unified-event-calendar", admitted=False, comparable=False, blocked=False,
                        rejection="missing-reference-cost", evidence_sources=[])

        base, cand = row(4), row(1)
        opts = SimpleNamespace(num_warps=4, layout_analytic_width_secondary=True, layout_analytic_width_issue=True)
        pool = dict(admitted=[], decisions=[cand], reference=(4, 0), uncovered=[(1, 0)], reference_identity={})
        report = dict(layout_opt_policy=decision.UNIFIED_V2, unified_baseline=base,
                      fixed_program=dict(grid=[9, 1, 1], execution_context_sha256="same-launch"),
                      unified_event_evidence=[cand], unified_rows=[base, cand])
        decision.begin(report)
        facts = {4: observation(4, 4, 20., 2), 1: observation(1, 1, 1., 3)}

        def observe(r, *args):
            width = r["num_warps"]
            arm = facts[width]
            return dict(width=width, shared=0, resident=1, normal_sha256=arm["normal"],
                        normal_with_abi_sha256=arm["abi"], program=[], _nonmatrix=arm)

        def observe_narrow(arm, raw, *args):
            return raw

        with (patch.object(width_cost, "_observe", observe), patch.object(width_cost, "physical_profile", lambda _: profile()),
              patch.object(width_cost, "compare", lambda *_: 1.),
              patch.object(nonmatrix_width, "_observe_narrow", observe_narrow)):
            result = width_cost.refine(pool, report, opts, (9, 1, 1), None, None, None)
        item, = result["admitted"]
        self.assertTrue(decision._width_proof(report, item))
        self.assertEqual(report["width_cost"]["candidates"][0]["original_pressure_ratio"], 1.)
        self.assertEqual(item["source"], width_cost.POLICY)
        self.assertFalse(item["whole_kernel_time"])
