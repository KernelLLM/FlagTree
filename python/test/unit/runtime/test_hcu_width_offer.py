"""The narrow width producer keeps weak evidence outside the proposal queue."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from test_hcu_width_service_p17 import observation, profile
from triton.backends.hcu.layout_opt.models.control import width_service
from triton.backends.hcu.layout_opt.policy import decision, nonmatrix_width, width_cost


class TestNarrowWidthOffer(unittest.TestCase):
    def test_a_tie_with_gain_is_distinct_from_equivalence_and_loss(self):
        old = observation(4, 1, 20., 2)
        for work, direction in ((1., "weak"), (5., "equivalent"), (6., "uncertain")):
            with self.subTest(direction=direction):
                result = width_service.compare(old, observation(1, 1, work, 2), profile(0.125), 1)
                self.assertEqual(result["dominance"], direction)
                self.assertEqual(result["minimum_speedup"], 1.)
                self.assertFalse(result["qualifies"])

    def test_weak_offer_is_bound_to_original_width_and_review_continues(self):
        def row(width):
            return dict(num_warps=width, trial=0, materialized_input_sha256=f"input-{width}",
                        source="unified-event-calendar", admitted=False, comparable=False, blocked=False,
                        rejection="missing-reference-cost", evidence_sources=["original"])

        base, weak, wider = [row(width) for width in (4, 1, 8)]
        options = SimpleNamespace(num_warps=4, layout_analytic_width_secondary=True, layout_analytic_width_issue=True,
                                  layout_analytic_width_nonmatrix=True)
        pool = dict(admitted=[], decisions=[weak, wider], reference=(4, 0), uncovered=[(1, 0), (8, 0)],
                    reference_identity={})
        report = dict(layout_opt_policy=decision.UNIFIED_V2, unified_baseline=base,
                      unified_event_evidence=[weak, wider], unified_rows=[base, weak, wider])
        decision.begin(report)
        facts = {4: observation(4, 1, 20., 2), 1: observation(1, 1, 1., 2), 8: observation(8, 1, 20., 2)}

        def observe(candidate, *args):
            width = candidate["num_warps"]
            arm = facts[width]
            return dict(width=width, shared=0, resident=1, normal_sha256=arm["normal"],
                        normal_with_abi_sha256=arm["abi"], program=[], _nonmatrix=arm)

        with (patch.object(width_cost, "_observe", observe),
              patch.object(width_cost, "physical_profile", return_value=profile(0.125)),
              patch.object(width_cost, "compare", return_value=None),
              patch.object(nonmatrix_width, "_observe_narrow", side_effect=lambda arm, raw, *args: raw),
              patch.object(nonmatrix_width, "review", return_value=[]) as review_wider):
            result = width_cost.refine(pool, report, options, (1, 1, 1), None, None, None)
        self.assertIs(result, pool)
        review_wider.assert_called_once()
        checks = report["width_cost"]["nonmatrix_review"]["checks"]
        check, = checks
        self.assertFalse(check["accepted"])
        self.assertFalse(check["paired_service"]["qualifies"])
        self.assertEqual(check["weak_offer"], dict(
            num_warps=1, trial=0, source=width_cost.POLICY, admitted=False, comparable=True, blocked=False,
            rejection=None, pressure_ratio=1., evidence_sources=["original", width_cost.POLICY],
            materialized_input_sha256="input-1", baseline_normal_sha256="normal-4",
            normal_projection_sha256="normal-1", width_reference_abi="abi-4", width_candidate_abi="abi-1",
            comparison_kind="conditional-resource", whole_kernel_time=False))
        candidate = report["width_cost"]["candidates"][0]
        self.assertFalse(candidate["admitted"])
        self.assertEqual(candidate["materialized_input_sha256"], check["weak_offer"]["materialized_input_sha256"])
