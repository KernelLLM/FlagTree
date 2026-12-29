"""Pure static Wave cost and supply tests. No installed backend or device is required."""

import importlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


# Import the backend Python sources without importing the native Triton extension.
backend = ModuleType("_hcu_wave_cost_test_backend")
backend.__path__ = [str(Path(__file__).resolve().parents[4] / "third_party/hcu/backend")]
sys.modules[backend.__name__] = backend
cost = importlib.import_module(".layout_wave_cost", backend.__name__)
supply = importlib.import_module(".layout_wave_supply", backend.__name__)
envelope = importlib.import_module(".layout_issue_envelope", backend.__name__)


def estimate(nominal, eight_trip, basis="test"):
    return cost.WaveCost(basis, (("nominal", nominal), ("eight-trip", eight_trip)))


def resources():
    values = dict(compute_units=16, register_allocation_words_per_wave=256, max_ctas_per_cu=8,
                  max_waves_per_cu=32, register_words_per_cu=65536, shared_allocation_bytes_per_cta=256,
                  shared_bytes_per_cu=65536)
    return {"hardware_profile": {"resources": {key: {"value": value} for key, value in values.items()},
                                 "wave_size": 64}, "compute_partitioning": {"count": 4}}


def records(key, prices, payload, *, tag=None):
    work = dict(global_payload_bytes=payload, shuffle_bytes=0, lds_bytes=0, barriers=0)
    score = dict(available=True, input_sha256=tag or str(key), service_demand_ns=prices[0],
                 eight_trip_demand_ns=prices[1], per_cta=work, eight_trip_per_cta=work,
                 repeated_read_bytes_per_cta=0, eight_trip_repeated_read_bytes_per_cta=0,
                 assumptions=[], wave_exposure={"partition_service_ns": 20})
    structural = dict(nominal_ns=prices[0], eight_trip_ns=prices[1], exposure=score["wave_exposure"],
                      **{name: score[name] for name in (
                          "input_sha256", "per_cta", "eight_trip_per_cta",
                          "repeated_read_bytes_per_cta", "eight_trip_repeated_read_bytes_per_cta")})
    pressure = dict(num_warps=key[0], input_sha256=score["input_sha256"], pressure_available=True,
                    shared_candidates={"current_attributes": 0}, packed_words_per_thread=16,
                    unpacked_words_per_thread=16)
    return score, structural, pressure


class WaveCostTests(unittest.TestCase):

    def test_worst_priced_scenario_resolves_the_strict_boundary(self):
        reference = estimate(110, 220)
        result = cost.compare_costs(reference, estimate(90, 200))
        self.assertTrue(result.comparable)
        self.assertFalse(result.qualifies)
        self.assertEqual(result.minimum_speedup, 1.10)
        self.assertEqual(result.reason, "below-adoption-margin")
        self.assertTrue(cost.compare_costs(reference, estimate(90, 199)).qualifies)

    def test_missing_invalid_and_mismatched_evidence_are_distinct(self):
        reference = estimate(100, 110)
        self.assertEqual(cost.compare_costs(estimate(None, 110), reference).reason, "missing-reference-cost")
        self.assertEqual(cost.compare_costs(reference, estimate(None, 70)).reason, "missing-candidate-cost")
        for value in (0, -1, math.inf, -math.inf, math.nan, True, 10**1000):
            with self.subTest(value=value):
                candidate = estimate(value, 70)
                self.assertEqual(cost.compare_costs(reference, candidate).reason, "invalid-candidate-cost")
                self.assertIsNone(candidate.report_scenarios_ns[0][1])
        self.assertEqual(cost.compare_costs(reference, estimate(70, 70, "other")).reason,
                         "incomparable-cost-basis")
        reversed_prices = cost.WaveCost("test", tuple(reversed(reference.scenarios_ns)))
        self.assertEqual(cost.compare_costs(reference, reversed_prices).reason, "incomparable-cost-scenarios")
        repeated = cost.WaveCost("test", (("nominal", 10), ("nominal", 10)))
        self.assertEqual(cost.compare_costs(reference, repeated).reason, "invalid-scenarios-candidate-cost")
        for threshold in (0, math.inf, math.nan):
            with self.assertRaises(ValueError):
                cost.compare_costs(reference, estimate(70, 70), threshold)

    def test_extreme_ratio_cannot_qualify(self):
        result = cost.compare_costs(estimate(1e308, 100), estimate(5e-324, 70))
        self.assertEqual(result.reason, "invalid-scenario-speedup")
        self.assertFalse(result.qualifies)

    def test_incomplete_quote_can_only_supply_a_rejection(self):
        policy = cost.DEFAULT_ADMISSION
        reference = estimate(110, None)
        just_below = math.nextafter(100., 0.)
        for price, rejects in ((math.nextafter(just_below, 0.), False), (just_below, True), (100, True),
                               (math.nextafter(100, math.inf), True), (None, False),
                               (True, False), (math.nan, False)):
            with self.subTest(price=price):
                candidate = estimate(price, 80)
                comparison = policy.compare(reference, candidate)
                self.assertFalse(comparison.comparable)
                self.assertFalse(comparison.qualifies)
                self.assertEqual(policy.rejects_quote(reference, candidate, comparison), rejects)
        for candidate in (estimate(100, 80, "other"),
                          cost.WaveCost("test", (("eight-trip", 80), ("nominal", 100)))):
            self.assertFalse(policy.rejects_quote(reference, candidate, policy.compare(reference, candidate)))

    def test_partial_price_preserves_out_of_range_ratio_rejection(self):
        policy = cost.DEFAULT_ADMISSION
        for before, after, rejects in ((5e-324, 1e308, True), (1e308, 5e-324, False)):
            reference = estimate(before, 200)
            candidate = estimate(after, 100)
            comparison = policy.compare(reference, candidate)
            self.assertEqual(comparison.reason, "invalid-scenario-speedup")
            self.assertEqual(policy.rejects_quote(reference, candidate, comparison), rejects)

    def test_supported_ratio_and_calendar_limit_use_the_strict_margin(self):
        policy = cost.DEFAULT_ADMISSION
        self.assertTrue(policy.rejects_speedup(math.nextafter(cost.MINIMUM_SPEEDUP, 0.)))
        self.assertTrue(policy.rejects_speedup(cost.MINIMUM_SPEEDUP))
        self.assertFalse(policy.rejects_speedup(math.nextafter(cost.MINIMUM_SPEEDUP, math.inf)))
        for unknown in (None, math.inf, math.nan):
            self.assertFalse(policy.rejects_speedup(unknown))
        # 110 / 1.1 rounds one float below 100 before the outward step.
        self.assertEqual(policy.calendar_limit_ns(110.), 100.)
        self.assertEqual(policy.calendar_limit_ns(1.1), math.nextafter(1., math.inf))
        self.assertEqual(policy.calendar_limit_ns(5e-324), math.nextafter(5e-324 / cost.MINIMUM_SPEEDUP, math.inf))
        for invalid in (None, 0, -1, math.nan, math.inf, True):
            self.assertEqual(policy.calendar_limit_ns(invalid), 0.)

    def test_stable_order_compares_worst_case_then_primary_then_identity(self):
        candidates = [(90, 1.20, (4, 1)), (80, 1.19, (4, 2)), (90, 1.20, (2, 0)),
                      (85, 1.20, (4, 3))]
        rank = lambda row: cost.stable_cost_key(row[0], conservative_speedup=row[1], tie_break=row[2])
        expected = [(4, 3), (2, 0), (4, 1), (4, 2)]
        self.assertEqual([row[2] for row in sorted(candidates, key=rank)], expected)
        self.assertEqual([row[2] for row in sorted(reversed(candidates), key=rank)], expected)
        with self.assertRaises(ValueError):
            cost.stable_cost_key(math.nan)
        with self.assertRaises(ValueError):
            cost.stable_cost_key(10, conservative_speedup=math.inf)


class NativeSupplyTests(unittest.TestCase):
    reference = (4, 0)
    candidate = (4, 1)

    def evaluate(self, rows, envelopes, *, threshold=1.10):
        trials = {key: row[0] for key, row in rows.items()}
        waves = {key: row[1] for key, row in rows.items()}
        footprints = {key: row[2] for key, row in rows.items()}

        def comparison(before, after):
            self.assertEqual(before, self.reference)
            return envelopes.get(after), None

        picks, evidence = supply.select_wave_supply(
            trials, waves, footprints, self.reference, (1, 1, 1), resources(), comparison=comparison,
            shared_traffic=True, admit_physical_ties=True, minimum_nominal_speedup=threshold, retain_admission=True)
        policy = "traffic-tie-issue"
        return picks[policy], evidence[policy]

    def test_candidate_price_and_physical_envelope_are_independent(self):
        rows = {self.reference: records(self.reference, (110, 220), 100),
                self.candidate: records(self.candidate, (80, 200), 80)}
        picked, report = self.evaluate(rows, {self.reference: 1, self.candidate: 1})
        self.assertIsNone(picked)
        self.assertEqual(report["candidate_admission"][0]["rejected"], ["nominal-or-loop-advantage-below-minimum"])
        rows[self.candidate] = records(self.candidate, (80, 180), 80)
        picked, report = self.evaluate(rows, {self.reference: 1, self.candidate: 0.99})
        self.assertIsNone(picked)
        blocked = report["candidate_admission"][0]
        self.assertTrue(blocked["cost_comparable"])
        self.assertGreater(blocked["nominal_scenario_minimum_speedup"], 1.10)
        self.assertEqual(blocked["rejected"], ["shared-scenarios-regression"])
        picked, report = self.evaluate(rows, {self.reference: 1, self.candidate: 1})
        self.assertEqual((picked["num_warps"], picked["trial"]), self.candidate)
        self.assertEqual(report["candidate_admission"][0]["reference_scenarios_ns"], (("nominal", 110),
                                                                                      ("eight-trip", 220)))

    def test_shared_envelope_tolerance_is_not_the_strict_gain_threshold(self):
        rows = {self.reference: records(self.reference, (110, 220), 100),
                self.candidate: records(self.candidate, (80, 180), 80)}
        floor = 1 - 1e-12
        for endpoint, accepted in ((math.nextafter(floor, 0.), False), (floor, True),
                                   (math.nextafter(floor, math.inf), True)):
            with self.subTest(endpoint=endpoint):
                picked, evidence = self.evaluate(rows, {self.reference: 1, self.candidate: endpoint})
                self.assertEqual(picked is not None, accepted)
                self.assertEqual(evidence["candidate_admission"][0]["rejected"],
                                 [] if accepted else ["shared-scenarios-regression"])
        rows[self.candidate] = records(self.candidate, (80, 200), 80)
        _, evidence = self.evaluate(rows, {self.reference: 1, self.candidate: 0.})
        self.assertEqual(evidence["candidate_admission"][0]["rejected"],
                         ["nominal-or-loop-advantage-below-minimum", "shared-scenarios-regression"])

    def test_invalid_alternative_keeps_work_and_capacity_vetoes_without_changing_other_prices(self):
        rows = {self.reference: records(self.reference, (110, 220), 100),
                self.candidate: records(self.candidate, (80, 180), 80)}
        bounds = {self.reference: 1, self.candidate: 1.01}
        before, original = self.evaluate(rows, bounds)
        extra = (2, 0)
        expanded = {extra: records(extra, (math.nan, 175), 120), **rows}
        after, observed = self.evaluate(expanded, bounds)
        self.assertEqual(after, before)
        invalid, undisturbed = observed["candidate_admission"]
        self.assertEqual(undisturbed, original["candidate_admission"][0])
        self.assertFalse(invalid["cost_comparable"])
        self.assertIn("invalid-candidate-cost", invalid["rejected"])
        self.assertIn("per-CTA-demand-increases", invalid["rejected"])
        self.assertIn("lost-issue-partitions", invalid["rejected"])
        json.dumps(observed, allow_nan=False)

    def test_invalid_reference_and_missing_envelope_fall_back(self):
        rows = {self.reference: records(self.reference, (math.inf, 220), 100),
                self.candidate: records(self.candidate, (80, 180), 80)}
        pick, report = self.evaluate(rows, {})
        self.assertIsNone(pick)
        self.assertEqual(report["cost_reason"], "invalid-reference-cost")
        rows[self.reference] = records(self.reference, (110, 220), 100)
        pick, report = self.evaluate(rows, {self.reference: 1, self.candidate: math.nan})
        self.assertIsNone(pick)
        row = report["candidate_admission"][0]
        self.assertFalse(row["cost_comparable"])
        self.assertIsNone(row["envelope_speedup"])
        self.assertIn("missing-shared-scenario-cost", row["rejected"])
        json.dumps(report, allow_nan=False)

    def test_unbound_envelope_removes_only_the_affected_candidate(self):
        extra = (4, 2)
        rows = {self.reference: records(self.reference, (110, 220), 100),
                self.candidate: records(self.candidate, (80, 180), 80),
                extra: records(extra, (70, 150), 70)}
        branch = {"num_warps": 4, "report": {"trials": [
            {"trial": key[1], "ir_legal": True, "structural_score": row[0]} for key, row in rows.items()]}}

        def curves(candidates, grid, profile):
            if extra in candidates:
                raise ValueError("unbound endpoint")
            return {key: [key, key] for key in candidates}

        with patch.object(envelope, "shared_traffic_curves", side_effect=curves), patch.object(
                envelope, "minimum_traffic_speedup", return_value=(1.01, (1, 1))):
            picks, evidence = supply.freeze_native_supply(
                [branch], 4, (1, 1, 1), resources(), lambda *key: rows[key][2],
                shared_traffic=True, admit_physical_ties=True, retain_admission=True)
        policy = "traffic-tie-issue"
        self.assertEqual(picks[policy]["trial"], self.candidate[1])
        good, bad = evidence[policy]["candidate_admission"]
        self.assertTrue(good["cost_comparable"])
        self.assertFalse(bad["cost_comparable"])
        self.assertIn("missing-shared-scenario-cost", bad["rejected"])


if __name__ == "__main__":
    unittest.main()
