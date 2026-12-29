"""Boundary cases for matrix region comparison and its production selector."""

from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest


package = ModuleType("matrix_cost_test_backend")
package.__path__ = [str(Path(__file__).resolve().parents[4] / "third_party/hcu/backend")]
sys.modules[package.__name__] = package

from matrix_cost_test_backend import layout_matrix_cost as matrix
from matrix_cost_test_backend import layout_unified_scoring as selector
from matrix_cost_test_backend.layout_wave_cost import WaveCost, compare_costs


def row(trial, predicted=None):
    return dict(num_warps=4, trial=trial, input_sha256=f"projection-{trial}",
                materialized_input_sha256=f"normal-{trial}",
                scenarios=[dict(profile_sha256="scheduled", predicted_ns=predicted)])


class RegionTests(unittest.TestCase):
    def test_equal_work_in_equal_scenarios_is_one(self):
        region = {(): (10, 80), ("route",): (3, 24)}
        for endpoint in (0, 1):
            price, _ = matrix.compare_region_bounds(region, region, endpoint, endpoint)
            self.assertEqual(price.minimum_speedup, 1.)
        independent, _ = matrix.compare_region_bounds(region, region)
        self.assertEqual(independent.minimum_speedup, .125)

    def test_worst_optional_and_zero_trip_keep_separate(self):
        factors = {"entry/0.0/scf.for.0/0.0": 0, "entry/0.0/scf.for.1/0.0": None}
        reference = matrix.group_regions({"entry/0.0": (100, 100), "entry/0.0/scf.for.0/0.0": (1, 1),
                                          "entry/0.0/scf.for.1/0.0": (80, 80)}, factors)
        candidate = matrix.group_regions({"entry/0.0": (75, 75), "entry/0.0/scf.for.0/0.0": (100, 100),
                                          "entry/0.0/scf.for.1/0.0": (100, 100)}, factors)
        price, _ = matrix.compare_region_bounds(reference, candidate)
        self.assertEqual(price.minimum_speedup, .8)
        self.assertFalse(price.qualifies)
        missing, reason = matrix.compare_region_bounds({(): (100, 100)}, candidate)
        self.assertIsNone(missing)
        self.assertEqual(reason, "no-positive-reference-lower-bound")

    def test_cfg_and_nested_static_tail_scope(self):
        outer = {"kind": "cf.cond_br", "region": "f/0.0", "successors": [1, 2], "scalar_expression_available": True}
        branch = {"kind": "scf.if", "region": "f/0.1", "exact_condition": False}
        loop = {"kind": "scf.for", "region": "f/0.1/scf.if.0/1.0", "exact_trips": 4}
        weights = matrix.control_contract(dict(cfg=[outer], structured_control=[branch, loop]))
        groups = matrix.group_regions({"f/0.0": (1, 1), "f/0.1/scf.if.0/0.0": (20, 20),
            "f/0.1/scf.if.0/1.0/scf.for.0/0.0": (2, 5)}, weights)
        self.assertEqual(groups, {(): (1, 1), ("f/0.1",): (8, 20)})
        with self.assertRaisesRegex(ValueError, "unproved CFG successor flow"):
            matrix.control_contract(dict(cfg=[outer | {"successors": [0, 2]}], structured_control=[]))
        with self.assertRaisesRegex(ValueError, "unproved symbolic CFG"):
            matrix.control_contract(dict(cfg=[outer | {"scalar_expression_available": False}], structured_control=[]))

    def test_static_nonfinite_cost_is_refused(self):
        with self.assertRaises(ValueError):
            matrix.group_regions({"entry/0.0": (2., float("inf"))}, {})

    def test_matrix_lds_and_long_carry_need_same_graph_and_phase(self):
        dots = [dict(service="bf16_f32_16x16x16", chain_services=16, services_per_cta=64,
                     groups_per_wave=4, direct_accumulator_carry=True)]
        bound = dict(normal_matrix_inventory_proved=True, has_lds_phases=True, width=4,
                     scratch_bytes=8192, dots=dots, graph_sha256="identical-ssa", late_sha256="same-typed-ir",
                     capacity_proved=True,
                     phase_contract_sha256="identical-native-phase")
        self.assertIsNone(matrix._transfer_limit(bound, bound))
        changed = bound | {"phase_contract_sha256": "different-relative-geometry"}
        self.assertEqual(matrix._transfer_limit(bound, changed), "matrix-lds-combined-tariff-domain-unproved")
        self.assertEqual(matrix._transfer_limit(bound, bound | {"scratch_bytes": 16384}),
                         "larger-matrix-cta-shared-allocation")

    def test_partial_same_service_has_paired_and_independent_denominators(self):
        first = {"kernel/0.0": {"scenarios": {"4": {"shared_issue_service": [10, 25]}}}}
        later = {"kernel/0.0": {"scenarios": {"4": {"shared_issue_service": [5, 20]}}}}
        result, = matrix._slice_comparison(first, later)
        self.assertEqual(result["paired_min"], 1.25)
        self.assertEqual(result["paired_max"], 2.)
        self.assertEqual(result["independent_min"], .5)

    def test_same_stage_vmem_is_debited_once_and_bounds_all_masks(self):
        region = "kernel/0.0"
        physical = {region: dict(global_wave_packets=4., global_payload_bytes=128.)}
        row = dict(operation=6, kind="load", bound_available=True, control_region=region,
                   charged_wave_packets=4., charged_payload_bytes=128., maximum_wave_issue_slots=16,
                   maximum_aligned_segment_requests=50, segment_bytes=32)
        projected = {"projected_memory_request_bounds": {
            "schema": "hcu-early-region-memory-request-bounds-v1", "operations": [row]}}
        self.assertEqual(matrix._memory_bounds(projected, physical), {region: (16., 1600.)})
        with self.assertRaisesRegex(ValueError, "do not reconcile"):
            matrix._memory_bounds(projected, {region: dict(global_wave_packets=5., global_payload_bytes=128.)})
        self.assertEqual(matrix._unpaired_bounds({"one": {(): (5., 8.), ("branch",): (9., 15.)}}),
                         {"one": (5., 23.)})


    def test_common_activity_keeps_self_ties_and_physical_work(self):
        region = "test/0.0"
        mandatory = (50., 80., 2., 3., .25)
        key = region, "load", True, False, 16

        def facts(sha, bound):
            site = dict(nominal=(2, 8), empty=(0, 0), **{"segment-upper": bound})
            return dict(program=(sha, {14: (key, site)}), factors={},
                        recipes={"same-resident": {region: mandatory}})

        reference = facts("same-ssa", (8, 128))
        price, evidence, failure = matrix.compare_logical_regions(reference, reference)
        self.assertIsNone(failure)
        self.assertEqual(price.minimum_speedup, 1.)
        self.assertEqual(evidence["maximum_region_minimum"], 1.)
        candidate = facts("same-ssa", (16, 256))
        price, evidence, _ = matrix.compare_logical_regions(reference, candidate)
        self.assertAlmostEqual(price.minimum_speedup, 136 / 192)
        self.assertEqual(evidence["nominal_regions"]["same-resident"][region]["candidate_vmem"], (2, 8))
        missing, _, reason = matrix.compare_logical_regions(reference, facts("changed-mask-ssa", (16, 256)))
        self.assertIsNone(missing)
        self.assertEqual(reason, "different-projected-logical-program")

    def test_unchanged_prologue_cannot_erase_proven_body_benefit(self):
        left = [(9., 9.)]
        body = [(100., 50.), (200., 150.)]
        self.assertAlmostEqual(matrix._minimum_bucket_ratio([left, body]), 209 / 159)

    def test_native_mask_and_indirect_contract_does_not_assume_no_reads(self):
        region = "f/0.0"
        site = dict(logical_operation=5, control_region=region, kind="load",
                    has_ssa_mask=False, data_dependent_address=True, segment_bytes=16,
                    charged_wave_packets=4, charged_payload_bytes=512,
                    maximum_wave_issue_slots=8, maximum_aligned_segment_requests=128)
        program = dict(projected_memory_request_bounds={
            "logical_program_sha256": "a" * 64, "operations": [site]})
        _, sites = matrix._logical_memory_contract(program)
        self.assertEqual(sites[5][1], {"nominal": (4, 512), "segment-upper": (8, 2048)})
        program["projected_memory_request_bounds"]["operations"].append(site)
        self.assertIsNone(matrix._logical_memory_contract(program))

    def test_physical_supply_not_proved_by_grid_below_cu_count(self):
        profile = dict(caps=dict(compute_units=80, max_waves_per_cu=32, max_ctas_per_cu=16,
                                shared_allocation_bytes_per_cta=256, shared_bytes_per_cu=65536),
                       partitions=4)
        record = dict(width=4, closure_resources={"lds_current": dict(available=True, allocated_bytes=16384)},
                      resources=None)
        _, _, proved = matrix._constraints(record, profile, 1)
        self.assertTrue(proved)
        modes, _, proved = matrix._constraints(record, profile, 32)
        self.assertFalse(proved)
        self.assertEqual(modes["resident-at-most-4"], (4, 16))
        self.assertEqual(modes["resident-at-most-8"], (4, 32))
        self.assertFalse(matrix._constraints(record | {"normal_scratch_bytes": 32768}, profile, 32)[2])
        physical, _, proved = matrix._constraints(record | {"normal_scratch_bytes": 40960}, profile, 32)
        self.assertTrue(proved)
        self.assertEqual(physical, {"resident-at-most-1": (4, 4)})

    def test_empty_execution_does_not_certify_optional_only_gain(self):
        region = "f/0.0/scf.if.0/0.0"
        blank = (0.,) * 5
        def model(cost):
            return dict(program=("same", {}), factors={region: None},
                        recipes={"single-cta": {"f/0.0": blank, region: (cost, cost, 0, 0, 0)}})
        price, _, reason = matrix.compare_logical_regions(model(2), model(1))
        self.assertIsNone(price)
        self.assertEqual(reason, "no-positive-necessarily-visited-work")

    def test_same_residency_advantage_does_not_prove_independent_supply(self):
        region = "f/0.0"
        capacity = {"one": (1, 2), "two": (2, 4)}
        def model(one, two):
            return dict(program=("same", {}), factors={}, capacity=capacity,
                        recipes={"one": {region: (one, one, 0, 0, 0)},
                                 "two": {region: (two, two, 0, 0, 0)}})
        before, after = model(120, 60), model(80, 40)
        paired, _, _ = matrix.compare_logical_regions(before, after)
        separate, _, _ = matrix.compare_logical_regions(before, after, independent_supply=True)
        self.assertEqual(paired.minimum_speedup, 1.5)
        self.assertEqual(separate.minimum_speedup, .75)
        self.assertFalse(separate.qualifies)


class SelectorTests(unittest.TestCase):
    def pool(self, default, candidate):
        evaluator = SimpleNamespace(has_partition_issue_bounds=False, partitions=4,
            partition_saturated_single_cta=False, profiles=[("", "scheduled", "")])
        return selector.freeze_pool([default, candidate], 4, evaluator)

    def resource(self, reasons):
        return dict(admitted=[], evidence={"candidate_admission": [dict(num_warps=4, trial=1,
              reference_scenarios_ns=(("nominal", 1000.),), candidate_scenarios_ns=(("nominal", 1005.),),
              rejected=list(reasons))]})

    def test_matrix_path_enters_real_queue_on_a_proof(self):
        default, challenger = row(0), row(1)
        actual = self.pool(default, challenger)
        price = compare_costs(WaveCost(matrix.POLICY, (("scoped", 120),)), WaveCost(matrix.POLICY, (("scoped", 70),)))
        proof = selector.comparison_evidence(challenger, matrix.POLICY, price,
                                             resource_work_nonincreasing=True)
        resource = self.resource(["unpriced-dot-atomic-or-layout", "shared-scenarios-regression"])
        result = selector.freeze_unified_costs(actual, resource, matrix_evidence=[proof])
        self.assertEqual(result["admitted"][0]["source"], matrix.POLICY)
        self.assertEqual(result["reference"], [4, 0])

    def test_old_proven_decline_and_physical_risk_win(self):
        challenger = row(1)
        price = compare_costs(WaveCost(matrix.POLICY, (("scoped", 120),)), WaveCost(matrix.POLICY, (("scoped", 70),)))
        proof = selector.comparison_evidence(challenger, matrix.POLICY, price,
                                             resource_work_nonincreasing=True)
        for reason in ("lost-resident-waves", "lost-issue-partitions", "lost-projected-resident-waves"):
            result = selector.freeze_unified_costs(self.pool(row(0), challenger),
                self.resource(["unpriced-dot-atomic-or-layout", reason]), matrix_evidence=[proof])
            self.assertEqual(result["decisions"][0]["rejection"], reason)
            self.assertFalse(result["admitted"])
        supported = self.pool(row(0, 100), row(1, 101))
        result = selector.freeze_unified_costs(supported, matrix_evidence=[proof])
        self.assertEqual(result["decisions"][0]["source"], "unified-event-calendar")
        self.assertFalse(result["admitted"])

    def test_unproved_work_and_below_margin_leave_original_same(self):
        default, challenge = row(0), row(1)
        event = self.pool(default, challenge)
        resource = self.resource(["unpriced-dot-atomic-or-layout", "per-CTA-demand-increases"])
        stock = selector.freeze_unified_costs(event, resource)
        for denominator, proved in ((76., False), (91., True)):
            price = compare_costs(WaveCost(matrix.POLICY, (("standard", 100),)),
                                  WaveCost(matrix.POLICY, (("standard", denominator),)))
            proof = selector.comparison_evidence(challenge, matrix.POLICY, price,
                                                 resource_work_nonincreasing=proved)
            self.assertEqual(stock, selector.freeze_unified_costs(event, resource, matrix_evidence=[proof]))


if __name__ == "__main__":
    unittest.main()
