"""Tests for the native-clone matrix work diagnostic and its opt-in report."""

import copy
import json
from types import SimpleNamespace
import unittest

import test_hcu_layout_late_service as vector_test

from p80_layout_test_backend.layout_late_matrix import _graph_sha, matrix_ledger


class MatrixDiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.vector = vector_test.DiagnosticTest()
        self.vector.setUp()
        self.fact = self.vector.fact
        self.fact["operations"].append(dict(operation=4,name="tt.dot",operands=[0,1,2],results=[3]))
        self.fact["matrix_control"] = [dict(operation=4,exact_visits_per_cta=2)]
        self.dot = dict(operation=4, available=True, service="bf16_f32_16x16x16", warps_per_cta=2,
                        independent_accumulators_per_wave=4, services_per_accumulator=2, services_per_wave=8,
                        services_per_cta=16, control_region="entry/scf.for.0", instruction_tile=[16,16,16],
                        frequency=dict(control_region="entry/scf.for.0", known_loop_trips=[2],
                                       unknown_branch_depth=0,unknown_loop_depth=0),
                        observed_operand_supply={"lhs":{"source_op":"ttg.local_load",
                            "read":{"available":True,"lane_bytes":8,"packets_per_wave":4}},
                            "rhs":{"source_op":"ttg.convert_layout"}})
        self.shared = dict(scoped_work=dict(matrix=dict(available=True,complete=True,dots=[self.dot])))
        self.identity = {k:self.fact[k] for k in ("ordinary_sha256","transport_source_sha256","late_sha256","grid","wave_size")}
        self.identity |= dict(graph_contents_sha256=_graph_sha(self.fact),
                              context_sha256=self.fact["execution_context_sha256"], width=self.fact["waves"])

    def ledger(self):
        return matrix_ledger(self.fact,self.shared,self.identity)

    def test_typed_dot_and_operand_templates_from_the_same_response(self):
        def observe(module,*options,include_late_pointwise):
            self.assertTrue(include_late_pointwise)
            self.assertEqual(module.str_nodebug(),"ordinary")
            return json.dumps(dict(late_pointwise=self.fact,shared_transport=self.shared))

        row, = self.vector.report(SimpleNamespace(project_layout_transport_closure=observe))["candidates"]
        sidecar = row["matrix_work"]
        self.assertEqual(row["status"],"complete-vector-scope")
        self.assertEqual(sidecar["status"],"complete-matrix-work")
        self.assertEqual(sidecar["exact_work_per_cta_by_service"],{"bf16_f32_16x16x16":32})
        self.assertFalse(sidecar["operand_supply_is_costed"])
        self.assertEqual(sidecar["dots"][0]["operand_supply"],self.dot["observed_operand_supply"])
        self.assertEqual(row["vector_work_subtotal_ns_per_cta"],64.)

    def test_native_static_true_and_proved_zero_are_distinct(self):
        self.assertEqual(self.ledger()["dots"][0]["exact_visits_per_cta"],2)
        self.fact["matrix_control"][0]["exact_visits_per_cta"] = 0
        dead = self.ledger()
        self.assertEqual(dead["exact_work_per_cta_by_service"],{"bf16_f32_16x16x16":0})
        self.assertEqual(dead["dots"][0]["matrix_wave_service_templates_per_cta"],0)

    def test_unknown_nested_loop_and_old_native_control_keep_partial_templates(self):
        self.fact["matrix_control"][0]["exact_visits_per_cta"] = None
        self.dot["frequency"]["unknown_loop_depth"] = 1
        self.assertEqual(self.ledger()["dots"][0]["reason"],"matrix-exact-control-unproved")
        del self.fact["matrix_control"]
        unknown = self.ledger()
        self.assertEqual(unknown["status"],"partial")
        self.assertEqual(unknown["dots"][0]["services_per_cta_per_visit"],16)
        self.assertIsNone(unknown["exact_work_per_cta_by_service"])

    def test_layout_replica_preserves_only_algebraic_work(self):
        self.dot["replicated_wave_work"] = {"replica_execution_proved":False,"logical_services_per_cta":8}
        result = self.ledger()
        self.assertIsNone(result["exact_work_per_cta_by_service"])
        site, = result["dots"]
        self.assertEqual(site["matrix_wave_service_templates_per_cta"],32)
        self.assertIsNone(site["exact_wave_service_work_per_cta"])

    def test_stage_and_graph_mismatches(self):
        for field in ("ordinary_sha256","context_sha256","grid","late_sha256","transport_source_sha256","width",
                      "graph_contents_sha256"):
            with self.subTest(field=field):
                receipt = matrix_ledger(self.fact,self.shared,self.identity|{field:"wrong"})
                self.assertEqual(receipt["status"],"missing")

    def test_duplicate_control_early_only_site_and_missing_dot(self):
        self.fact["matrix_control"] *= 2
        self.assertEqual(self.ledger()["reason"],"matrix-control-does-not-match-late-operations")
        for replacement in ([], [self.dot|{"operation":90}], [self.dot,self.dot]):
            with self.subTest(replacement=replacement):
                modified = copy.deepcopy(self.shared)
                modified["scoped_work"]["matrix"]["dots"] = replacement
                self.assertEqual(matrix_ledger(self.fact,modified,self.identity)["reason"],
                                 "matrix-inventory-does-not-match-late-operations")

    def test_positive_visit_inconsistent_with_native_depth_has_no_total(self):
        self.dot["frequency"]["unknown_branch_depth"] = 1
        result = self.ledger()
        self.assertEqual(result["dots"][0]["reason"],"matrix-frequency-disagrees-with-late-control")
        self.assertIsNone(result["exact_work_per_cta_by_service"])

    def test_vector_only_does_not_create_fake_matrix_zero(self):
        self.fact["operations"].pop()
        self.fact["matrix_control"] = []
        self.identity["graph_contents_sha256"] = _graph_sha(self.fact)
        self.shared["scoped_work"]["matrix"].update(dots=[],complete=False)
        row = self.ledger()
        self.assertEqual(row["status"],"no-matrix-sites")
        self.assertIsNone(row["exact_work_per_cta_by_service"])


if __name__ == "__main__":
    unittest.main()
