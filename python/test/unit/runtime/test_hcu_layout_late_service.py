"""CPU-only tests for the optional late TTGIR vector service receipt."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import tempfile
import sys
from types import ModuleType, SimpleNamespace
import unittest


def load_scoring():
    path = Path(__file__).resolve().parents[4] / "third_party/hcu/backend/layout_late_service.py"
    package = ModuleType("p80_layout_test_backend")
    package.__path__ = [str(path.parent)]
    sys.modules[package.__name__] = package
    spec = importlib.util.spec_from_file_location(f"{package.__name__}.layout_late_service", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


service = load_scoring()


def digest(s):
    return sha256(s.encode()).hexdigest()


class Module:
    def __init__(self, text):
        self.text = text

    def str_nodebug(self):
        return self.text


class DiagnosticTest(unittest.TestCase):
    def setUp(self):
        self.profile = dict(
            structural_service_demand="rank-only-v1",
            structural_wave_exposure="bw1000-issue-dependency-v1",
            hardware_profile=dict(target="gfx936", wave_size=64, parameters=dict(
                local_compute_rate=dict(value=32.,unit="element/ns",domain="CU",source="existing bundled profile"))),
            semantic_services={
                "arith.mulf|tensor:bf16,tensor:bf16->tensor:bf16":dict(
                    rate_elements_per_ns_cu=16.,status="measured",source="existing typed profile")})
        self.options = SimpleNamespace(layout_analytic_resource_fallback_profile=json.dumps(self.profile),
            layout_execution_context="bound context",arch="gfx936",num_stages=2,matrix_instr_nonkdim=0,kpack=1,mmac_layout_force=-1)
        self.grid = [16,16,1]
        self.fixed = digest("fixed program")
        self.candidate = dict(num_warps=2,trial=1,materialized_input_sha256=digest("ordinary"),input_sha256=digest("scored"))
        self.raw_ordinary = digest("ordinary with debug locations")
        self.checked = {2:[dict(raw_trial=0),
                           dict(raw_trial=2,trial=1,early_sha256=self.raw_ordinary,
                                normal_ttgir_sha256=digest("descriptor+normal"))]}
        self.fact = dict(
            schema=service.FACT_SCHEMA,available=True,ordinary_sha256=digest("ordinary"),
            transport_source_sha256=digest("transport-source"),late_sha256=digest("late"),
            execution_context_sha256=digest(self.options.layout_execution_context),grid=self.grid,
            operation_id_origin="late-transport-clone-preorder-v1",wave_size=64,waves=2,
            operations=[dict(operation=0,name="builtin.module"),dict(operation=1,name="arith.mulf"),
                        dict(operation=2,name="arith.addf"),dict(operation=3,name="arith.index_cast")],blocks=[dict(block=0)],
            pointwise=[dict(operation=1,exact_visits_per_cta=2,state="tensor-groups-and-control",
                            operand_types=["tensor:bf16","tensor:bf16"],result_types=["tensor:bf16"],register_groups_per_wave=4,
                            physical_wave_groups=8,unique_wave_groups=4,frequency=dict(control_region="entry/loop",
                            known_loop_trips=[2],unknown_branch_depth=0,unknown_loop_depth=0),
                            semantic_service_key="arith.mulf|tensor:bf16,tensor:bf16->tensor:bf16")])
        self.calls = []

    def native(self, ordinary, *args, include_late_pointwise):
        self.calls.append((ordinary.str_nodebug(),include_late_pointwise))
        return json.dumps({"late_pointwise":self.fact})

    def read(self, row, scored):
        return (Module("scored"),digest("raw scored")) if scored else (Module("ordinary"),self.raw_ordinary)

    def report(self, native=None, load=None):
        module = SimpleNamespace(project_layout_transport_closure=self.native) if native is None else native
        return service.collect(module, load or self.read, self.options, self.grid,
                               self.fixed,self.candidate,[self.candidate],self.checked)

    def test_rates_are_late_only_and_reference_abi_is_reused(self):
        point = self.fact["pointwise"][0]
        self.fact["pointwise"].append(point | dict(operation=2,operand_types=["tensor:f32"],result_types=["tensor:f32"],
                                                   semantic_service_key="arith.addf|tensor:f32->tensor:f32"))
        self.fact["pointwise"].append(dict(operation=3,state="scalar-proxy",result_types=["scalar:index"],
                                          scalar_wave_groups_proxy=2,reason="scalar ownership unproved"))
        observed = self.report()
        row, = observed["candidates"]
        self.assertEqual(self.calls,[("ordinary",True)])
        self.assertFalse(observed["additive_with_early_vector_cost"])
        self.assertEqual(observed["reference"]["normal_abi_sha256"],digest("descriptor+normal"))
        self.assertEqual(row["ordinary_file_sha256"],self.raw_ordinary)
        self.assertNotEqual(row["ordinary_sha256"],row["ordinary_file_sha256"])
        self.assertEqual(row["scored_projection_sha256"],digest("scored"))
        self.assertEqual(row["transport_source_sha256"],digest("transport-source"))
        self.assertEqual(row["status"],"complete-vector-scope")
        self.assertEqual(row["excluded_non_tensor_sites"],1)
        self.assertEqual(row["operations"][-1]["reason"],"scalar-proxy-excluded")
        self.assertEqual(row["vector_work_subtotal_ns_per_cta"],96.)
        self.assertEqual(row["vector_work_subtotal_ns_per_cta_by_rate"]["typed-measured"],64.)
        self.assertEqual(row["vector_work_subtotal_ns_per_cta_by_rate"]["generic-local-compute-rate"],32.)

    def test_open_control_and_proved_zero_are_distinct(self):
        a = self.fact["pointwise"][0]
        a["exact_visits_per_cta"] = None
        a["state"] = "tensor-groups-only"
        self.fact["pointwise"].append(a | dict(operation=2,semantic_service_key="arith.addf|tensor:f32->tensor:f32",
            operand_types=["tensor:f32"],result_types=["tensor:f32"],state="tensor-groups-and-control",
            exact_visits_per_cta=0,frequency=a["frequency"]|{"known_loop_trips":[2,3],"unknown_loop_depth":1}))
        row, = self.report()["candidates"]
        op1,op2 = row["operations"]
        self.assertEqual(row["status"],"partial")
        self.assertEqual(op1["reason"],"missing-exact-control")
        self.assertIsNone(op1["modeled_ns_per_cta_at_full_cu_rate"])
        self.assertEqual(op2["status"],"priced")
        self.assertEqual(op2["modeled_ns_per_cta_at_full_cu_rate"],0.)
        self.assertTrue(op2["native_zero_visits"])

    def test_scalar_only_is_not_a_complete_zero_cost_vector_scope(self):
        self.fact["pointwise"]=[dict(operation=3,state="scalar-proxy",result_types=["scalar:index"])]
        row, = self.report()["candidates"]
        self.assertEqual(row["status"],"no-vector-sites")
        self.assertIsNone(row["vector_work_subtotal_ns_per_cta"])
        self.assertEqual(row["excluded_non_tensor_sites"],1)

    def test_wave_geometry_is_read_from_the_native_envelope(self):
        self.fact["waves"]=8
        wrong, = self.report()["candidates"]
        self.assertEqual(wrong["reason"],"native-graph-origin-or-wave-geometry-mismatch")
        self.fact["waves"]=2
        self.fact["pointwise"][0]["frequency"]["known_loop_trips"]=[7]
        unproved, = self.report()["candidates"]
        self.assertEqual(unproved["operations"][0]["reason"],"missing-exact-control")

    def test_frozen_input_and_native_context_must_both_bind(self):
        a, = self.report(load=lambda *args: (Module("unexpected"),self.raw_ordinary))["candidates"]
        self.assertEqual(a["reason"],"frozen-stage-digest-mismatch")
        self.assertFalse(self.calls)
        self.fact["execution_context_sha256"] = digest("different context")
        b, = self.report()["candidates"]
        self.assertEqual(b["reason"],"native-candidate-context-or-grid-mismatch")

    def test_bad_raw_hash_or_missing_stage_does_not_enter_native(self):
        answer, = self.report(load=lambda *args: (Module("ordinary"),digest("different raw")))["candidates"]
        self.assertEqual(answer["reason"],"normal-frozen-raw-sha-mismatch")
        self.assertIsNone(answer["normal_abi_sha256"])

        def missing(*args):
            raise FileNotFoundError("candidate stage")

        answer, = self.report(load=missing)["candidates"]
        self.assertEqual(answer["reason"],"missing-frozen-stage-file")
        self.assertEqual(self.calls,[])

    def test_hash_and_parse_use_the_same_private_snapshot(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"original.ttgir"
            path.write_bytes(b"verified raw original")

            def parse(snapshot):
                path.write_bytes(b"changed after read")
                self.assertEqual(snapshot.read_bytes(),b"verified raw original")
                return Module("canonical original")

            def load(row,scored,parser):
                return parser(path)

            module,raw = service.read_pinned_stage(load,self.candidate,False,parse,root)
            self.assertEqual(raw,digest("verified raw original"))
            self.assertEqual(module.str_nodebug(),"canonical original")
            self.assertEqual(list(Path(root).iterdir()),[path])

    def test_old_binding_cannot_raise_on_compile(self):
        def old_binding(*args):
            self.fail("Old binding body must not be entered")
        row, = self.report(SimpleNamespace(project_layout_transport_closure=old_binding))["candidates"]
        self.assertEqual(row["reason"],"native-late-projection-signature-unavailable")
        unavailable, = self.report(SimpleNamespace())["candidates"]
        self.assertEqual(unavailable["reason"],"native-late-projection-binding-unavailable")

    def test_nonfinite_rate_does_not_charge_or_use_generic(self):
        self.profile["semantic_services"][self.fact["pointwise"][0]["semantic_service_key"]]["rate_elements_per_ns_cu"] = float("inf")
        self.options.layout_analytic_resource_fallback_profile = json.dumps(self.profile)
        row, = self.report()["candidates"]
        self.assertIsNone(row["vector_work_subtotal_ns_per_cta"])
        self.assertEqual(row["operations"][0]["reason"],"invalid-semantic-rate")

    def test_nonfinite_and_duplicate_owner_receipts_fail_closed(self):
        original = self.fact["pointwise"][0]
        self.fact["pointwise"].append(original)
        row, = self.report()["candidates"]
        self.assertEqual(row["reason"],"invalid-native-pointwise-owners")
        self.fact["pointwise"].pop()
        self.fact["pointwise"][0]["physical_wave_groups"] = -8
        row, = self.report()["candidates"]
        self.assertEqual(row["operations"][0]["reason"],"invalid-per-wave-group-inventory")

    def test_concurrent_atomic_files_and_unwritable_sink_leave_rows_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            report = self.report()
            with ThreadPoolExecutor(max_workers=4) as queue:
                list(queue.map(lambda _: service.publish(out,report),range(12)))
            files = list(out.glob("*.json"))
            self.assertEqual(len(files),12)
            self.assertEqual(len(list(out.iterdir())),12)
            self.assertTrue(all(json.loads(f.read_text())==report for f in files))
            before = self.candidate.copy()
            service.observe(files[0],SimpleNamespace(),self.read,self.options,self.grid,
                            self.fixed,self.candidate,[self.candidate],self.checked)
            self.assertEqual(self.candidate,before)
            self.assertEqual(json.loads(files[0].read_text()),report)


if __name__ == "__main__":
    unittest.main()
