from hashlib import sha256
from importlib import import_module
from pathlib import Path
import sys
from types import ModuleType
import unittest
from unittest.mock import patch


def _model():
    suffix = Path("third_party/hcu/backend")
    backend = next(parent / suffix for parent in Path(__file__).resolve().parents
                   if (parent / suffix / "layout_opt/models/exchange/scan_difference.py").exists())
    name = "hcu_scan_difference_test"
    package = ModuleType(name)
    package.__path__ = [str(backend)]
    sys.modules[name] = package
    return import_module(f"{name}.layout_opt.models.exchange.scan_difference")


MODEL = _model()
REGION = "test/0.0"
NAMES = {"load": [1, 64], "scan": [2, 32], "alt": [4, 16]}


def _ir(*, source="load", destination="scan", reverse="true", axis=0, math="arith.addi", load=True):
    aliases = "\n".join(
        f"#{name} = #ttg.blocked<{{sizePerThread = [{size}], threadsPerWarp = [{lanes}], "
        "warpsPerCTA = [1], order = [0]}>"
        for name, (size, lanes) in NAMES.items())
    source_type = f"tensor<32xi32, #{source}>"
    read = f"    %1 = hcug.buffer_load %in[%0] : {source_type}\n" if load else ""
    value = "%1" if load else "%0"
    return aliases + f"""
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32}} {{
  tt.func public @test(%in: !tt.ptr<i32>, %out: !tt.ptr<i32>) {{
    %0 = tt.make_range {{end = 32 : i32, start = 0 : i32}} : {source_type}
{read}    %2 = ttg.convert_layout {value} : {source_type} -> tensor<32xi32, #{destination}>
    %3 = "tt.scan"(%2) <{{axis = 0 : i32, reverse = {reverse}}}> ({{
    ^bb0(%lhs: i32, %rhs: i32):
      %result = {math} %lhs, %rhs : i32
      tt.scan.return %result : i32
    }}) : (tensor<32xi32, #{destination}>) -> tensor<32xi32, #{destination}>
    %4 = "tt.reduce"(%3) <{{axis = {axis} : i32}}> ({{
    ^bb0(%lhs: i32, %rhs: i32):
      %result = arith.maxsi %lhs, %rhs : i32
      tt.reduce.return %result : i32
    }}) : (tensor<32xi32, #{destination}>) -> i32
    tt.store %out, %4 : !tt.ptr<i32>
    tt.return
  }}
}}
"""


def _receipt(text, route, *, packets=1):
    identity = sha256(text.encode()).hexdigest()
    ops = MODEL._inventory(text)
    oid, = [i for i, op in ops.items() if op["name"] == "ttg.convert_layout"]
    src, dst = ops[oid]["types"]
    frequency = {"control_region": REGION}
    geometry = dict(packed_words_per_wave=packets, physical_waves=1, packed=False,
                    payload_bits=32, lane_permutation=True, mixed_transpositions=[])
    transport = dict(operation=oid, available=True, requires_lds=route == "lds", route=route,
                     source_type=src, destination_type=dst, frequency=frequency, wave_geometry=geometry)
    phases = []
    if route == "lds":
        transport.update(strategy="swizzled", scratch_bytes=128, repetitions=1, cta_barriers=0)
        phases = [dict(operation=oid, available=True, transport_kind="implicit-layout-conversion",
                       operation_name="ttg.convert_layout", strategy="swizzled", vector_bits=32,
                       read=read, logical_bank_rounds=1, physical_waves=1, repetitions=1,
                       vector_groups=1, dependency_group=oid, dependency_mode="wave-write-before-read",
                       frequency=frequency) for read in (False, True)]
    counts = dict.fromkeys(MODEL.reduction_service._WORK, 0)
    counts.update(valu_ns_cu=2., unclassified_scalar_wave_groups=0, global_wave_packets=1,
                  global_payload_bytes=128, duplicate_read_bytes=0, lds_read={"wave_packets": 0},
                  lds_write={"wave_packets": 0})
    physical = dict(unresolved=[MODEL._SCAN_GAP], per_control_region_invocation={REGION: counts})
    regions = {str(i): REGION for i, op in ops.items() if i >= 2 and op["top"]}
    work = dict(available=True, aggregate_execution_available=True, normal_matrix_projection=True,
                physical_wave_work=physical, normal_operation_regions=regions, normal_scan_services=[],
                execution_context_sha256="context", profile_payload_sha256="profile")
    capacity = dict(available=True, normal_sha256=identity, allocated_bytes=128)
    closure = dict(available=True, analysis_clone_only=True, schema="bounded-shared-transport-closure",
                   conversion_routes=[transport], operations=phases)
    return dict(physical_input_sha256=identity, num_warps=1,
                normal_lds_capacity=capacity, closure=closure, work=work)


class TestNormalScanDifference(unittest.TestCase):
    def _compare(self, a, b, left="lds", right="warp-shuffle", *, shuffle_packets=1, edit=None):
        before, after = _receipt(a, left), _receipt(b, right, packets=shuffle_packets)
        if edit:
            edit(after)
        tariff = dict(issue_ns=1., completion_ns=3.)
        profile = dict(caps=dict(wave_size=64, shared_bytes_per_cu=65536), partitions=4,
                       parameters=dict(shared_bandwidth=4., barrier_latency=10.),
                       wave=dict(lane_alu=tariff, ds_bpermute=tariff),
                       lds={("write", 4, 1): tariff, ("read", 4, 1): tariff})
        record = dict(physical_input_sha256=after["physical_input_sha256"])
        with patch.object(MODEL.conversion_difference, "_tariffs", return_value=profile):
            return MODEL.compare(a, b, before=before, after=after, record=record, grid=(32, 1, 1), profile={})

    def test_equal_opaque_scan_cancels_and_transport_is_compared(self):
        a = _ir()
        b = _ir(source="alt")
        result = self._compare(a, b)
        self.assertFalse(result["proved"])
        self.assertIn("changed-vmem-ownership-without-paired-request-proof", result["issues"])
        self.assertTrue(result["scans"][0]["common"])
        self.assertTrue(all(v[0] > 0 for v in result["conversions"][0]["delta_ns"].values()))

    def test_proof_with_positive_local_delta_and_unchanged_memory(self):
        result = self._compare(_ir(load=False), _ir(source="alt", load=False))
        self.assertTrue(result["proved"], result)
        self.assertEqual(result["changed_memory_sites"], [])
        self.assertTrue(result["conversions"][0]["changed_types"])

    def test_lower_lds_route_count_cannot_pay_for_more_shuffle(self):
        result = self._compare(_ir(load=False), _ir(source="alt", load=False), shuffle_packets=256)
        self.assertFalse(result["proved"])
        self.assertIn("possible-increase-in-local-collective-work", result["issues"])
        self.assertLess(result["conversions"][0]["delta_ns"]["dependency_ns"][0], 0.)

    def test_same_typed_transport_and_reverse_scan_are_common(self):
        ir = _ir()
        result = self._compare(ir, ir, left="warp-shuffle")
        self.assertTrue(result["proved"], result)
        self.assertEqual(result["scans"][0]["delta_ns"]["issue_ns"], [0., 0.])
        self.assertTrue(result["conversions"][0]["common"])

    def test_changed_scan_layout_or_native_gap_keeps_comparison_open(self):
        result = self._compare(_ir(), _ir(destination="alt"))
        self.assertFalse(result["proved"])
        self.assertEqual(result["scans"][0]["unavailable"], "changed-opaque-scan")
        self.assertEqual(len(result["changed_reduction_sites"]), 1)
        result = self._compare(_ir(), _ir(), edit=lambda row: row["work"]["physical_wave_work"]["unresolved"].append(
            "reduce lowering geometry unresolved"))
        self.assertEqual(result["reason"], "unpriced-work-outside-normal-scan")

    def test_direction_combiner_axis_and_values_bind_the_logical_trace(self):
        before = _ir()
        for after in (_ir(reverse="false"), _ir(math="arith.xori"), _ir(axis=1),
                      _ir().replace("tt.store %out, %4", "tt.store %out, %1")):
            with self.subTest(after=after):
                result = self._compare(before, after)
                self.assertFalse(result["proved"])
                self.assertEqual(result["reason"], "different-logical-ssa-or-visit-order")

    def test_pure_conversion_motion_and_ssa_renumbering_preserve_the_pair(self):
        text = _ir(load=False)
        conversion = next(line for line in text.splitlines() if "ttg.convert_layout" in line)
        independent_math = "    %6 = arith.addi %0, %0 : tensor<32xi32, #load>"
        before = text.replace(conversion, conversion + "\n" + independent_math)
        after = text.replace(conversion, independent_math + "\n" + conversion).replace("%2", "%8")
        result = self._compare(before, after, left="warp-shuffle")
        self.assertTrue(result["proved"], result)
        row, = result["conversions"]
        self.assertNotEqual(row["site"], row["candidate_site"])
        self.assertTrue(row["common"])

    def test_effect_motion_does_not_pair(self):
        store = "    tt.store %out, %4 : !tt.ptr<i32>"
        other = "    tt.store %in, %4 : !tt.ptr<i32>"
        before = _ir().replace(store, store + "\n" + other)
        after = _ir().replace(store, other + "\n" + store)
        result = self._compare(before, after)
        self.assertEqual(result["reason"], "different-logical-ssa-or-visit-order")

    def test_ledger_growth_and_unbound_transport_reject(self):
        ir = _ir()
        def more_reduce(row):
            ledger, = row["work"]["physical_wave_work"]["per_control_region_invocation"].values()
            ledger["reduce_register_combine_wave_groups"] += 1

        result = self._compare(ir, ir, left="warp-shuffle", edit=more_reduce)
        self.assertFalse(result["proved"])
        self.assertEqual(result["normal_work_delta"]["reduce_register_combine_wave_groups"], -1)
        result = self._compare(ir, ir, edit=lambda row: row["closure"]["conversion_routes"].clear())
        self.assertEqual(result["reason"], "unbound-conversion-inventory")


if __name__ == "__main__":
    unittest.main()
