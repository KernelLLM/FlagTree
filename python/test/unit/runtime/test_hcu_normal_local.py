"""Bind supplemental physical readers to the upper-layer normal module."""

import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.analysis import dynamic_work, source_visits
from triton.backends.hcu.layout_opt.context import SearchContext
from triton.backends.hcu.layout_opt.core.identity import digest, ordinary_event_identity
from triton.backends.hcu.layout_opt.core.resources import price_path
from triton.backends.hcu.layout_opt.models.control import addressing, default_source_cost, local_difference, memory_bounds
from triton.backends.hcu.layout_opt.models.exchange import transport_estimate
from triton.backends.hcu.layout_opt.models.matrix import cost as matrix_cost


GRID = [1, 1, 1]
IR = """module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
                            ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @test_normal(%out: !tt.ptr<i32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    scf.for %i = %zero to %two step %one : i32 {
      tt.store %out, %i : !tt.ptr<i32>
    }
    tt.return
  }
}
"""


class NormalOnlyNative:
    def __init__(self, native):
        self.native = native
        self.service_inputs = []

    def __getattr__(self, key):
        return getattr(self.native, key)

    def project_layout_transport_closure(self, *_args, **_kwargs):
        pytest.fail("normal pricing ran the early transport projection")

    def projected_structural_service(self, module, context, payload, grid):
        self.service_inputs.append(module.str_nodebug())
        return self.native.projected_structural_service(module, context, payload, grid)


@pytest.fixture
def frozen_normal(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    path = tmp_path / "normal.ttgir"
    path.write_text(IR)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    assert module.verify()
    identity = digest(module.str_nodebug())
    row = dict(num_warps=1, trial=0, input_sha256=identity, physical_input_sha256=identity,
               early_input_sha256=digest("early score"), materialized_input_sha256=digest("early candidate"))
    launch = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
        launch_arity=1, grid=GRID, arguments=[dict(index=0, path=[0], kind="pointer",
                                                tensor=dict(element_bytes=4, shape=[1], strides=[1]))]),
                        sort_keys=True, separators=(",", ":"))
    options = SimpleNamespace(arch="gfx936", num_warps=1, layout_execution_context=launch,
                              layout_analytic_resource_fallback_profile=price_path("PROFILE.json").read_text())
    # Production Normal readers now require the verified candidate and its
    # descriptor ABI. Leave the structural service spy uncached for these tests.
    run = SearchContext(None, options, GRID, HIPBackend, {}, {}, "", 0, None, None, None, {},
                        lambda *_args, **_kw: module, lambda *_args, **_kw: ordinary_event_identity(module, None))
    row["input_sha256"] = row["early_input_sha256"]
    run.physical.bind([row])
    native = NormalOnlyNative(hcu)
    native.normal_lds_capacity = run.physical.capacity
    assert row["physical_input_sha256"] == identity
    return native, module, row, options


def test_normal_transport_and_matrix_use_the_cached_module(frozen_normal):
    native, module, row, options = frozen_normal
    identity = row["physical_input_sha256"]

    def load(request, scored):
        assert request is row
        assert not scored
        return module

    transport = transport_estimate.projection(native, row, options, GRID, load, needs_residency=True)
    matrix = matrix_cost._projection(row, options, GRID, native, load)
    assert transport["physical_input_sha256"] == matrix["physical_input_sha256"] == identity
    assert transport["resources"]["input_sha256"] == identity
    capacity = transport["resources"]["normal_lds_capacity"]
    assert capacity["available"] and capacity["allocated_bytes"] == 0
    assert capacity["normal_with_abi_sha256"] == row["normal_ttgir_sha256"]
    assert transport["transport_closure"] == matrix["closure"]
    assert transport["projected"]["physical"] == matrix["projected"]["physical_wave_work"]
    assert matrix["scored"] is module
    assert matrix["graph_sha256"] is None
    assert row["materialized_input_sha256"] != identity
    assert digest(module.str_nodebug()) == identity


def test_normal_visit_work_and_control_have_one_input(frozen_normal):
    native, module, row, options = frozen_normal
    identity = row["physical_input_sha256"]
    context = options.layout_execution_context
    visits = source_visits.observe_source_visits(module, native, context, source_sha256=identity)
    priced = source_visits.priced_transport_visits(native, module, options, GRID, visits, arm_id="normal", row=row)
    assert priced["visit_mapping"]["proved"], priced["visit_mapping"]
    assert priced["visit_mapping"]["normal_sha256"] == priced["transport_module_sha256"] == identity
    local = local_difference._observe(native, module, row, context,
                                     options.layout_analytic_resource_fallback_profile, GRID, identity)
    assert local["work"]
    assert local["control"]
    assert digest(module.str_nodebug()) == identity


def test_wrong_physical_input_is_refused_before_pricing(frozen_normal):
    native, module, row, options = frozen_normal
    wrong = row | {"physical_input_sha256": row["materialized_input_sha256"]}
    load = lambda _row, _scored: module
    with pytest.raises(ValueError, match="unbound-normal-transport-input"):
        source_visits.normal_transport_closure(native, module, wrong, options.layout_execution_context)
    with pytest.raises(ValueError, match="unbound physical input"):
        matrix_cost._projection(wrong, options, GRID, native, load)
    with pytest.raises(ValueError, match="unavailable descriptor-bound Normal LDS reader"):
        matrix_cost._projection(row, options, GRID, native.native, load)
    with pytest.raises(ValueError, match="unbound-normal-dynamic-work-input"):
        dynamic_work.projection(wrong, options, GRID, native, load, {}, [], 4)
    with pytest.raises(ValueError, match="unbound-local-layout"):
        local_difference._observe(native, module, wrong, options.layout_execution_context,
                                  options.layout_analytic_resource_fallback_profile, GRID, "source")
    assert not native.service_inputs


def test_dynamic_work_keeps_normal_input_and_aggregate_reader(frozen_normal):
    native, module, row, options = frozen_normal
    caps = transport_estimate.physical_profile(options)["caps"]
    result = dynamic_work.projection(row, options, GRID, native, lambda _row, _scored: module, caps, [1], 4)
    assert result is None or result["physical_input_sha256"] == row["physical_input_sha256"]
    assert native.service_inputs == [module.str_nodebug()]


def test_normal_service_delegates_to_search_cache(frozen_normal):
    native, module, row, options = frozen_normal
    sentinel = {"cached": True}

    def use_cache(actual, context, profile, grid, reader):
        assert actual is module and digest(actual.str_nodebug()) == row["physical_input_sha256"]
        assert context == options.layout_execution_context
        assert profile == options.layout_analytic_resource_fallback_profile
        assert grid == GRID
        assert reader is default_source_cost._read_normal_service
        return sentinel

    assert default_source_cost._normal_service(SimpleNamespace(cached_normal_service=use_cache), module,
        options.layout_execution_context, options.layout_analytic_resource_fallback_profile, GRID) is sentinel
    assert not native.service_inputs


BUFFER = """#layout = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
 tt.func public @normal_buffer(%ptr: !tt.ptr<i32>) {
   %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #layout>
   %limit = arith.constant dense<32> : tensor<64xi32, #layout>
   %other = arith.constant dense<0> : tensor<64xi32, #layout>
   %stride = arith.constant 256 : i32
   %mask = arith.cmpi slt, %range, %limit : tensor<64xi32, #layout>
   %x = hcug.buffer_load %ptr[%range], %mask, %other stride = %stride : tensor<64xi32, #layout>
   hcug.buffer_store %x, %ptr[%range] : tensor<64xi32, #layout>
   tt.return
 }
}
"""


def test_normal_buffer_access_receipts_bind_mask_and_effect_order(frozen_normal, tmp_path):
    from triton._C.libtriton import ir

    native, module, _, options = frozen_normal
    context = options.layout_execution_context
    payload = options.layout_analytic_resource_fallback_profile

    def observe(text):
        path = tmp_path / "buffer.ttgir"
        path.write_text(text)
        parsed = ir.parse_mlir_module(str(path), module.context)
        parsed.context = module.context
        assert parsed.verify()
        original = parsed.str_nodebug()
        graph = json.loads(native.analyze_early_layout(parsed, context, local_difference.STAGE, 1))
        access = addressing.inventory(graph, original)
        service = default_source_cost._normal_service(native, parsed, context, payload, GRID)
        return original, graph, access, service

    original, graph, access, service = observe(BUFFER)
    assert [site["op"] for site in access["sites"]] == ["hcug.buffer_load", "hcug.buffer_store"]
    assert [site["mask_domain"] for site in access["sites"]] == ["symbolic", "all"]
    assert [site["pointer_arguments"] for site in access["sites"]] == [(0,), (0,)]
    assert not access["limits"]
    quotes = memory_bounds.request_bounds(graph, service, access, text=original, context=context)
    assert [quote["active"] for quote in quotes] == [[0, 64], [64, 64]]
    assert all("geometry" not in quote for quote in quotes)
    assert addressing.pair_accesses(access, access)["proved"]
    for modified in (BUFFER.replace("cmpi slt", "cmpi sge"),
                     BUFFER.replace("dense<0>", "dense<1>"),
                     BUFFER.replace("stride = %stride", "")):
        _, _, changed, _ = observe(modified)
        decision = addressing.pair_accesses(access, changed)
        assert not decision["proved"]
        assert "different-logical-ssa-or-access-order" in decision["reasons"]
    where = service["projected_memory_request_bounds"]["operations"][0]
    assert where["has_ssa_mask"]
    where["has_ssa_mask"] = False
    quotes = memory_bounds.request_bounds(graph, service, access, text=original, context=context)
    assert quotes[0]["unavailable"] == "unbound-or-unsupported-request"


def test_ambiguous_i1_buffer_mask_is_unavailable():
    node = dict(operation="hcug.buffer_load", memory_effect="read", region_count=0,
                inputs=[0, 1, 2], outputs=[3])
    values = {0: {"type": "!tt.ptr<i1>"}, 1: dict(shape=[64], element_type="i32")}
    values[2] = values[3] = dict(type="tensor<64xi1, #blocked>", shape=[64], element_type="i1")
    with pytest.raises(ValueError, match="ambiguous-buffer-mask"):
        addressing.access_operands(node, values)



def test_normal_leading_constants_match_only_equal_typed_same_block_values(frozen_normal, tmp_path):
    from triton._C.libtriton import ir

    native, module, _, options = frozen_normal
    context = options.layout_execution_context

    def analyze(source, *, normal=True):
        path = tmp_path / "constants.ttgir"
        path.write_text(source)
        parsed = ir.parse_mlir_module(str(path), module.context)
        parsed.context = module.context
        assert parsed.verify()
        original = parsed.str_nodebug()
        graph = json.loads(native.analyze_early_layout(parsed, context, local_difference.STAGE, 1))
        signature = addressing.inventory(graph, original, normal=normal)
        assert parsed.str_nodebug() == original
        return signature

    start = """    %zero = arith.constant 0 : i32
    %zero_duplicate = arith.constant 0 : i32
    %zero_wide = arith.constant 0 : i64
    %one = arith.constant 1 : i32
"""
    scrambled = """    %one = arith.constant 1 : i32
    %zero_wide = arith.constant 0 : i64
    %zero_duplicate = arith.constant 0 : i32
    %zero = arith.constant 0 : i32
"""
    needle = "    %zero = arith.constant 0 : i32\n    %one = arith.constant 1 : i32\n"
    reference = IR.replace(needle, start)
    reordered = IR.replace(needle, scrambled).replace("%i = %zero to", "%i = %zero_duplicate to")
    assert addressing.pair_accesses(analyze(reference), analyze(reordered))["proved"]
    assert not addressing.pair_accesses(analyze(reference, normal=False), analyze(reordered, normal=False))["proved"]

    changed_literals = (
        reordered.replace("0 : i64", "0 : i16"),
        reordered.replace("0 : i64", "1 : i64"),
        reordered.replace("    %zero = arith.constant 0 : i32\n", ""),
        reordered.replace("%i = %zero_duplicate to", "%i = %one to"),
    )
    for changed in changed_literals:
        decision = addressing.pair_accesses(analyze(reference), analyze(changed))
        assert not decision["proved"]
        assert "different-logical-ssa-or-access-order" in decision["reasons"]

    after_start = reordered.replace("    %zero_wide = arith.constant 0 : i64\n", "")
    inside = after_start.replace("      tt.store", "      %zero_wide = arith.constant 0 : i64\n      tt.store")
    assert not addressing.pair_accesses(analyze(reference), analyze(inside))["proved"]


def test_request_only_payload_cannot_replace_native_access_validation():
    payload = dict(type="tensor<4xi32>", shape=[4], element_type="i32")
    node = dict(operation="tt.load", inputs=[0, 1], outputs=[2])
    graph = dict(nodes=[node], values=[dict(payload, id=2)])
    access = dict(sites=[dict(mask_domain="symbolic")])
    assert memory_bounds.logical_bounds(graph, access)[0]["logical_bytes"] == [0, 16]
    for attrs in (dict(operation="hcug.buffer_load"), dict(region_count=0, memory_effect="read"),
                  dict(operation="tt.store", outputs=[], inputs=[0])):
        graph["nodes"] = [dict(node, **attrs)]
        assert "logical_bytes" not in memory_bounds.logical_bounds(graph, access)[0]
