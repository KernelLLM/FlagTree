"""Compact canonical-store conversion preserves legacy price precedence."""

import json

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile


@pytest.fixture
def fixture_store(tmp_path):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context(); ir.load_dialects(ctx); HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)

    def make(*, waves=1, aligned=True, phase=0, collision=False, sparse=False, load=False):
        shape = 128 if collision or sparse else 1
        alignment = " {tt.divisibility = 16 : i32}" if aligned else ""
        lines = [f"%ix = tt.make_range {{start = 0 : i32, end = {shape} : i32}} : tensor<{shape}xi32, #blocked>"]
        offset, predicate = "%ix", ""
        if collision or sparse:
            lines.extend((f"%period = arith.constant dense<64> : tensor<{shape}xi32, #blocked>",
                          f"%one = arith.constant dense<1> : tensor<{shape}xi32, #blocked>",
                          f"%mod = arith.remui %ix, %period : tensor<{shape}xi32, #blocked>",
                          f"%mask = arith.cmpi ult, %mod, %one : tensor<{shape}xi32, #blocked>"))
            predicate = ", %mask"
            if collision:
                offset = "%mod"
        if phase:
            lines.extend((f"%phase = arith.constant dense<{phase}> : tensor<{shape}xi32, #blocked>",
                          f"%ph = arith.addi {offset}, %phase : tensor<{shape}xi32, #blocked>"))
            offset = "%ph"
        if load:
            lines.append(f"%v = hcug.buffer_load %ptr[{offset}]{predicate} : tensor<{shape}xf32, #blocked>")
        else:
            lines.extend((f"%v = arith.constant dense<0.0> : tensor<{shape}xf32, #blocked>",
                          f"hcug.buffer_store %v, %ptr[{offset}]{predicate} : tensor<{shape}xf32, #blocked>"))
        text = f'''#blocked = #ttg.blocked<{{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
        module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
          tt.func public @compact(%ptr: !tt.ptr<f32>{alignment}) {{
            {chr(10).join(lines)}
            tt.return
          }}
        }}'''
        path = tmp_path / "module.ttgir"; path.write_text(text)
        module = ir.parse_mlir_module(str(path), ctx); module.context = ctx
        assert module.verify()
        context = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid", grid=[1, 1, 1],
                  launch_arity=3, arguments=[dict(index=0, path=[0], kind="pointer", tensor=dict(element_bytes=4, shape=[256], strides=[1]))]),
                  sort_keys=True, separators=(",", ":"))
        scenario = json.dumps(dict(schema="early-layout-scenario-v1", program_id=[0, 0, 0], loop_iterations=[], report_wave_stride=True))
        graph = json.loads(hcu.analyze_early_layout(module, context, STAGE, 65536, 16, 4, scenario))
        node, = graph["memory_accesses"]
        assert graph["input_sha256"] == digest(module.str_nodebug())
        return hcu, module, context, scenario, node
    return make


def offsets_for(compact, waves):
    masks = [int(m, 16) for m in compact["wave_masks"]]
    assert len(masks) == waves
    cursor = compact["first_relative_byte"] % 16
    offsets = []
    for mask in masks:
        for lane in range(64):
            if mask & (1 << lane):
                offsets.append(cursor); cursor += 4
            else:
                offsets.append(-1)
    return offsets


def profile_for(waves, offsets, *, linear=True, compact=None):
    profile = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    # Use a synthetic, distinct endpoint to test key binding and precedence,
    # not the performance of this synthetic kernel or any target measurement.
    profile["buffer_concurrency"] = dict(source="synthetic compact-store test", cases=[dict(direction="store", lane_bytes=4,
        waves_per_cta=waves, packets=1, active_ctas_per_cu=1, lane_pattern="full", packet_order="wave-major", issue_ns=5., completion_ns=11.)])
    profile["buffer_concurrency"]["static_packet_cases"] = [dict(direction="store", lane_bytes=4, waves_per_cta=waves, packets=1,
        active_ctas_per_cu=1, offsets=offsets, wave_endpoints=[dict(issue_ns=7., completion_ns=17.) for _ in range(waves)])]
    if compact is not None:
        profile["buffer_concurrency"]["compact_cases"] = [dict(direction="store", lane_bytes=4, active_ctas_per_cu=1,
            wave_masks=compact["wave_masks"], wave_endpoints=[dict(issue_ns=3., completion_ns=9.) for _ in range(waves)])]
    if linear:
        profile["global_buffer_linear_pricing"] = "missing-geometry-v1"
    else:
        profile.pop("global_buffer_linear_pricing", None)
    return json.dumps(profile, separators=(",", ":"))


def inventory(hcu, module, context, profile):
    identity = digest(module.str_nodebug())
    report = json.loads(hcu.score_early_layout(module, context, STAGE, profile, [1, 1, 1], True, False,
                                                collect_price_keys=True))
    assert digest(module.str_nodebug()) == identity == report.get("input_sha256"), report.get("failure")
    return report


def matching_inventory(report, table):
    inventory = report.get("price_key_inventory", {})
    return [row for row in inventory.get("lookups", ()) if row.get("table") == table]


@pytest.mark.parametrize("waves,phase", [(1, 0), (2, 0), (4, 1), (8, 0)])
def test_exact_compact_key_reconstruction_uses_the_synthetic_static_endpoint(fixture_store, waves, phase):
    hcu, module, context, scene, access = fixture_store(waves=waves, phase=phase)
    geometry = access["buffer_batch_geometry"]
    compact = geometry["compact_mask"]
    assert geometry["packets_per_wave"] == 1 and access["owner_slot_policy"] == "canonical-store-free-variable-masks"
    assert "static_packet_offsets" not in geometry and "nonordinary_static_packet_offsets" not in geometry
    offsets = offsets_for(compact, waves)
    assert [value for value in offsets if value >= 0] == [4*phase]
    raw = inventory(hcu, module, context, profile_for(waves, offsets))
    quoted = matching_inventory(raw, "buffer_concurrency.static_packet_cases")
    assert quoted and any(not row["missing"] and row["keys"][0]["offsets"] == offsets for row in quoted), raw.get("failure", raw)
    off = inventory(hcu, module, context, profile_for(waves, offsets, linear=False))
    assert not matching_inventory(off, "buffer_concurrency.static_packet_cases")


def test_existing_compact_endpoint_has_precedence(fixture_store):
    hcu, module, context, _, access = fixture_store(waves=4)
    compact = access["buffer_batch_geometry"]["compact_mask"]
    offsets = offsets_for(compact, 4)
    raw = inventory(hcu, module, context, profile_for(4, offsets, compact=compact))
    assert matching_inventory(raw, "buffer_concurrency.compact_cases")
    assert not matching_inventory(raw, "buffer_concurrency.static_packet_cases")


@pytest.mark.parametrize("kwargs", [dict(collision=True), dict(sparse=True), dict(aligned=False), dict(load=True)])
def test_noncompact_conflict_unknown_alignment_or_load_has_no_store_fallback(fixture_store, kwargs):
    # A complete proof of one active word per canonical store is deliberately
    # required. Distant active words, duplicate destinations, unknown base
    # residue and loads must not be relabelled as that compact store.
    hcu, module, context, _, access = fixture_store(waves=1, **kwargs)
    offsets = [0] + [-1]*63
    raw = inventory(hcu, module, context, profile_for(1, offsets))
    for row in matching_inventory(raw, "buffer_concurrency.static_packet_cases"):
        assert row["missing"] or row["keys"][0]["offsets"] != offsets or row["keys"][0]["direction"] != "store"
