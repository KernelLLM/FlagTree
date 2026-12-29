"""Descriptor-bound Normal capacity and resource migration on the HCU CPU path."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from triton._C.libtriton import hcu, ir
from triton.backends.compiler import GPUTarget
from triton.backends.hcu.compiler import HIPBackend
from triton.backends.hcu.layout_opt.context import SearchContext
from triton.backends.hcu.layout_opt.core.identity import digest, ordinary_event_identity
from triton.backends.hcu.layout_opt.core.physical import (
    LDS_ALLOCATION_PREFIX,
    NORMAL_LDS_MODE,
    PhysicalAnalysis,
    PhysicalInputs,
)
from triton.backends.hcu.layout_opt.core.profiles import bundled_layout_price
from triton.backends.hcu.layout_opt.models.control import default_source_cost
from triton.backends.hcu.layout_opt.scheduling.evaluator import score_resource_fallback
from triton.backends.hcu.layout_opt.scheduling.issue_supply import supply


def make_module(tmp_path, *, warps=4, live_allocation=True):
    init = """
    %s = ttg.local_alloc %data : (tensor<128xi32, #blocked>) ->
         !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable>
    %result = ttg.local_load %s : !ttg.memdesc<128xi32, #shared, #ttg.shared_memory, mutable> ->
              tensor<128xi32, #blocked>
    """
    path = tmp_path / f"normal-{warps}.ttgir"
    path.write_text(f"""
#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [{warps}], order = [0]}}>
#shared = #ttg.swizzled_shared<{{vec = 1, perPhase = 1, maxPhase = 1, order = [0]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {warps} : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @allocation_contract(%out: !tt.ptr<i32> {{tt.divisibility = 16 : i32}}) {{
    %idx = tt.make_range {{end = 128 : i32, start = 0 : i32}} : tensor<128xi32, #blocked>
    %data = arith.constant dense<1> : tensor<128xi32, #blocked>
    {init if live_allocation else ""}
    hcug.buffer_store {"%result" if live_allocation else "%data"}, %out[%idx] : tensor<128xi32, #blocked>
    tt.return
  }}
}}
""")
    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    assert module.verify()
    return module


def make_pool(modules):
    binding = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                              grid=[1, 1, 1], launch_arity=3, arguments=[
                                  dict(index=0, path=[0], kind="pointer",
                                       tensor=dict(element_bytes=4, shape=[128], strides=[1]))]))
    options = SimpleNamespace(arch="gfx936", num_warps=4, layout_execution_context=binding,
                              layout_analytic_resource_fallback_profile=bundled_layout_price("PROFILE.json"))

    def normal(warps, trial, metadata, *, compiler_default):
        metadata["tensordesc_meta"] = [trial]
        return modules[trial]

    run = SearchContext(None, options, (1, 1, 1), HIPBackend, {}, {}, "", 0, None, None, None, {},
                        normal, lambda _, trial, **__: ordinary_event_identity(modules[trial], [trial]))
    rows = [dict(num_warps=mod.get_int_attr("ttg.num-warps"), trial=trial,
                 materialized_input_sha256=digest(f"materialized-{trial}"),
                 input_sha256=digest(f"early-{trial}")) for trial, mod in enumerate(modules)]
    return run, rows


def test_measures_real_allocator_with_exact_descriptor_binding_and_private_clone(tmp_path):
    module = make_module(tmp_path)
    original = module.str_nodebug()
    run, rows = make_pool([module, module])
    run.physical.bind(rows)
    first, second = [run.physical.capacity(module, row) for row in rows]
    assert first["available"] and first["allocated_bytes"] == second["allocated_bytes"] == 512
    assert first["normal_sha256"] == second["normal_sha256"] == digest(original)
    assert first["normal_with_abi_sha256"] != second["normal_with_abi_sha256"]
    assert first["allocation_config"]["prefix"] == LDS_ALLOCATION_PREFIX
    assert first["allocation_config"]["target"] == "gfx936"
    assert len(run.report["physical_inputs"]["normal_lds_capacity"]) == 2
    assert run.report["physical_inputs"]["shared_misses"] == 2
    first["allocation_config"]["target"] = "changed"
    assert run.physical.capacity(module, rows[0])["allocation_config"]["target"] == "gfx936"
    with pytest.raises(ValueError, match="unbound physical input"):
        run.physical.capacity(module, dict(rows[0], normal_ttgir_sha256=second["normal_with_abi_sha256"]))
    assert module.str_nodebug() == original and module.get_int_attr("ttg.shared") is None


def test_instrumentation_keeps_allocation_unavailable(tmp_path, monkeypatch):
    run, rows = make_pool([make_module(tmp_path)])
    monkeypatch.setattr(HIPBackend, "instrumentation", object())
    run.physical.bind(rows)
    receipt, = run.report["physical_inputs"]["normal_lds_capacity"]
    assert receipt["allocated_bytes"] is None and not receipt["available"]
    assert receipt["allocation_config"]["instrumentation_active"]
    assert "instrumentation" in receipt["reason"]


def test_normal_capacity_is_not_expanded_into_early_padding_scenarios():
    caps = dict(wave_size=64, register_allocation_words_per_wave=256, register_words_per_cu=65536,
                shared_allocation_bytes_per_cta=256, shared_bytes_per_cu=65536,
                max_ctas_per_cu=16, max_waves_per_cu=32)
    pressure = dict(num_warps=4, pressure_available=True, packed_words_per_thread=20,
                    unpacked_words_per_thread=40)
    normal = dict(pressure, normal_lds_capacity=dict(available=True, allocated_bytes=40000))
    early = dict(pressure, shared_candidates={"current_attributes": 40000})
    measured = supply(normal, caps, [1, 2], 4, align_shared_modes=True)
    assert set(measured) == {(packing, NORMAL_LDS_MODE, group)
                             for packing in ("packed", "unpacked") for group in (1, 2)}
    assert set(measured.values()) == {(4, 4)}
    assert len(supply(early, caps, [1, 2], 4, align_shared_modes=True)) == 12
    normal["normal_lds_capacity"]["available"] = False
    assert supply(normal, caps, [1, 2], 4, align_shared_modes=True) == {}


def test_native_normal_service_used_for_resources_and_capacity_survives_service_failure(tmp_path, monkeypatch):
    modules = [make_module(tmp_path, live_allocation=False), make_module(tmp_path, warps=2)]
    run, rows = make_pool(modules)
    run.physical.bind(rows)
    native = PhysicalAnalysis(hcu, run.physical)
    marker_reader = default_source_cost._read_normal_service

    def selective_service(native, module, context, payload, grid):
        if module is modules[1]:
            raise ValueError("intentional separate service failure")
        return marker_reader(native, module, context, payload, grid)

    probe = Mock(side_effect=selective_service)
    monkeypatch.setattr(default_source_cost, "_read_normal_service", probe)
    report = score_resource_fallback(dict(unified_baseline=rows[0], unified_rows=rows),
                                     run.options, run.grid, native, "", run.physical.read, run.physical.read,
                                     candidate_keys={(2, 1)})
    ref, failed = report["scores"]
    assert probe.call_count == 2
    assert ref["service_demand_ns"] > 0 and ref["failure"] is None
    assert ref["normal_lds_capacity"]["allocated_bytes"] == 0
    assert failed["failure"] == "intentional separate service failure"
    assert failed["normal_lds_capacity"]["allocated_bytes"] == 512
    assert report["seed_replays"] == 0 and report["normal_scores"] == 2
    run.physical.verify()


def test_risk_reuses_frozen_normal_readers_and_service(tmp_path):
    modules = [make_module(tmp_path, live_allocation=False), make_module(tmp_path, warps=2)]
    run, rows = make_pool(modules)
    with pytest.raises(ValueError, match="frozen pool"):
        run.physical.analysis(hcu)
    run.physical.bind(rows)
    first = run.physical.analysis(hcu)
    for stage in ("scoring", "review"):
        native = run.physical.analysis(hcu)
        assert native is first
        audit = score_resource_fallback(dict(unified_baseline=rows[0], unified_rows=rows),
                                        run.options, run.grid, native, "", run.physical.read, run.physical.read,
                                        candidate_keys={(2, 1)})
        assert [entry["normal_lds_capacity"]["allocated_bytes"] for entry in audit["scores"]] == [0, 512]
        assert all(entry["failure"] is None for entry in audit["scores"])
        assert run.physical.stats["service_misses"] == 2
        assert run.physical.stats["service_hits"] == (2 if stage == "review" else 0)
    with pytest.raises(ValueError, match="inconsistent native"):
        run.physical.analysis(object())
    run.physical.verify()
