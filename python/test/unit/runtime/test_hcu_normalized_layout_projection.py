"""Check that a pointer re-layout alias gets the same scored TTGIR as its seed."""

import hashlib
import json

import pytest


def test_unified_projection_folds_pointer_layout_alias(tmp_path, monkeypatch):
    compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.layout_unified_scoring import (
        UNIFIED_SCORE_PROJECTION_VERSION, same_scored_layout,
    )

    monkeypatch.delenv("FLAGTREE_NICETREE_DP", raising=False)
    backend = compiler.HIPBackend(GPUTarget("hip", "gfx936", 64))
    options = backend.parse_options({"num_warps": 8})
    context = ir.context()
    ir.load_dialects(context)
    backend.load_dialects(context)

    template = """
#base = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
#alternate = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [8], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 8 : i32,
                   ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @kernel(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>, %n: i32) {
    %i = tt.make_range {end = 4096 : i32, start = 0 : i32} : tensor<4096xi32, #base>
    %size = tt.splat %n : i32 -> tensor<4096xi32, #base>
    %mask = arith.cmpi slt, %i, %size : tensor<4096xi32, #base>
    %base = tt.splat %in : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>, #base>
    %ptr = tt.addptr %base, %i : tensor<4096x!tt.ptr<f32>, #base>, tensor<4096xi32, #base>
    LOAD_VARIANT
    %out_base = tt.splat %out : !tt.ptr<f32> -> tensor<4096x!tt.ptr<f32>, #base>
    %out_ptr = tt.addptr %out_base, %i : tensor<4096x!tt.ptr<f32>, #base>, tensor<4096xi32, #base>
    tt.store %out_ptr, %value, %mask : tensor<4096x!tt.ptr<f32>, #base>
    tt.return
  }
}
"""
    seed = "%value = tt.load %ptr, %mask : tensor<4096x!tt.ptr<f32>, #base>"
    alternate = """
    %ptr2 = ttg.convert_layout %ptr : tensor<4096x!tt.ptr<f32>, #base> -> tensor<4096x!tt.ptr<f32>, #alternate>
    %mask2 = ttg.convert_layout %mask : tensor<4096xi1, #base> -> tensor<4096xi1, #alternate>
    %loaded = tt.load %ptr2, %mask2 : tensor<4096x!tt.ptr<f32>, #alternate>
    %value = ttg.convert_layout %loaded : tensor<4096xf32, #alternate> -> tensor<4096xf32, #base>
"""
    projected_sha = []
    materialized_sha = []
    for index, variant in enumerate((seed, alternate)):
        source = tmp_path / f"variant-{index}.ttgir"
        source.write_text(template.replace("LOAD_VARIANT", variant))
        candidate = ir.parse_mlir_module(str(source), context)
        candidate.context = context
        assert candidate.verify()
        materialized_sha.append(hashlib.sha256(candidate.str_nodebug().encode()).hexdigest())
        trace = tmp_path / f"trace-{index}"
        report = json.loads(hcu.run_early_layout_search(
            candidate, "", "{}", [1, 1, 1], "0" * 64, trials=1, candidates=1, beam_width=1,
            trace_path=str(trace), project_layouts=True, hoist_loop_offsets=False,
            unified_analytic_search=True, **backend._layout_address_options(options),
        ))
        assert report["scoring_projection"] == UNIFIED_SCORE_PROJECTION_VERSION
        row, = report["trials"]
        assert row["materialized_input_sha256"] == materialized_sha[-1]
        assert hashlib.sha256(candidate.str_nodebug().encode()).hexdigest() == materialized_sha[-1]
        fingerprint = row["scored_input_sha256"]
        name = "scored-candidate-0.ttgir" if fingerprint != materialized_sha[-1] else "candidate-0.ttgir"
        projected = ir.parse_mlir_module(str(trace / name), context)
        projected.context = context
        assert hashlib.sha256(projected.str_nodebug().encode()).hexdigest() == fingerprint
        ordinary = backend.make_ttgir_after_layout_slot(candidate, {}, options)
        assert same_scored_layout(hcu, projected, ordinary)
        projected_sha.append(fingerprint)

    assert materialized_sha[0] != materialized_sha[1]
    assert projected_sha[0] == projected_sha[1]
