"""Single-wave distributed broadcast, exact frequency and missing allocation evidence."""
from copy import deepcopy

import pytest

from triton.backends.hcu import layout_prebroadcast as p


def _decision():
    return dict(source=p.RESOURCE_ADMISSION_SOURCE, admitted=False, blocked=False, comparable=False,
                resource_rejections=[p.RESOURCE_UNKNOWN_ALLOCATION, p.RESOURCE_MISSING_LDS_MODE],
                rejection="resource-comparison-unavailable", conservative_speedup=1.2, envelope_speedup=1.14)


@pytest.mark.parametrize("key,val", [
    ("admitted", True), ("blocked", True), ("comparable", True), ("source", "unified-event-calendar"),
    ("rejection", "other"), ("conservative_speedup", 1.1), ("envelope_speedup", 1.1),
    ("resource_rejections", [p.RESOURCE_UNKNOWN_ALLOCATION]),
    ("envelope_speedup", float("inf")), ("conservative_speedup", float("nan")),
    ("resource_rejections", [p.RESOURCE_MISSING_LDS_MODE])])
def test_only_missing_evidence(key, val):
    peer = _decision()
    assert p.missing_exchange(peer)
    assert not p.missing_exchange(peer | {key: val})


@pytest.mark.parametrize("why", ["lost-resident-waves", "lost-projected-resident-waves", "lost-issue-partitions",
                                 "shared-scenarios-regression", "per-CTA-demand-increases",
                                 "nominal-or-loop-advantage-below-minimum", "unknown"])
def test_no_other_rejections(why):
    peer = _decision()
    peer["resource_rejections"].append(why)
    assert not p.missing_exchange(peer)


def _control():
    return dict(region="fn", kind="scf.for", expressions=[1], successors=[],
                scalar_expression_available=True, exact_trips=3)


def test_nested_visits():
    loop = _control()
    assert p.visits([loop, loop | dict(region="fn/a", exact_trips=5)], ["fn/a", "fn/a/b", "fn"]) == (
        ["fn", "fn/a", "fn/a/b"], [1, 3, 15])


@pytest.mark.parametrize("key,val", [
    ("kind", "scf.if"), ("expressions", []), ("successors", [2]), ("exact_trips", False),
    ("scalar_expression_available", False), ("region", "other"), ("exact_trips", -1),
    ("exact_trips", 0), ("exact_trips", None), ("exact_trips", 1.5)])
def test_opaque_trip_rejected(key, val):
    with pytest.raises(ValueError):
        p.visits([_control() | {key: val}], ["fn", "fn/a"])


def _arms():
    ref = dict(visits=[1, 3], contract="original", shared=0, releases=0, pressure=[40, 46],
               groups=4, waves=[8, 7], upper=[[256, 4]],
               inventory=[[0] * 11, [64, 4, 0, 16] + [0] * 7],
               prices=dict(s=[[106, 112], [116, 122]]))
    alt = deepcopy(ref)
    alt.update(shared=64, releases=1, groups=1, upper=[[64, 1]], prices=dict(s=[[96, 100], [99, 100]]))
    alt["inventory"][-1][1:4] = [2, 0, 9]
    return ref, alt


def test_paired_costs():
    a, b = _arms()
    assert p.compare(a, b) == dict(worst=1.06, midpoint=1.11)
    a["prices"]["s"] = [[120, 130], [350, 351]]
    b["prices"]["s"] = [[99, 100], [298, 300]]
    assert p.compare(a, b)["midpoint"] == 470 / 400
    a["groups"] = b["groups"] = 0
    a["prices"]["s"].pop()
    b["prices"]["s"].pop()
    assert p.compare(a, b)["worst"] == 1.2


@pytest.mark.parametrize("pair", [(105, 148), (106, 114), (100, 220), (0, 190), (102, float("inf"))])
def test_joint_bounds(pair):
    a, b = _arms()
    a["prices"]["s"] = [[v, v] for v in pair]
    with pytest.raises(ValueError):
        p.compare(a, b)


@pytest.mark.parametrize("key,val", [
    ("contract", "other"), ("visits", [1, 4]), ("upper", []), ("upper", [[257, 1]]),
    ("upper", [[64, 5]]), ("groups", 0), ("groups", 4), ("waves", [7, 8]),
    ("pressure", [40, 47]), ("waves", []), ("pressure", []), ("prices", {}),
    ("prices", dict(s=[[98, 100], [105, 97]])), ("prices", dict(s=[[98, 100]])), ("releases", 0), ("shared", 0)])
def test_preserve_proof(key, val):
    a, b = _arms()
    with pytest.raises(ValueError):
        p.compare(a, b | {key: val})


@pytest.mark.parametrize("row,col", [(0, 3), (1, 0), (1, 1), (1, 2), (1, 3), (1, 4), (1, 6), (1, 10)])
def test_work_must_not_increase(row, col):
    a, b = _arms()
    b["inventory"][row][col] += 10
    with pytest.raises(ValueError):
        p.compare(a, b)


_IR = """
#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
#t = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 1], order = [1, 0]}>
#s = #ttg.slice<{dim = 0, parent = #t}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @demo(%a: !tt.ptr<f8E4M3FN>, %b: !tt.ptr<f32>, %c: !tt.ptr<f32>) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %base = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #b>
    %ia = tt.splat %a : !tt.ptr<f8E4M3FN> -> tensor<16x!tt.ptr<f8E4M3FN>, #s>
    %ib = tt.splat %b : !tt.ptr<f32> -> tensor<16x!tt.ptr<f32>, #s>
    %dest = tt.splat %c : !tt.ptr<f32> -> tensor<8x16x!tt.ptr<f32>, #t>
    scf.for %iv = %zero to %two step %one : i32 {
      %x = tt.load %ia : tensor<16x!tt.ptr<f8E4M3FN>, #s>
      %f = tt.fp_to_fp %x : tensor<16xf8E4M3FN, #s> -> tensor<16xf32, #s>
      %y = tt.load %ib : tensor<16x!tt.ptr<f32>, #s>
      %v = arith.mulf %f, %y : tensor<16xf32, #s>
      %e = tt.expand_dims %v {axis = 0 : i32} : tensor<16xf32, #s> -> tensor<1x16xf32, #t>
      %q = tt.broadcast %e : tensor<1x16xf32, #t> -> tensor<8x16xf32, #t>
      tt.store %dest, %q : tensor<8x16x!tt.ptr<f32>, #t>
    }
    tt.return
  }
}
"""


@pytest.mark.parametrize("mode", ["positive", "escape", "one", "no-layout", "other-type", "ambiguous"])
def test_native_broadcast(tmp_path, mode):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    src = _IR
    if mode == "escape":
        src = src.replace("      %v =", "      tt.store %ib, %y : tensor<16x!tt.ptr<f32>, #s>\n      %v =")
    if mode == "one":
        src = src.replace("%f, %y", "%f, %f")
    if mode == "no-layout":
        src = src.replace("16xi32, #b", "16xi32, #s")
    if mode == "other-type":
        src = src.replace("f8E4M3FN", "f8E5M2")
    if mode == "ambiguous":
        src = src.replace("      tt.store %dest", """      %r = tt.expand_dims %v {axis = 0 : i32} : tensor<16xf32, #s> -> tensor<1x16xf32, #t>
      %d = tt.broadcast %r : tensor<1x16xf32, #t> -> tensor<8x16xf32, #t>
      tt.store %dest""")
    f = tmp_path / "sample.ttgir"
    f.write_text(src)
    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)
    mod = ir.parse_mlir_module(str(f), ctx)
    mod.context = ctx
    assert mod.verify()
    text = mod.str_nodebug()
    assert hcu.broadcast_software_cast_groups(mod) == (-1 if mode == "other-type" else 2)
    rewritable = mode in ("positive", "other-type")
    assert hcu.distribute_before_broadcast(mod) == (2 if rewritable else 0)
    assert mod.verify()
    after = mod.str_nodebug()
    assert (after != text) == rewritable
    if rewritable:
        assert after.count("tt.load") == 2 and "ttg.convert_layout" in after
        assert hcu.broadcast_software_cast_groups(mod) == (-1 if mode == "other-type" else 1)
    assert not hcu.distribute_before_broadcast(mod)
    assert mod.str_nodebug() == after
