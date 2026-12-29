"""Same-width conditional reads, frequency uncertainty and hard rejection boundaries."""
from copy import deepcopy

import pytest

from triton.backends.hcu import layout_replicated_reads as r


def graph():
    base = dict(scalar_expression_available=True, expressions=["expr"], successors=[])
    return [dict(base, kind="scf.for", region="a", exact_trips=3), dict(base, kind="scf.if", region="a/b")]


@pytest.mark.parametrize("change", [dict(kind="scf.while"), dict(exact_trips=0), dict(exact_trips=None),
                                     dict(exact_trips=True), dict(scalar_expression_available=False),
                                     dict(expressions=[]), dict(successors=[1])])
def test_no_imputed_loop(change):
    visits = graph()
    keys = ["a", "a/b", "a/b/c"]
    assert r.scope(visits, keys) == (3, tuple(keys))
    visits[0].update(change)
    with pytest.raises(ValueError):
        r.scope(visits, keys)


@pytest.mark.parametrize("regions", [["a", "a/b"], ["a", "a/b", "a/b/c", "a/b/d"],
                                      ["a", "a/b", "a/b1/c"], ["a", "a/c", "a/c/d"]])
def test_uncovered_subtree(regions):
    with pytest.raises(ValueError):
        r.scope(graph(), regions)


def pair():
    a = dict(contract="parent", trips=2, shared=32, waves=[4, 4], pressure=[41, 45],
             accesses=dict(store=1, load=5), inventory=[[4] * 8 for _ in range(3)],
             prices={m: [[40, 45], [40, 41], [240, 300]] for m in r.MODES})
    b = deepcopy(a)
    b.update(pressure=[39, 41], prices={m: [[35, 38], [30, 31], [100, 130]] for m in r.MODES})
    b["inventory"][2][2:4] = [1, 3]
    return a, b


def test_cost_then_ratio_never_unpaired_extremes():
    a, b = pair()
    old = deepcopy((a, b))
    result = r.compare(a, b)
    assert (a, b) == old
    assert result["worst"] == 1.2
    assert result["midpoint"] == pytest.approx(360 / 230)
    for m in r.MODES:
        s = result["scenarios"][m]
        assert s["reference"] == [120, 600] and s["alternative"] == [100, 360]
        assert s["midpoint"] != sum(s["ratios"]) / 2
    for left in range(3):
        for right in range(3):
            k = max(left, right)
            assert (120 + k * 240) / (100 + k * 130) >= result["worst"]


@pytest.mark.parametrize("mode", r.MODES)
@pytest.mark.parametrize("cost", [
    [[35, 38], [30, 41], [1, 2]],  # profitable on average but loses the zero path
    [[1, 3], [3, 4], [260, 295]],  # expensive long path
    [[35, 38], [31, 30], [1, 1]], [[-1, 20], [31, 33], [0, 0]],
    [[0, 1], [1, 1], [0, float("inf")]], [[0, 1], [1, 1], [float("nan"), 1]]])
def test_require_every_envelope(mode, cost):
    a, b = pair()
    b["prices"][mode] = cost
    with pytest.raises(ValueError):
        r.compare(a, b)


@pytest.mark.parametrize("left,right", [(105, 200), (110, 110), (112, 107)])
def test_strict_thresholds(left, right):
    a, b = pair()
    a["prices"]["nominal"] = [[left, left], [0, 0], [right, right]]
    b["prices"]["nominal"] = [[100, 100], [0, 0], [100, 100]]
    with pytest.raises(ValueError):
        r.compare(a, b)


@pytest.mark.parametrize("change", [dict(trips=3), dict(contract="other"), dict(shared=33),
                                     dict(waves=[4, 2]), dict(pressure=[36, 46]),
                                     dict(accesses=dict(store=2, load=1)), dict(accesses=dict(store=1, load=6))])
def test_protect_resource_and_writeback(change):
    a, b = pair()
    with pytest.raises(ValueError):
        r.compare(a, b | change)


@pytest.mark.parametrize("region,field,value", [
    (0, 0, 5), (1, 1, 5), (2, 2, 4), (2, 3, 4), (0, 4, 2), (1, 5, 2), (2, 6, 1)])
def test_preserve_geometry(region, field, value):
    a, b = pair()
    b["inventory"][region][field] = value
    with pytest.raises(ValueError):
        r.compare(a, b)


_IR = """
#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
#out = #ttg.blocked<{sizePerThread = [1, 2, 1], threadsPerWarp = [64, 1, 1], warpsPerCTA = [4, 1, 1], order = [1, 2, 0]}>
#l = #ttg.linear<{register = [[1]], lane = [[2], [4], [8], [16], [32], [64]], warp = [[0], [0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @example(%a: !tt.ptr<bf16>, %b: !tt.ptr<bf16>, %c: !tt.ptr<f32>, %cond: i1) {
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %two = arith.constant 2 : i32
    %base = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #b>
    %ia = tt.splat %a : !tt.ptr<bf16> -> tensor<128x!tt.ptr<bf16>, #l>
    %ib = tt.splat %b : !tt.ptr<bf16> -> tensor<128x!tt.ptr<bf16>, #l>
    scf.for %iv = %zero to %two step %one : i32 {
      scf.if %cond {
        %x = tt.load %ia : tensor<128x!tt.ptr<bf16>, #l>
        %y = tt.load %ib : tensor<128x!tt.ptr<bf16>, #l>
        %sum = arith.addf %x, %y : tensor<128xbf16, #l>
        %z = arith.extf %sum : tensor<128xbf16, #l> to tensor<128xf32, #l>
        %q = tt.reshape %z : tensor<128xf32, #l> -> tensor<64x2x1xf32, #out>
        %dst = tt.splat %c : !tt.ptr<f32> -> tensor<64x2x1x!tt.ptr<f32>, #out>
        tt.store %dst, %q : tensor<64x2x1x!tt.ptr<f32>, #out>
      }
    }
    tt.return
  }
}
"""


@pytest.mark.parametrize("mode", ["positive", "escape", "one", "no-layout", "ambiguous"])
def test_native_rewrite_transaction(tmp_path, mode):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    src = _IR
    if mode == "escape":
        src = src.replace("        %sum =", "        tt.store %ib, %x : tensor<128x!tt.ptr<bf16>, #l>\n        %sum =")
    if mode == "one":
        src = src.replace("%x, %y", "%x, %x")
    if mode == "no-layout":
        src = src.replace("128xi32, #b", "128xi32, #l")
    if mode == "ambiguous":
        src = src.replace("        %dst =", """        %v = arith.extf %sum : tensor<128xbf16, #l> to tensor<128xf32, #l>
        %j = tt.reshape %v : tensor<128xf32, #l> -> tensor<64x2x1xf32, #out>
        %dst =""")
    f = tmp_path / "test.ttgir"
    f.write_text(src)
    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)
    mod = ir.parse_mlir_module(str(f), ctx)
    mod.context = ctx
    assert mod.verify()
    text = mod.str_nodebug()
    assert hcu.localize_replicated_reads(mod) == (2 if mode == "positive" else 0)
    assert mod.verify()
    after = mod.str_nodebug()
    if mode == "positive":
        assert "ttg.convert_layout" in after and after != text
    else:
        assert after == text
    assert not hcu.localize_replicated_reads(mod)
    assert mod.str_nodebug() == after
