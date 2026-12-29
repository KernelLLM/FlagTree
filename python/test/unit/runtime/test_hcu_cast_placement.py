"""Post-selection cast placement preserves the approved width, constraints and rollback path."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_cast_placement as p


def gate():
    opt = SimpleNamespace(arch="gfx936", num_ctas=1, num_warps=2, warp_size=64,
                          layout_analytic_matrix_conversion=True, layout_analytic_resource_fallback_profile="ok",
                          layout_analytic_mmac_operand_placement=False)
    row = dict(num_warps=4, trial=1)
    report = dict(matrix_conversion=dict(winner=[4, 1]), wave_risk=dict(policy="reserve-service",
                  errors=[], removed=[], retained=[[4, 1], [4, 0]]))
    return row, report, opt


def test_reviewed_only():
    assert p.eligible(*gate())


@pytest.mark.parametrize("k,v", [("arch", "gfx942"), ("num_warps", 8), ("num_warps", 4),
                                  ("num_ctas", 2), ("warp_size", 32), ("layout_analytic_matrix_conversion", False),
                                  ("layout_analytic_resource_fallback_profile", ""),
                                  ("layout_analytic_mmac_operand_placement", True)])
def test_platform_and_width(k, v):
    row, report, opt = gate()
    setattr(opt, k, v)
    assert not p.eligible(row, report, opt)


@pytest.mark.parametrize("k,v", [("retained", []), ("retained", [[4, 0]]), ("retained", [[2, 1], [4, 1]]),
                                  ("errors", ["missing"]), ("removed", [1]), ("policy", "off")])
def test_reserve_and_order(k, v):
    row, report, opt = gate()
    report["wave_risk"][k] = v
    assert not p.eligible(row, report, opt)


def test_no_reopening():
    row, report, opt = gate()
    assert not p.eligible(row, dict(report, wave_secondary=dict(used=True)), opt)
    assert not p.eligible(dict(row, trial=0), report, opt)
    assert not p.eligible(row, dict(report, matrix_conversion={}), opt)


def operand():
    dot = dict(available=True, warps_per_cta=8, service="f16_f32_16x16x16",
               lhs_shape=[16, 32], rhs_shape=[32, 16], matrix_warps_per_cta=[2, 4],
               lhs_elements_per_lane=4, rhs_elements_per_lane=2)
    path = dict(lhs=dict(chain=[dict(operation=s) for s in ("tt.trans", "ttg.convert_layout", "tt.fp_to_fp")]),
                rhs=dict(chain=[dict(operation="tt.load")]))
    return dict(available=True, complete=True, input_unchanged=True, dots=[dot, deepcopy(dot)],
                operand_paths=[path, deepcopy(path)])


def test_per_thread_work():
    assert p.matrix._operand(operand(), 8, 64, (4, 1)) == ("lhs", 512, 1, 8)


@pytest.mark.parametrize("counts", [None, (1, 1), (1, 4), (4, 2), (4, True), (4, 0), (5, 1), (4,)])
def test_unbound_count(counts):
    with pytest.raises(ValueError):
        p.matrix._operand(operand(), 8, 64, counts)


@pytest.mark.parametrize("op", ["tt.addptr", "tt.trans", "tt.fp_to_fp", "tt.load"])
def test_unproved_path(op):
    x = operand()
    x["operand_paths"][1]["lhs"]["chain"][1]["operation"] = op
    with pytest.raises(ValueError):
        p.matrix._operand(x, 8, 64, (4, 1))


def pair(monkeypatch):
    def prices(a, profile, slots, modes):
        assert list(slots) == [1, 2] and list(modes) == ["none", "packed"]
        yield "1/nominal/issue-ready/none", a["quote"]
        yield "2/nominal/issue-ready/packed", a["stress"]

    monkeypatch.setattr(p.matrix, "_relative", lambda *args: ["none", "packed"])
    monkeypatch.setattr(p.matrix, "_prices", prices)
    x = dict(arm=dict(register_pressure=dict(peak_words_per_lane=[64, 72]), memory_regions=dict(p=12),
                      normal_shared_bytes=128, resident_cta_limit=2,
                      physical_regions=dict(r=dict(valu_wave_groups=70))), fences=(2, 4), region="r",
             quote=[(10, 11), (20, 21)], stress=[(40, 41), (60, 61)])
    y = deepcopy(x)
    y["arm"]["physical_regions"]["r"]["valu_wave_groups"] -= 8
    y.update(quote=[(7, 8), (11, 12)], stress=[(37, 38), (52, 53)])
    return x, y


def test_aggregate_before_dividing(monkeypatch):
    price = p.compare(*pair(monkeypatch), {})
    assert price["mean"] == 30 / 20 and price["minimum"] == 40 / 38


@pytest.mark.parametrize("k", ["sync", "register", "global", "shared", "valu", "one-loss", "tie"])
def test_no_stress_regression(monkeypatch, k):
    x, y = pair(monkeypatch)
    if k == "sync":
        y["fences"] = (3, 5)
    elif k == "register":
        y["arm"]["register_pressure"]["peak_words_per_lane"][0] += 1
    elif k == "global":
        y["arm"]["memory_regions"]["p"] += 1
    elif k == "shared":
        y["arm"]["normal_shared_bytes"] += 32
    elif k == "valu":
        y["arm"]["physical_regions"]["r"]["valu_wave_groups"] += 8
    elif k == "one-loss":
        y["stress"][1] = (52, 62)
    else:
        y["quote"][0] = (9, 10)
    with pytest.raises(ValueError):
        p.compare(x, y, {})


@pytest.mark.parametrize("phase", ["pass", "proof", "backend"])
def test_private_failure_isolation(monkeypatch, phase):
    class Rejected(Exception):
        pass

    def prepare(*args):
        if phase == "proof":
            raise ValueError("incomplete")
        return "alternate", dict(binding=dict(normal_sha256="modified"))

    def check(module, metadata, normal, binding):
        assert module == "alternate" and normal == binding["normal_sha256"] == "modified"
        metadata["tensordesc_meta"][0] = 9
        if phase == "backend":
            raise Rejected("backend rejection")
        return dict(hsaco="ok")

    monkeypatch.setattr(p, "prepare", prepare)
    report = {}
    attrs = dict(tensordesc_meta=[8])
    ret = p.lower("original", attrs, {}, report, None, (), None, None, None, None, "initial", check, Rejected)
    assert attrs == dict(tensordesc_meta=[8])
    assert report["matrix_cast_placement"]["applied"] == (phase == "pass")
    if phase == "pass":
        assert ret == ("alternate", dict(tensordesc_meta=[9]), dict(hsaco="ok"))
    else:
        assert ret is None and report["matrix_cast_placement"]["rejection"]


def test_flag_hash_and_defaults(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    from triton.runtime._layout_model_context import bind_context
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    opts = dict(layout_execution_context=bind_context({}, [], (2,)))
    default = backend.parse_options(opts.copy())
    assert default.layout_analytic_local_reduction and default.layout_analytic_matrix_cast_placement
    disabled = backend.parse_options(dict(opts, layout_analytic_matrix_cast_placement=False))
    enabled = backend.parse_options(dict(opts, layout_analytic_matrix_cast_placement=True))
    assert default.hash() == enabled.hash() != disabled.hash()
    assert default.layout_analytic_wave_risk == "reserve-service"
    assert not default.layout_analytic_replicated_reads
    assert not backend.parse_options(dict(opts, layout_analytic_matrix_conversion=False)).layout_analytic_matrix_cast_placement
    assert not backend.parse_options({}).layout_analytic_matrix_cast_placement
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_matrix_cast_placement=1))


_IR = """
#b = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [1, 2], order = [1, 0]}>
#q = #ttg.linear<{register = [[0, 8]], lane = [[1, 0], [2, 0], [4, 0], [0, 1], [0, 2], [0, 4]], warp = [[0, 0]], block = []}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @demo(%p: !tt.ptr<f8E4M3FN>) {
    %b = tt.splat %p : !tt.ptr<f8E4M3FN> -> tensor<8x16x!tt.ptr<f8E4M3FN>, #b>
    %v = tt.load %b : tensor<8x16x!tt.ptr<f8E4M3FN>, #b>
    %a = ttg.convert_layout %v : tensor<8x16xf8E4M3FN, #b> -> tensor<8x16xf8E4M3FN, #q>
    %f = tt.fp_to_fp %a : tensor<8x16xf8E4M3FN, #q> -> tensor<8x16xf16, #q>
    tt.return
  }
}
"""


@pytest.mark.parametrize("mode", ["positive", "intervening", "escape", "other", "identity", "wider", "partial"])
def test_typed_private_rewrite(tmp_path, mode):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    src = _IR
    if mode == "intervening":
        src = src.replace("    %f =", "    %u = arith.constant 1 : i32\n    %f =")
    if mode == "escape":
        src = src.replace("    tt.return", "    %u = ttg.convert_layout %a : tensor<8x16xf8E4M3FN, #q> -> tensor<8x16xf8E4M3FN, #b>\n    tt.return")
    if mode == "other":
        src = src.replace("f8E4M3FN", "f8E5M2")
    if mode == "identity":
        src = src.replace(", #q>", ", #b>")
    if mode == "wider":
        src = src.replace("x16xf16,", "x16xf32,")
    if mode == "partial":
        src = src.replace("sizePerThread = [1, 1]", "sizePerThread = [1, 2]")
    f = tmp_path / "normal.ttgir"
    f.write_text(src)
    ctx = ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)
    mod = ir.parse_mlir_module(str(f), ctx)
    mod.context = ctx
    assert mod.verify()
    before = mod.str_nodebug()
    assert hcu.move_cast_before_replica(mod) == ([2, 1] if mode == "positive" else [])
    assert mod.verify()
    after = mod.str_nodebug()
    if mode == "positive":
        assert before != after and after.index("tt.fp_to_fp") < after.index("ttg.convert_layout")
        assert after.count("tt.load") == 1 and after.count("tt.fp_to_fp") == 1
    else:
        assert before == after
    assert not hcu.move_cast_before_replica(mod)
    assert after == mod.str_nodebug()
