from types import SimpleNamespace

import pytest


exchange = pytest.importorskip("triton.backends.hcu.layout_atomic_exchange")
compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")


def normal_ttgir(tmp_path, *, matching_waves=False, used_in_address=True, used_in_mask=True, in_loop=True,
                 memory_order="relaxed"):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget

    lane_grid = "[16, 4]" if matching_waves else "[64, 1]"
    body = f"""
      %old = hcug.buffer_atomic_rmw add, {memory_order}, cta, %one, %counter[%offset], %predicate : tensor<128x4xi32, #dst>
      %mask = arith.cmpi sgt, %old, %offset : tensor<128x4xi32, #dst>
      hcug.buffer_store %one, %output[{"%old" if used_in_address else "%offset"}], {"%mask" if used_in_mask else "%predicate"}
        : tensor<128x4xi32, #dst>
"""
    if in_loop:
        body = "    scf.for %induction = %zero to %end step %step : i32 {\n" + body + "    }\n"
    text = f"""
#src = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = [16, 4], warpsPerCTA = [2, 1], order = [1, 0]}}>
#dst = #ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = {lane_grid}, warpsPerCTA = [2, 1], order = [0, 1]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @example(%counter: !tt.ptr<i32>, %output: !tt.ptr<i32>) {{
    %zero = arith.constant 0 : i32
    %end = arith.constant 2 : i32
    %step = arith.constant 1 : i32
    %source = arith.constant dense<1> : tensor<128x4xi32, #src>
    %one = arith.constant dense<1> : tensor<128x4xi32, #dst>
    %offset = tt.splat %zero : i32 -> tensor<128x4xi32, #dst>
    %converted = ttg.convert_layout %source : tensor<128x4xi32, #src> -> tensor<128x4xi32, #dst>
    %predicate = arith.cmpi sgt, %converted, %offset : tensor<128x4xi32, #dst>
{body}
    tt.return
  }}
}}
"""
    path = tmp_path / "example.ttgir"
    path.write_text(text)
    context = ir.context()
    ir.load_dialects(context)
    compiler.HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    module = ir.parse_mlir_module(str(path), context)
    module.context = context
    assert module.verify()
    return module


@pytest.mark.parametrize("kwargs, routes, cross", [
    ({}, 1, 256),
    (dict(matching_waves=True), 1, 0),
    (dict(in_loop=False), 1, 0),
    (dict(used_in_address=False), 0, 0),
    (dict(used_in_mask=False), 0, 0),
    (dict(memory_order="acq_rel"), 0, 0),
])
def test_recurring_store_uses_same_atomic_return_in_address_and_predicate(tmp_path, kwargs, routes, cross):
    observed = exchange.analyze(normal_ttgir(tmp_path, **kwargs))
    assert len(observed) == routes
    assert exchange.measure(observed) == (cross, routes)


def work(demand=100.0, *, trips=10, variable=None):
    scenarios = {
        activity: {metric: demand for metric in exchange.WORK_METRICS}
        for activity, _ in exchange.ACTIVITY
    }
    if variable:
        name, metric, value = variable
        scenarios[name][metric] = value
    return {"work": dict(loops=[dict(source="proof", trips_by_scenario=[trips])],
                         exact_loops=[], scenarios=scenarios)}


def test_work_must_remain_comparable_in_every_scenario():
    assert exchange.comparable_work(work(), work(91.0)) == 91.0
    assert exchange.comparable_work(work(), work(trips=8)) is None
    assert exchange.comparable_work(work(), work(variable=("dense", "vmem_wave_packets", 101.0))) is None


def test_chooser_returns_one_verified_normal_and_preserves_candidate_metadata(tmp_path):
    default = normal_ttgir(tmp_path)
    candidate = normal_ttgir(tmp_path, matching_waves=True)
    reference_row = dict(num_warps=2, trial=0, input_sha256="stable-default")
    selected_row = dict(num_warps=2, trial=1, input_sha256="stable-alternative")
    report = dict(baseline=work(), candidates=[selected_row | work()])
    loaded = []

    def load(row):
        loaded.append(row)
        return (default, {}) if row == reference_row else (candidate, {"normal_metadata": "candidate"})

    choice, evidence = exchange.choose(reference_row, [reference_row, selected_row], report, load)
    assert choice[0] is candidate
    assert choice[1] == {"normal_metadata": "candidate"}
    assert choice[2]["trial"] == 1
    assert loaded == [reference_row, selected_row]
    assert evidence["baseline"]["cross_wave_elements"] == 256
    assert evidence["selected"]["cross_wave_elements"] == 0


def test_wave_key_keeps_off_baseline_and_composes_opt_in(monkeypatch):
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING", raising=False)
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING_PASS", raising=False)
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE", raising=False)
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_MASKED_MEAN", raising=False)
    monkeypatch.delenv(exchange.ENVIRONMENT, raising=False)
    monkeypatch.setattr(compiler.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "clang"))
    monkeypatch.setattr(compiler.subprocess, "check_output", lambda *args, **kwargs: "test compiler")
    wave = SimpleNamespace(target="gfx936", uses_default_layout=lambda _options: True)
    off = SimpleNamespace(target="gfx936", uses_default_layout=lambda _options: False)
    original = compiler.HIPBackend.hash(wave)
    assert exchange.selected_policy() is None
    monkeypatch.setenv(exchange.ENVIRONMENT, "0")
    assert compiler.HIPBackend.hash(wave) == original
    monkeypatch.setenv(exchange.ENVIRONMENT, "1")
    opted_in = compiler.HIPBackend.hash(wave)
    assert f"-{exchange.POLICY}-" in opted_in
    assert opted_in.replace(f"-{exchange.POLICY}", "", 1) == original
    assert compiler.HIPBackend.hash(off) == "test compiler-gfx936"
