from types import SimpleNamespace

import pytest


mean = pytest.importorskip("triton.backends.hcu.layout_masked_mean")
compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")


def dynamic(values, *, width=4, trial=0, key="default", compute=0, issue=4,
            loops=(), indirect=False, unavailable=()):
    return dict(num_warps=width, trial=trial, input_sha256=key,
                ready_issue_waves_ctas={"2/0": (issue, 8, 8 // width)}, unavailable=unavailable,
                work=dict(runtime_tensor_contents_used=False, loops=loops,
                          memory_operations=[dict(data_dependent_address=indirect)],
                          scenarios={name: dict(service_demand_ns=value, compute_service_ns_cu=compute)
                                     for (name, _), value in zip(mean.SCENARIO_WEIGHTS, values, strict=True)}))


def test_average_and_issue_floor():
    reference = dynamic((80, 120, 160), issue=4)
    candidate = dynamic((40, 60, 80), issue=2, compute=35,
                        unavailable=("dynamic service reduces issue or resident supply",))
    assert mean.mean_service(reference, reference) == 120
    assert mean.mean_service(candidate, reference) == 72.5


@pytest.mark.parametrize("changes", [
    dict(loops=({"min_trips": 0, "max_trips": 10},)),
    dict(indirect=True),
    dict(unavailable=("dynamic work differs from the reference contract",)),
    dict(unavailable=("unpriced dynamic atomics",)),
    dict(issue=0),
])
def test_unsupported_work_keeps_incumbent(changes):
    reference = dynamic((80, 120, 160))
    assert mean.mean_service(dynamic((40, 60, 80), **changes), reference) is None


def module(tmp_path, spare=8, *, order=(0, 1), alignment=16, limit=16384, load_again=False):
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    config = f"""
#src = #ttg.blocked<{{sizePerThread = [{spare}], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}}>
#parent = #ttg.blocked<{{sizePerThread = [1, 8], threadsPerWarp = [32, 2],
                        warpsPerCTA = [1, 1], order = [{order[0]}, {order[1]}]}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @example(%ptr: !tt.ptr<bf16> {{tt.divisibility = {alignment} : i32}}) {{
    %n = arith.constant 512 : i32
    %limit = arith.constant dense<{limit}> : tensor<512xi32, #src>
    %pid = tt.get_program_id x : i32
    %tile = arith.muli %pid, %n : i32
    %start = tt.splat %tile : i32 -> tensor<512xi32, #src>
    %seq = tt.make_range {{end = 512 : i32, start = 0 : i32}} : tensor<512xi32, #src>
    %offset = arith.addi %seq, %start : tensor<512xi32, #src>
    %mask = arith.cmpi slt, %offset, %limit : tensor<512xi32, #src>
    %read = hcug.buffer_load %ptr[%offset], %mask : tensor<512xbf16, #src>
    %cv = ttg.convert_layout %read : tensor<512xbf16, #src> -> tensor<512xbf16, #ttg.slice<{{dim = 1, parent = #parent}}>>
    {"%repeat = ttg.convert_layout %read : tensor<512xbf16, #src> -> tensor<512xbf16, #ttg.slice<{dim = 1, parent = #parent}>>" if load_again else ""}
    tt.return
  }}
}}
"""
    path = tmp_path / "example.ttgir"
    path.write_text(config)
    context = ir.context()
    ir.load_dialects(context)
    compiler.HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    result = ir.parse_mlir_module(str(path), context)
    result.context = context
    assert result.verify()
    return result


@pytest.mark.parametrize("width, order, expected", [
    (8, (0, 1), (1, 16)),
    (4, (1, 0), (2, 8)),
    (2, (0, 1), (4, 4)),
])
def test_normal_read_terms_in_current_ttgir(tmp_path, width, order, expected):
    terms = mean.normal_read_terms(module(tmp_path, width, order=order))
    assert (terms["load_groups"], terms["remote_sources"]) == expected


@pytest.mark.parametrize("changes", [dict(limit=16383), dict(alignment=8), dict(load_again=True)])
def test_normal_read_terms_fail_closed(tmp_path, changes):
    assert mean.normal_read_terms(module(tmp_path, **changes)) is None


def test_near_tie_uses_only_same_width_and_validated_normal(tmp_path):
    reference = dynamic((100, 100, 100))
    candidates = [
        dynamic((70, 70, 70), width=1, trial=0, key="bulk"),
        dynamic((70.1, 70.1, 70.1), width=1, trial=3, key="balanced"),
        dynamic((70.5, 70.5, 70.5), width=1, trial=2, key="scatter"),
        dynamic((70.2, 70.2, 70.2), width=2, trial=3, key="other-width"),
        dynamic((70.8, 70.8, 70.8), width=1, trial=1, key="outside-margin"),
    ]
    modules = {"bulk": module(tmp_path, 8), "balanced": module(tmp_path, 4, order=(1, 0)),
               "scatter": module(tmp_path, 2)}
    rows = [{key: candidate[key] for key in ("num_warps", "trial", "input_sha256")} for candidate in candidates]
    report = {"baseline": reference, "candidates": candidates}
    chosen, evidence = mean.choose(rows, report, lambda row: modules[row["input_sha256"]])
    assert chosen == rows[1]
    assert evidence["mean_selection"]["trial"] == 0
    assert {term["trial"] for term in evidence["layout_comparison"]["alternatives"]} == {0, 2, 3}
    assert len(evidence["selected"]["normal_sha256"]) == 64
    del modules["scatter"]
    chosen, evidence = mean.choose(rows, report, lambda row: modules.get(row["input_sha256"]))
    assert chosen == rows[0]
    assert evidence["layout_comparison"]["unavailable"] == "retained normal TTGIR unavailable"


def test_average_does_not_load_normal_below_speedup_threshold():
    reference = dynamic((110, 110, 110))
    candidate = dynamic((100, 100, 100), width=1, key="candidate")
    chosen, _ = mean.choose([candidate], dict(baseline=reference, candidates=[candidate]),
                            lambda row: pytest.fail("below threshold"))
    assert chosen is None


def test_explicit_opt_in_has_independent_wave_cache_key(monkeypatch):
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING", raising=False)
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING_PASS", raising=False)
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE", raising=False)
    monkeypatch.delenv(mean.ENVIRONMENT, raising=False)
    monkeypatch.setattr(compiler.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "clang"))
    monkeypatch.setattr(compiler.subprocess, "check_output", lambda *args, **kwargs: "test compiler")
    wave = SimpleNamespace(target="gfx936", uses_default_layout=lambda _options: True)
    off = SimpleNamespace(target="gfx936", uses_default_layout=lambda _options: False)
    regular = compiler.HIPBackend.hash(wave)
    assert mean.selected_policy() is None
    monkeypatch.setenv(mean.ENVIRONMENT, "0")
    assert compiler.HIPBackend.hash(wave) == regular
    monkeypatch.setenv(mean.ENVIRONMENT, "1")
    opted_in = compiler.HIPBackend.hash(wave)
    assert f"-{mean.POLICY}-" in opted_in
    assert opted_in.replace(f"-{mean.POLICY}", "", 1) == regular
    assert compiler.HIPBackend.hash(off) == "test compiler-gfx936"
