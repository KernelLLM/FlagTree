import pytest


compiler = pytest.importorskip("triton.backends.hcu.compiler_hcu")
from triton.backends.compiler import GPUTarget
from triton.backends.hcu import layout_atomic_exchange, layout_grid_predicate, layout_keyed_workload
from triton.backends.hcu import layout_loop_operand_span, layout_masked_mean, layout_matrix_pressure


def test_unified_ttgir_pass_binds_all_policies_before_cache_lookup(monkeypatch):
    explicit = {
        "FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE": "local-lds-all-widths",
        "FLAGTREE_EARLY_ANALYTIC_MASKED_MEAN": "1",
        "FLAGTREE_EARLY_ANALYTIC_ATOMIC_EXCHANGE": "1",
        "FLAGTREE_WAVE_LOOP_OPERAND_SPAN": "1",
        "FLAGTREE_WAVE_GRID_PREDICATE_DIRECTION": "1",
        "FLAGTREE_WAVE_KEYED_WORKLOAD": "joint",
        "FLAGTREE_WAVE_GROUPED_READ_PRICE": "1",
        "FLAGTREE_WAVE_DUAL_RECURRENCE_PRICE": "1",
        "FLAGTREE_WAVE_DUAL_PAGED_PRICE": "1",
        "FLAGTREE_WAVE_LINKED_MATRIX_PRICE": "1",
    }
    for key in (*explicit, "FLAGTREE_LAYOUT_TUNING", "FLAGTREE_NICETREE_DP"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(compiler.HIPBackend, "path_to_rocm_clang", staticmethod(lambda: "clang"))
    monkeypatch.setattr(compiler.subprocess, "check_output", lambda *args, **kwargs: "test-compiler")

    backend = compiler.HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    production = backend.hash()
    for key, value in explicit.items():
        monkeypatch.setenv(key, value)
    manual = backend.hash()
    assert manual != production

    for key in explicit:
        monkeypatch.setenv(key, "0")
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    assert backend.uses_default_layout({})
    assert compiler._layout_tuning_pass_kind() is None
    assert layout_matrix_pressure.selected_policy() == layout_matrix_pressure.SYMMETRIC_LOCAL_LDS_POLICY
    assert layout_masked_mean.selected_policy() and layout_atomic_exchange.selected_policy()
    assert layout_loop_operand_span.enabled() and layout_grid_predicate.selected_policy()
    assert layout_keyed_workload.selected_policy() == "keyed-paired-operand-service-v1"
    assert "-k16-x12-" in manual
    named = backend.hash()
    online_suffix = "-register-reduction-pool-v1-rank-states10000-no-deadline"
    assert online_suffix in named
    assert named.replace(online_suffix, "") == manual.replace("-k16-x12-", "-k1-x4-")

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING", "0")
    assert not backend.uses_default_layout({})
    assert backend.hash() != manual


def test_wave_budget_is_bound_before_both_cache_lookups(monkeypatch):
    from triton.backends.hcu.wave_generator.wave_policy import generator_arguments

    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING_PASS", raising=False)
    monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING", raising=False)
    monkeypatch.delenv("FLAGTREE_NICETREE_DP", raising=False)
    monkeypatch.delenv("FLAGTREE_EARLY_ANALYTIC_DEPLOYMENT", raising=False)
    monkeypatch.delenv("FLAGTREE_WAVE_K", raising=False)
    monkeypatch.delenv("FLAGTREE_WAVE_X", raising=False)
    monkeypatch.delenv("FLAGTREE_WAVE_GROUPED_READ_PRICE", raising=False)
    monkeypatch.setattr(compiler, "bind_analytic_options", lambda opts: opts)

    backend = compiler.HIPBackend(GPUTarget("hip", "gfx936", 64))
    options = {"layout_execution_context": "{}"}
    # The JIT computes its in-memory key from the bound kwargs.
    default_binding = backend.bind_layout_num_warps(options)
    assert (default_binding["layout_wave_k"], default_binding["layout_wave_x"]) == (1, 4)
    assert not compiler.policy_setting("FLAGTREE_WAVE_GROUPED_READ_PRICE")

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    legacy = backend.bind_layout_num_warps(options)
    assert (legacy["layout_wave_k"], legacy["layout_wave_x"]) == (16, 12)

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    preset = backend.bind_layout_num_warps(options)
    assert (preset["layout_wave_k"], preset["layout_wave_x"]) == (1, 4)

    from triton.runtime.jit import compute_cache_key

    cache = {}
    specialization = [("*fp32", "")]
    implicit_key = compute_cache_key(cache, specialization, default_binding)
    preset_key = compute_cache_key(cache, specialization, preset)
    assert implicit_key != preset_key
    assert compute_cache_key(cache, specialization, default_binding) == implicit_key

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    equal_budget_legacy = backend.bind_layout_num_warps(options | {"layout_wave_k": 1, "layout_wave_x": 4})
    assert equal_budget_legacy["layout_wave_policy"] != default_binding["layout_wave_policy"]
    legacy_key = compute_cache_key(cache, specialization, equal_budget_legacy)
    assert legacy_key not in (implicit_key, preset_key)

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    monkeypatch.setenv("FLAGTREE_WAVE_K", "4")
    monkeypatch.setenv("FLAGTREE_WAVE_X", "5")
    overridden = backend.bind_layout_num_warps(options)
    assert (overridden["layout_wave_k"], overridden["layout_wave_x"]) == (4, 5)
    explicit = backend.bind_layout_num_warps(options | {"layout_wave_k": 1, "layout_wave_x": 3})
    assert (explicit["layout_wave_k"], explicit["layout_wave_x"]) == (1, 3)
    assert generator_arguments()[:4] == ["--k", "4", "--x", "5"]

    # Direct compile and the JIT pass the same bound values into the disk key.
    from dataclasses import replace

    option = compiler.HIPOptions(arch="gfx936", layout_wave_k=2, layout_wave_x=4)
    assert option.hash() != replace(option, layout_wave_k=4).hash()
    assert option.hash() != replace(option, layout_wave_x=5).hash()

    monkeypatch.setenv("FLAGTREE_WAVE_K", "four")
    with pytest.raises(ValueError, match="FLAGTREE_WAVE_K must be a positive integer"):
        backend.bind_layout_num_warps(options)
    with pytest.raises(ValueError, match="layout_wave_k"):
        backend.bind_layout_num_warps(options | {"layout_wave_k": True})
    with pytest.raises(ValueError, match="layout_wave_x"):
        backend.bind_layout_num_warps(options | {"layout_wave_k": 1, "layout_wave_x": 0})


@pytest.mark.parametrize("report, expected", [
    ({"wave_generation": {}, "initial_num_warps": 4}, 4),
    ({"wave_generation": {}, "deployed_num_warps": 8}, 8),
    (None, 8),
])
def test_rebinding_wave_preserves_the_original_width(report, expected):
    from dataclasses import dataclass
    from types import SimpleNamespace

    from triton.runtime._layout_model_context import bind_context, rebind_compiled_kernel

    @dataclass
    class Options:
        num_warps: int = 4

    def bind(n, grid):
        return bind_context({"n": n}, (("i32", None),), grid)

    calls = []

    def run(n, num_warps, *, grid, warmup):
        assert warmup
        calls.append(num_warps)
        return SimpleNamespace(metadata=SimpleNamespace(layout_execution_context=bind(n, grid)),
                               _layout_rebind_backend_hash="wave")

    metadata = SimpleNamespace(layout_execution_context=bind(4096, (64,)), num_warps=8)
    if report is not None:
        metadata.layout_analytic_search = report
    kernel = SimpleNamespace(metadata=metadata, _layout_rebind_backend_hash="wave",
                             src=SimpleNamespace(fn=SimpleNamespace(arg_names=["n"], run=run)))
    backend = SimpleNamespace(parse_options=lambda _: Options(), hash=lambda: "wave",
                              uses_default_layout=lambda _: True)

    assert rebind_compiled_kernel(kernel, (128,), (4096,), backend) is not None
    assert calls == [expected]


def test_wave_accepts_a_pointer_without_callable_tensor_metadata():
    from types import SimpleNamespace

    from triton.runtime._layout_model_context import bind_context, parse_context

    pointer = SimpleNamespace(dtype="float32", data_ptr=lambda: 4096,
                              shape=(64,), stride=(1,), element_size=lambda: 4)
    arguments = {"x": pointer}
    specialization = (("*fp32", "DS"),)
    context = bind_context(arguments, specialization, (1,))
    assert parse_context(context)["arguments"][0]["tensor"] is None

    # Invalid optional tensor metadata must take the JIT's ValueError fallback.
    pointer.stride = lambda: None
    with pytest.raises(ValueError, match="invalid tensor metadata"):
        bind_context(arguments, specialization, (1,))
