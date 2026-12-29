"""Control-plane contracts that may be rare in real frozen pools."""

from dataclasses import make_dataclass
from importlib import import_module
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_r17_mechanisms as guards
from triton.backends.hcu.layout_opt import registry
from triton.backends.hcu.layout_opt.providers import load_provider
from triton.backends.hcu.layout_opt.config.presets import policy_setting
from triton.backends.hcu.layout_opt.config.runtime import apply_context_defaults
from triton.backends.hcu.layout_opt.policy import dispatch


def test_registry_contract(monkeypatch):
    models = registry.SPECIALISTS + registry.PRICE_MODELS
    assert [m.name for m in models] == [
        "matrix_pressure", "masked_mean", "atomic_exchange", "loop_operand_span",
        "grid_predicate_direction", "keyed_workload", "grouped_read_price", "dual_recurrence_price",
        "dual_paged_price", "linked_matrix_price",
    ]
    assert len({m.setting for m in models}) == len(models)
    assert len(set(registry.RECEIPT_MODELS)) == len(registry.RECEIPT_MODELS)
    for spec in models:
        assert spec.name in registry.RECEIPT_MODELS
        assert load_provider(spec).__name__.endswith(".layout_opt.models." + spec.module)
        monkeypatch.setenv(spec.setting, "0")
        monkeypatch.delenv("FLAGTREE_LAYOUT_TUNING_PASS", raising=False)
        assert policy_setting(spec.setting) == "0"
        monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
        assert policy_setting(spec.setting) == "0"
        monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
        assert policy_setting(spec.setting) == spec.preset


@pytest.mark.parametrize("available", [False, True])
@pytest.mark.parametrize("issue", [None, False, True])
def test_context_defaults(available, issue):
    native = SimpleNamespace(passes=SimpleNamespace(ttgpuir=SimpleNamespace()))
    if available:
        native.passes.ttgpuir.matrix_conversion_warp_splits = object()
        native.move_cast_before_replica = object()
    opts = {"layout_analytic_width_issue": issue}
    bound = opts.copy()
    apply_context_defaults(opts, bound, native)
    assert bound["layout_analytic_width_issue"] is (issue is not False)
    assert bound["layout_analytic_lane_locality"] is (issue is not False)
    assert bound["layout_analytic_matrix_conversion"] is (available and issue is not False)
    assert bound["layout_analytic_matrix_cast_placement"] is (available and issue is not False)
    assert bound["layout_analytic_wave_risk"] == "reserve-service"


def test_mmac_veto_stops_guard_chain(monkeypatch):
    monkeypatch.setattr(guards, "validate_prices", lambda p: p)
    monkeypatch.setattr(guards, "sector", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(guards, "collective", lambda *a, **kw: (None, {}))
    monkeypatch.setattr(guards, "mmac", lambda *a, **kw: (None, {"previous_mmac_choice": True}))
    result, audit = guards.choose([dict(num_warps=4, trial=0)], 4, (), {}, {}, None)
    assert result is None
    assert audit["decision"] == "mmac-issue-supply-rejected"
    assert list(audit["checked"]) == ["projected-sector-guard", "projected-collective-guard", "projected-mmac-guard"]


@pytest.mark.parametrize("stage,trace,reason", [
    ("secondary", [], "secondary-no-qualified-cost"),
    ("filtered", [], "wave-risk-filtered-all"),
    ("priced", [1, 2], "frozen-cost-winners-backend-rejected"),
    ("r17", ["guard", 1], "r17-mechanism-winner-backend-rejected"),
    ("special", ["guard", "special", 2], "special-winner-backend-rejected"),
    ("width", ["guard", "special", "width", 1, 2], "frozen-cost-winners-backend-rejected"),
    ("empty", ["guard", "special", "width"], "no-qualified-unified-cost"),
])
def test_terminal_rejections(stage, trace, reason):
    rows = [dict(num_warps=4, trial=i, source="test") for i in (1, 2)]
    seen = []

    def guard():
        seen.append("guard")
        return rows[0] if stage == "r17" else None

    def special():
        seen.append("special")
        return dispatch.WaveProposal.priced(rows[1]) if stage == "special" else None

    def width():
        seen.append("width")
        return (rows if stage == "width" else []), None

    pool = {"admitted": rows if stage in ("priced", "filtered") else []}
    report = {"unified_cost": pool, "wave_secondary": {}}
    result = dispatch.resolve_deployment(
        report, pool, rows if stage == "priced" else [], lambda p: seen.append(p.key[1]),
        secondary={} if stage == "secondary" else None, choose_r17=guard, choose_special=special,
        choose_width=width)
    assert result == (None, reason)
    assert seen == trace


@pytest.mark.parametrize("spec", registry.SPECIALISTS + registry.PRICE_MODELS, ids=lambda spec: spec.name)
def test_legacy_import_identity(spec):
    legacy = "grid_predicate" if spec.name == "grid_predicate_direction" else spec.name
    assert import_module("triton.backends.hcu.layout_" + legacy) is load_provider(spec)


def test_registry_contains_no_loader():
    assert all(not hasattr(spec, "load") for spec in registry.MODELS.values())


def test_rejected_backend_keeps_original_metadata():
    from triton.backends.hcu.layout_opt.backend.attempt import try_ordinary_winner

    def fail(*args, **kwargs):
        raise RuntimeError("bad frozen binding")

    run = SimpleNamespace(options=None, backend_cls=None, metadata={"num_warps": 8},
                          report={"backend_attempts": []}, frozen_normal=None,
                          frozen_normal_identity=fail, root=None, parse_module=None, grid=None,
                          load_verified_event=None, measure_local=None)
    opts = make_dataclass("Options", [("num_warps", int)])(8)
    stages = {}
    result = try_ordinary_winner(
        run, dict(num_warps=4, trial=0, materialized_input_sha256="id"), fail,
        default_options=opts, unified=True, secondary=None, lower_to_assembly=fail,
        validated_stages=stages, persist=lambda: pytest.fail("unexpected commit"),
        prepared=(object(), {"num_warps": 4}))
    assert result is None and not stages and run.metadata == {"num_warps": 8}
    assert run.report["backend_attempts"][0]["reason"] == "bad frozen binding"


def test_commit_publishes_stages_and_metadata_together():
    from triton.backends.hcu.layout_opt.backend.commit import commit_winner

    run = SimpleNamespace(report={}, metadata={"num_warps": 8}, started=0)
    stages, snapshots = {}, []
    attempt = dict(num_warps=4, trial=1)
    arm = object()

    def persist():
        snapshots.append((run.metadata.copy(), run.report["selected_trial"], stages["hsaco"][1]))

    result = commit_winner(run, persist, stages, attempt, arm, {"shared": 128},
                           {"hsaco": (None, b"binary")}, "test")
    assert result is arm
    assert snapshots == [({"num_warps": 4, "shared": 128}, 1, b"binary")]
    assert attempt["status"] == "backend-compilable"


def test_default_reuses_verified_module():
    from triton.backends.hcu.layout_opt.backend.commit import restore_default

    run = SimpleNamespace(report={}, options=SimpleNamespace(num_warps=8), started=0,
                          metadata={}, source=None, backend_cls=None,
                          frozen_normal=lambda *a, **kw: pytest.fail("duplicate suffix"))
    receipts = []
    module = object()
    result = restore_default(run, lambda: receipts.append(run.report.copy()), "wave-risk-filtered-all",
                             module, {"shared": 32}, None)
    assert result is module and run.metadata == {"shared": 32}
    assert receipts[0]["deployment_action"] == "compiler-default"
    assert receipts[0]["fallback_reason"] == "wave-risk-filtered-all"
