"""The fallback estimators can propose a layout, but only the backend may publish it."""
from types import SimpleNamespace

import pytest

decision = pytest.importorskip("triton.backends.hcu.layout_wave_decision")
from triton.backends.hcu import (
    layout_atomic_exchange, layout_grid_predicate, layout_keyed_workload, layout_loop_operand_span,
    layout_masked_mean, layout_matrix_pressure, layout_wave_policy,
)


def forbidden(*args, **kwargs):
    pytest.fail("later policy or backend stage was reached")


def price(trial):
    return dict(num_warps=4, trial=trial, source="event")


def test_retry_frozen_order_without_reopening_fallbacks():
    calls = []

    def attempt(proposal):
        calls.append(proposal.key)
        return "ok" if proposal.key == (4, 2) else None

    ranked = [price(i) for i in (3, 2, 1)]
    assert decision.resolve_wave(ranked, forbidden, forbidden, attempt) == ("ok", None)
    assert calls == [(4, 3), (4, 2)]
    assert decision.resolve_wave(ranked, forbidden, forbidden, lambda p: None) == (
        None, "frozen-cost-winners-backend-rejected")


def test_r17_is_exclusive_and_missing_evidence_stays_default():
    assert decision.resolve_wave([], lambda: price(1), forbidden, lambda p: p.key) == ((4, 1), None)
    assert decision.resolve_wave([], lambda: price(1), forbidden, lambda p: None) == (
        None, "r17-mechanism-winner-backend-rejected")
    assert decision.resolve_wave([], lambda: None, lambda: None, forbidden) == (
        None, "no-qualified-unified-cost")


class Module:
    def verify(self):
        return True

    def get_int_attr(self, name):
        assert name == "ttg.num-warps"
        return 4

    def str_nodebug(self):
        return "normal"


def test_normal_validation_rejects_changed_identity_before_lowering():
    module = Module()
    binding = decision.ordinary_event_identity(module, ["descriptor"])
    for width, options in [(2, {}), (4, {"binding": binding}), (4, {"normal_sha": "changed"})]:
        with pytest.raises(ValueError):
            decision.validate_backend(module, {}, SimpleNamespace(num_warps=width), native=None,
                                      lower=forbidden, make_hsaco=forbidden, **options)


def test_backend_completion_and_failure():
    module = Module()
    metadata = dict(tensordesc_meta=["descriptor"])
    options = SimpleNamespace(num_warps=4)
    binding = decision.ordinary_event_identity(module, metadata["tensordesc_meta"])

    def lower(candidate, opts, private):
        assert candidate is module and opts is options and private is metadata
        return "ir", "asm"

    def link(asm, private, opts):
        assert asm == "asm" and private is metadata and opts is options
        return b"kernel"

    def fail(*args):
        raise RuntimeError("linker rejected candidate")

    with pytest.raises(RuntimeError, match="linker rejected"):
        decision.validate_backend(module, metadata, options, native=None, lower=lower, make_hsaco=fail, binding=binding)
    assert decision.validate_backend(module, metadata, options, native=None, lower=lower,
                                     make_hsaco=link, binding=binding) == {
        "llir": (module, "ir"), "amdgcn": ("ir", "asm"), "hsaco": ("asm", b"kernel")}


@pytest.mark.parametrize("route", [
    "matrix_pressure", "masked_mean", "atomic_exchange", "loop_operand_span",
    "grid_predicate_direction", "keyed_workload", "grouped_read_price", "dual_recurrence_price",
    "dual_paged_price", "linked_matrix_price",
])
def test_specialists_only_propose_a_frozen_member(monkeypatch, route):
    from triton.backends.hcu import (
        layout_dual_paged_price, layout_dual_recurrence_price, layout_grouped_read_price, layout_linked_matrix_price,
    )
    rows = [price(i) for i in (0, 1)]
    options = SimpleNamespace(num_warps=4, layout_execution_context="bound", layout_storage_context="view",
                              layout_analytic_profile="profile")
    report = dict(dynamic_work={"baseline": 1}, transport_estimate={"baseline": 1},
                  wave_generation={"normal_ttgir_checked": {"4": rows + [price(2)]}})
    module, private = Module(), {"tensordesc_meta": [1]}
    arm = dict(rows[1], w=4, t=1, normal_sha256="digest")
    evidence = dict(policy=route, selected=arm)
    for name, provider, enable in [
        ("matrix_pressure", layout_matrix_pressure, "enabled"),
        ("masked_mean", layout_masked_mean, "selected_policy"),
        ("atomic_exchange", layout_atomic_exchange, "selected_policy"),
        ("loop_operand_span", layout_loop_operand_span, "enabled"),
        ("grid_predicate_direction", layout_grid_predicate, "selected_policy"),
        ("keyed_workload", layout_keyed_workload, "selected_policy"),
    ]:
        monkeypatch.setattr(provider, enable, lambda current=name: current == route)
        if name == "loop_operand_span":
            monkeypatch.setattr(provider, "choose", lambda *args: (args[-1](rows[1]), evidence))
        else:
            chosen = (rows[1] if name in ("matrix_pressure", "masked_mean") else
                      (module, private, arm) if name == "atomic_exchange" else (module, private))
            monkeypatch.setattr(provider, "choose", lambda *args, result=chosen: (result, evidence))

    def estimate(modules, default, *args, **kwargs):
        assert [key for key, _ in modules] == [(4, 0), (4, 1)]
        assert default == (4, 0)
        return (4, 1), {"model": {"policy": route}}

    monkeypatch.setattr(layout_wave_policy, "policy_setting",
                        lambda key: "1" if key == "FLAGTREE_WAVE_" + route.upper() else None)
    for name, provider in [("grouped_read_price", layout_grouped_read_price),
                           ("dual_recurrence_price", layout_dual_recurrence_price),
                           ("dual_paged_price", layout_dual_paged_price),
                           ("linked_matrix_price", layout_linked_matrix_price)]:
        enables = "eligible_context" if name == "linked_matrix_price" else "accepts_context"
        monkeypatch.setattr(provider, enables, lambda *args: True)
        monkeypatch.setattr(provider, "choose_" + name, estimate)

    proposal = decision.propose_special(rows, rows[0], report, options, [1, 1, 1], None, None, "stage",
                                        lambda w, t: (module, private), forbidden)
    assert proposal.key == (4, 1) and route in report
    assert proposal.policy == (None if route == "atomic_exchange" else route)
    if route in ("matrix_pressure", "masked_mean"):
        assert proposal.normal_sha == "digest" and proposal.prepared is None
    else:
        assert proposal.prepared == (module, private)
    assert "deployment_action" not in report and "selected_trial" not in report
    assert decision.resolve_wave([], lambda: None, lambda: proposal, lambda p: None) == (
        None, "special-winner-backend-rejected")
