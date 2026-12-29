"""Regression tests for deployment authority and paired duration bounds."""

from dataclasses import FrozenInstanceError, replace
from math import isclose

from triton.backends.hcu.layout_opt.core.decision_evidence import (
    DecisionEvidence,
    PairBinding,
    ScenarioBounds,
    evaluate,
)


BINDING = PairBinding("fixed-program-and-grid", "default-normal-and-abi", "candidate-normal-and-abi")


def quote(*scenarios, **details):
    return DecisionEvidence("normal-service", "complete-path", BINDING, scenarios=scenarios, **details)


def observation(name="a", reference=(120, 150), candidate=(90, 100), **details):
    return ScenarioBounds(name, reference, candidate, **details)


def test_all_scenarios_constrain_gain_and_signed_difference():
    evidence = quote(observation(), observation("b", (115, 140), (95, 100)), coverage=("load", "wait"))
    result = evaluate(evidence, BINDING, expected_scenarios=("a", "b"))
    assert result.qualifies and result.comparable and not result.blocked
    assert result.delta_ns == (15, 60)
    assert result.minimum_speedup == 1.15 and result.direction == "faster"
    assert result.scenario_speedups == (("a", 1.2), ("b", 1.15))
    assert isclose(result.margin_ns, 5)


def test_sign_and_strict_margin_are_separate():
    scenario = observation(reference=(110, 110), candidate=(100, 100))
    result = evaluate(quote(scenario), BINDING)
    assert result.comparable and result.direction == "faster"
    assert not result.qualifies and result.minimum_speedup == 1.10
    assert result.reason == "below-adoption-margin"


def test_unchanged_unknown_common_work_enables_direction():
    scenario = observation(common_proved=True, common_upper=None)
    result = evaluate(quote(scenario), BINDING)
    assert result.delta_ns == (20, 60) and result.direction == "faster"
    assert not result.comparable and not result.qualifies and result.reason == "unknown-common-work"
    assert result.minimum_speedup is None and result.margin_ns is None
    unproved = evaluate(quote(replace(scenario, common_proved=False)), BINDING)
    assert unproved.reason == "unproved-common-work" and unproved.delta_ns is None


def test_bounded_common_work_counts_toward_deployment_margin():
    scenario = observation(reference=(125, 130), candidate=(95, 100), common_proved=True, common_upper=100)
    result = evaluate(quote(scenario), BINDING)
    assert result.qualifies and result.delta_ns == (25, 35)
    assert result.minimum_speedup == (125 + 100) / (100 + 100)
    assert isclose(result.margin_ns, 5)
    result = evaluate(quote(replace(scenario, common_upper=200)), BINDING)
    assert result.comparable and result.direction == "faster"
    assert not result.qualifies and result.margin_ns < 0


def test_worse_candidate_ratio_uses_the_other_endpoint():
    scenario = observation(reference=(80, 84), candidate=(90, 100), common_proved=True, common_upper=100)
    result = evaluate(quote(scenario), BINDING)
    assert result.delta_ns == (-20, -6) and result.direction == "slower"
    assert result.minimum_speedup == 0.8 and not result.qualifies


def test_mixed_scenarios_cannot_prove_a_direction():
    result = evaluate(quote(observation(), observation("b", (80, 80), (100, 100))), BINDING)
    assert result.comparable and not result.qualifies and result.direction == "uncertain"
    assert result.delta_ns == (-20, 60)


def test_exact_binding_and_scenario_inventory():
    evidence = quote(observation(), observation("b"))
    for key in ("context", "reference", "candidate"):
        different = replace(BINDING, **{key: "other"})
        assert evaluate(evidence, different).reason == "unmatched-evidence-binding"
    for expected in ((), ("a",), ("b", "a"), ("a", "c")):
        result = evaluate(evidence, BINDING, expected_scenarios=expected)
        assert result.reason == "incomparable-cost-scenarios" and not result.qualifies
    assert evaluate(quote(observation(), observation()), BINDING).reason == "invalid-scenarios"


def test_invalid_and_repeated_work_is_rejected():
    for bad in ((-1, 200), (1, float("inf")), (float("nan"), 100), (100, 1), (), (True, 100)):
        result = evaluate(quote(observation(reference=bad)), BINDING)
        assert result.reason == "invalid-duration-bounds" and not result.qualifies
    result = evaluate(quote(observation(), coverage=("load", "load")), BINDING)
    assert result.reason == "overlapping-or-invalid-work-coverage"
    assert evaluate(quote(), BINDING).reason == "missing-comparison"


def test_relative_price_requires_same_basis_and_complete_scenarios():
    evidence = quote(relative=(("a", 1.35), ("b", 1.25)), basis="locked", relative_basis="locked")
    result = evaluate(evidence, BINDING, expected_scenarios=("a", "b"))
    assert result.qualifies and result.comparable and result.minimum_speedup == 1.25
    assert result.direction == "faster" and result.delta_ns is None and result.margin_ns is None
    incompatible = replace(evidence, relative_basis="different")
    assert evaluate(incompatible, BINDING, expected_scenarios=("a", "b")).reason == "incomparable-cost-basis"
    assert evaluate(evidence, BINDING).reason == "missing-expected-scenarios"
    incomplete = replace(evidence, relative=(("a", 1.35),))
    assert evaluate(incomplete, BINDING, expected_scenarios=("a", "b")).reason == "incomparable-cost-scenarios"
    weak = replace(evidence, relative=(("a", 0.8), ("b", 0.9)))
    direction = evaluate(weak, BINDING, expected_scenarios=("a", "b")).direction
    assert direction == "uncertain"


def test_physical_constraint_is_binding_specific_and_separate():
    evidence = quote(physical_rejection="verified-hardware-limit")
    result = evaluate(evidence, BINDING)
    assert result.blocked and not result.qualifies and result.reason == "verified-hardware-limit"
    assert not evaluate(evidence, replace(BINDING, candidate="other")).blocked
    for contaminated in (
        replace(evidence, scenarios=(observation(),)),
        replace(evidence, diagnostic_only=True),
        replace(evidence, assumptions=("uncalibrated-limit",)),
        replace(evidence, unresolved=("no-resource-data",)),
    ):
        result = evaluate(contaminated, BINDING)
        assert not result.blocked and result.reason == "invalid-physical-constraint"


def test_diagnostics_and_unresolved_terms_cannot_sign_or_qualify():
    evidence = quote(observation())
    for conditional in (
        replace(evidence, diagnostic_only=True),
        replace(evidence, assumptions=("fixed-clock-unverified",)),
        replace(evidence, unresolved=("shared-service-interaction",)),
    ):
        result = evaluate(conditional, BINDING)
        assert result.delta_ns == (20, 60) and result.minimum_speedup == 1.20
        assert result.direction == "uncertain" and not (result.comparable or result.qualifies or result.blocked)


def test_sequences_are_copied_into_frozen_evidence():
    reference = [100, 120]
    coverage = ["loads"]
    a = observation(reference=reference)
    b = quote(a, coverage=coverage)
    reference[0] = 0
    coverage.append("stores")
    assert a.reference == (100, 120) and b.coverage == ("loads",)
    try:
        b.scope = "other"
    except FrozenInstanceError:
        pass
    else:
        raise AssertionError("evidence must be immutable")
