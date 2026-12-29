"""Prices and bounds have independent scopes. Only complete pairs reach admission."""

import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.core.contributions import Contribution
from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.models import calibrated as quotes
from triton.backends.hcu.layout_opt.models import grouped_read_price as grouped
from triton.backends.hcu.layout_opt.policy.calibrations import compare_phase
from triton.backends.hcu.layout_opt.policy.integration import integrate
from triton.backends.hcu.layout_opt.registry import R17_ORDER

REF, ARM = (4, 0), (2, 1)


def member(key):
    return dict(num_warps=key[0], trial=key[1], materialized_input_sha256=str(key), input_sha256="early-" + str(key))


ROWS = [member(REF), member(ARM)]


def pair(key):
    return dict(normal_sha256="normal-" + str(key), normal_with_abi_sha256="abi-" + str(key))


def grouped_term(key, read, alias, sha="independent"):
    entry = dict(identity=key, key="physical", predicted_ns=dict(distinct=read, inplace=alias))
    return quotes.quote_contribution(quotes.GROUPED, SimpleNamespace(INDEPENDENT_PRICE=dict(training_sha256=sha)),
                                     dict(calibration=sha, grid=48), entry, pair(key))


def test_real_grouped_quote_calls_geometry_before_any_nomination(monkeypatch):
    data = grouped.INDEPENDENT_PRICE
    active = data["grid_anchors"][0]
    size = active // data["ctas_per_group"]
    cols = data["group_elements"]
    grid = [active, 1, 1]
    arguments = [dict(index=i, tensor=dict(shape=[size, cols], element_bytes=2, strides=strides))
                 for i, strides in enumerate(([cols, 1], [1, 0], [cols, 1]))]
    ctx = dict(schema="hcu-layout-execution-context-v1", grid=grid, arguments=arguments)
    options = SimpleNamespace(arch="gfx936", layout_execution_context=json.dumps(ctx))
    keys = list(data["prices"])
    monkeypatch.setattr(quotes, "policy_setting", lambda name: "1" if name.endswith("GROUPED_READ_PRICE") else "0")
    monkeypatch.setattr(grouped, "choose_grouped_read_price", lambda *a: pytest.fail("legacy nominated"))
    monkeypatch.setattr(grouped, "describe", lambda module, *args: keys[module.trial])
    monkeypatch.setattr(grouped, "physical_digest", lambda k: k)
    seen = []

    def load(w, t):
        seen.append((w, t))
        return SimpleNamespace(trial=t, verify=lambda: True, get_int_attr=lambda name: w,
                               str_nodebug=lambda: f"arith.addf ttg.convert_layout ttg.convert_layout w={w}"), {}

    terms, diagnostic = quotes.collect_prices(ROWS, ROWS[0], options, grid, None, None, load)
    assert seen == [REF, ARM]
    assert diagnostic[quotes.GROUPED]["status"] == "collected"
    assert [t.key for t in terms[quotes.GROUPED]] == [REF, ARM]
    assert dict(terms[quotes.GROUPED][0].scenarios) == grouped.price_region(keys[0], active)
    seen.clear()
    terms, diagnostic = quotes.collect_prices(ROWS, ROWS[0], options, [1, 1, 1], None, None, load)
    assert not seen and diagnostic[quotes.GROUPED]["status"] == "error"
    stale = [dict(ROWS[0], normal_ttgir_sha256="stale"), ROWS[1]]
    terms, diagnostic = quotes.collect_prices(stale, stale[0], options, grid, None, None, load)
    assert diagnostic[quotes.GROUPED]["status"] == "unavailable" and not terms[quotes.GROUPED]


@pytest.mark.parametrize("time,other,admitted", [(60., 60., True), (60., 100., False), (60., 130., False)])
def test_both_aliases_strict_margin_and_abi(time, other, admitted):
    base = grouped_term(REF, 150, 110)
    change = grouped_term(ARM, time, other)
    [evidence] = compare_phase(quotes.GROUPED, [base, change], ROWS, REF)
    assert evidence["admitted"] is admitted
    assert evidence["normal_pair"] == dict(reference="abi-" + str(REF), candidate="abi-" + str(ARM))
    assert set(evidence["scenario_speedups"]) == {"distinct", "inplace"}


def test_grid_or_reference_and_calibration_mismatch_have_no_fallback_division():
    base, change = grouped_term(REF, 150, 110), grouped_term(ARM, 40, 40, sha="foreign")
    assert not compare_phase(quotes.GROUPED, [change], ROWS, REF)
    [evidence] = compare_phase(quotes.GROUPED, [base, change], ROWS, REF)
    assert not evidence["comparable"] and not evidence["admitted"]
    for count in (0, -1, None, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            grouped_term(REF, 40, count)


def recurrent(key, times, hi):
    point = dict(identity=key, ordinary_ttgir_sha256=pair(key)["normal_sha256"],
                 normalized_score_ttgir_sha256="projected", predicted_ns=times, optimistic_ns=[v - 10 for v in times],
                 pessimistic_ns=hi, physical_point={"layout": key}, remainder=dict(typical_ns=10), cold_dependency_ns=12)
    provider = SimpleNamespace(INDEPENDENT_SERVICE=dict(training_sha256="source"))
    evidence = dict(model=dict(calibration="source"), remaining_assumption="explicit sensitivity")
    return quotes.quote_contribution(quotes.RECURRENCE, provider, evidence, point, pair(key))


def test_recurrence_needs_the_same_complete_disjoint_processes():
    base = recurrent(REF, [110., 110.], [120., 120.])
    fast = recurrent(ARM, [60., 60.], [70., 80.])
    parts = fast.facts["components_ns"]
    assert sum(dict(p)["process-0"] for p in parts.values()) == 60.
    [result] = compare_phase(quotes.RECURRENCE, [base, fast], ROWS, REF)
    assert result["admitted"] and result["conservative_speedup"] == 100. / 80.
    slow = recurrent(ARM, [60., 60.], [70., 100.])
    assert not compare_phase(quotes.RECURRENCE, [base, slow], ROWS, REF)[0]["admitted"]
    assert not compare_phase(quotes.RECURRENCE, [base, fast], [*ROWS, member((8, 1))], REF)
    with pytest.raises(ValueError):
        recurrent(ARM, [60., 60.], [50., 80.])


@pytest.mark.parametrize("validated,robust,wins", [("A", True, True), ("B", True, False), ("A", False, False)])
def test_paged_physical_reference_and_regime_binding(validated, robust, wins):
    record = dict(source_plan_sha256="same", independent_robust_gain=robust, validated_reference_key=validated)
    provider = SimpleNamespace(INDEPENDENT_PRICE=dict(additional=dict(view={"A": record, "B": record})),
                               PRICE_SHA256="manifest", SCENARIOS={"cold", "hot"})
    terms = []
    for key, physical, ns in [(REF, "A", 12.), (ARM, "B", 10.)]:
        point = dict(identity=key, independent_plan_sha256="same", key=physical, ns=dict(cold=ns, hot=ns))
        terms.append(quotes.quote_contribution(quotes.PAGED, provider, dict(model=dict(backing="view")), point, pair(key)))
    assert compare_phase(quotes.PAGED, terms, ROWS, REF)[0]["admitted"] is wins
    with pytest.raises(ValueError):
        quotes.quote_contribution(quotes.PAGED, provider, dict(model=dict(backing="view")),
                                  dict(point, ns=dict(hot=ns)), pair(ARM))


def pool(*, closed=False, admitted=False):
    previous = dict(ROWS[1], source="old", rejection="closed" if closed else None,
                    comparable=admitted, admitted=admitted, blocked=closed, evidence_sources=["old"])
    return dict(reference=list(REF), reference_identity=ROWS[0], decisions=[previous], admitted=[previous] if admitted else [],
                uncovered=[] if (admitted or closed) else [list(ARM)])


def test_calibrated_price_cannot_override_an_event_or_a_veto():
    calibrated = {quotes.GROUPED: [grouped_term(REF, 20, 24), grouped_term(ARM, 10, 12)]}
    merged, _ = integrate(pool(), ROWS, {}, calibrated, {})
    assert merged["admitted"][0]["source"] == quotes.GROUPED and not merged["uncovered"]
    for old in [pool(closed=True), pool(admitted=True)]:
        merged, _ = integrate(old, ROWS, {}, calibrated, {})
        assert merged["decisions"] == old["decisions"] and merged["admitted"] == old["admitted"]


@pytest.mark.parametrize("status,blocks", [("conditional", False), ("measured", True), ("documented", True)])
def test_capacity_must_be_physical(status, blocks):
    scope = dict(physical_waves_per_cta=2, wave_size=64, target="gfx936", profile_sha256="profile",
                 max_threads_per_cta=dict(value=64, status=status))
    facts = dict(hardware_scope=scope, violations=[dict(resource="max_threads_per_cta", demand=128, maximum=64)])
    constraint = Contribution(ARM, "constraint", "matrix-pressure:hardware-launch-capacity", facts, normal_sha="normal")
    merged, _ = integrate(pool(admitted=True), ROWS, {"matrix_pressure": [constraint]}, {}, {})
    assert merged["decisions"][0]["blocked"] is blocks
    assert bool(merged["admitted"]) is not blocks


@pytest.mark.parametrize("qualified,verified,decision", [(True, True, True), (False, True, False), (True, False, False)])
def test_projected_resource_comparison_only_when_positive(qualified, verified, decision):
    cost = dict(time_unit="ns", basis="cta", whole_kernel_time=False, reference=dict(a=110., b=150.),
                candidate=dict(a=90., b=120.))
    row = dict(ROWS[1], applicability="in-domain", qualified=qualified, hard_reject=False,
               cost=cost, projected_sha256=digest("projected"))
    evidence = dict(reference_verified=verified, reference=ROWS[0],
                    guards={name: dict(comparisons=[row]) for name in R17_ORDER})
    merged, _ = integrate(pool(), ROWS, {}, {}, evidence)
    assert bool(merged["admitted"]) is decision
    [item] = merged["decisions"]
    assert not item["blocked"] and "conservative_speedup" not in item
    if decision:
        assert item["source"] == R17_ORDER[0] and item["whole_kernel_time"] is False
        assert item["minimum_ratio"] == 110. / 90.
    else:
        assert merged["uncovered"] == [list(ARM)]
