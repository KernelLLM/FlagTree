"""Regression checks across event, structural evidence and the deployment queue."""

from hashlib import sha256
import json
import math
from types import SimpleNamespace

import pytest


scoring = pytest.importorskip("triton.backends.hcu.layout_unified_scoring")
scoped = pytest.importorskip("triton.backends.hcu.layout_scoped_estimate")


def event_row(width, trial, identity, nominal, alternate, **fields):
    return dict(
        num_warps=width, trial=trial, input_sha256=f"projected-{identity}",
        materialized_input_sha256=identity,
        scenarios=[dict(profile_sha256="nominal", predicted_ns=nominal),
                   dict(profile_sha256="alternate", predicted_ns=alternate)],
    ) | fields


def event_pool(*rows, throughput=False):
    evaluator = SimpleNamespace(
        has_partition_issue_bounds=throughput, partitions=4,
        partition_saturated_single_cta=False,
        profiles=[("", "nominal", ""), ("", "alternate", "")],
    )
    return scoring.freeze_pool(rows, 4, evaluator)


def resource_scores(*items, reasons=()):
    decisions = []
    admitted = []
    for row, nominal, loop in items:
        key = dict(num_warps=row["num_warps"], trial=row["trial"])
        decisions.append(key | dict(
            reference_scenarios_ns=(("nominal", 1000.0), ("8-trip", 1600.0)),
            candidate_scenarios_ns=(("nominal", nominal), ("8-trip", loop)),
            rejected=list(reasons),
        ))
        if not reasons:
            admitted.append(key | dict(
                baseline_projection_sha256="projected-default",
                candidate_projection_sha256=row["input_sha256"],
            ))
    return dict(evidence=dict(candidate_admission=decisions), admitted=admitted)


def decisions(report):
    return {scoring.candidate_key(row): row for row in report["decisions"]}


def test_expanding_pool_preserves_candidate_local_resource_evidence():
    default = event_row(4, 0, "default", 100.0, 160.0)
    structural = event_row(2, 1, "structural", None, None)
    slower = event_row(8, 1, "slower", 110.0, 180.0)
    pair = resource_scores((structural, 800.0, 1200.0))
    initial = scoring.freeze_unified_costs(event_pool(default, structural), pair)
    # The slow candidate has attractive resource prices, but its complete
    # calendar evidence decides its admission. It does not affect the first pair.
    expanded = scoring.freeze_unified_costs(
        event_pool(slower, structural, default),
        resource_scores((slower, 100.0, 130.0), (structural, 800.0, 1200.0)),
    )
    assert initial["reference"] == expanded["reference"] == [4, 0]
    assert [scoring.candidate_key(row) for row in expanded["admitted"]] == [(2, 1)]
    assert initial["admitted"][0] == expanded["admitted"][0]
    assert decisions(expanded)[8, 1]["source"] == "unified-event-calendar"
    assert decisions(expanded)[8, 1]["blocked"]


@pytest.mark.parametrize("gates, supply_comparable, expected, remains_open", [
    (["no-distinct-resource-reduction", "unpriced-dot-atomic-or-layout"], True,
     "resource-comparison-unavailable", True),
    (["unpriced-dot-atomic-or-layout", "shared-scenarios-regression", "lost-issue-partitions",
      "shared-scenarios-regression"], False, "shared-scenarios-regression", False),
    (["nominal-or-loop-advantage-below-minimum", "lost-issue-partitions", "shared-scenarios-regression",
      "lost-issue-partitions"], True, "lost-issue-partitions", False),
    (["no-distinct-resource-reduction", "nominal-or-loop-advantage-below-minimum"], False,
     "nominal-or-loop-advantage-below-minimum", False),
    (["nominal-or-loop-advantage-below-minimum", "incomparable-live-or-LDS-allocation"], True,
     "resource-comparison-unavailable", True),
    (["unknown-structural-guard", "no-distinct-resource-reduction"], True, "unknown-structural-guard", False),
    (["no-distinct-resource-reduction"], False, "resource-comparison-unavailable", True),
])
def test_resource_decision_keeps_order_duplicates_and_missing_price_boundaries(
        gates, supply_comparable, expected, remains_open):
    arm = event_row(4, 1, "structural", None, None)
    record, = resource_scores((arm, 800.0, 1200.0))["evidence"]["candidate_admission"]
    record.update(rejected=gates, cost_comparable=supply_comparable)
    decision = scoring.resource_evidence(arm, record, {})
    assert decision["rejection"] == expected
    assert decision["resource_rejections"] == gates
    assert decision["comparable"] is not remains_open
    assert decision["blocked"] is not remains_open
    assert not decision["admitted"]


def test_structural_refinements_keep_distinct_evidence_contracts():
    source = "unified-resource-traffic-tie-issue"
    missing = ["unpriced-dot-atomic-or-layout", "missing-projected-LDS-mode-proof"]
    scoped_decision = dict(num_warps=4, source=source, blocked=True, resource_rejections=missing)
    assert scoring.may_refine_shared_exchange(scoped_decision, 4)
    assert scoring.may_refine_matrix_replica_transport(scoped_decision)
    assert not scoring.may_refine_shared_exchange(scoped_decision, 8)
    only_unpriced = dict(scoped_decision, resource_rejections=missing[:1])
    assert not scoring.may_refine_shared_exchange(only_unpriced, 4)
    assert scoring.may_refine_matrix_replica_transport(only_unpriced)
    more_cta_demand = dict(scoped_decision, resource_rejections=missing + ["per-CTA-demand-increases"])
    assert scoring.may_refine_shared_exchange(more_cta_demand, 4)
    assert scoring.may_refine_matrix_replica_transport(more_cta_demand)
    for loss in ("lost-issue-partitions", "lost-resident-waves", "lost-projected-resident-waves",
                 "shared-scenarios-regression"):
        contradicted = dict(scoped_decision, resource_rejections=missing + [loss])
        assert not scoring.may_refine_shared_exchange(contradicted, 4)
        assert not scoring.may_refine_matrix_replica_transport(contradicted)

    margin = "nominal-or-loop-advantage-below-minimum"
    assert scoring.may_refine_loop_exchange(dict(scoped_decision, resource_rejections=[margin]))
    assert not scoring.may_refine_loop_exchange(dict(scoped_decision, resource_rejections=[margin, margin]))
    assert not scoring.may_refine_loop_exchange(dict(scoped_decision, resource_rejections=(margin,)))


@pytest.mark.parametrize("pruned", [False, True])
def test_partial_calendar_with_a_proven_rejection_cannot_change_source(pruned):
    default = event_row(4, 0, "default", 100.0, 160.0)
    arm = event_row(8, 2, "arm", None if pruned else 97.0, None)
    if pruned:
        arm["scenarios"][0]["calendar_demand_pruned"] = 97.0
    result = scoring.freeze_unified_costs(event_pool(default, arm), resource_scores((arm, 200.0, 320.0)))
    assert result["admitted"] == []
    assert decisions(result)[8, 2]["rejection"] == "candidate-advantage-below-minimum"


def test_unpriced_candidate_and_unavailable_reference_are_reported_separately():
    default = event_row(4, 0, "default", None, None)
    only_scored = event_row(8, 0, "other-width-t0", 30.0, 40.0)
    unknown = event_row(2, 1, "unknown", None, None)
    admitted = event_row(2, 2, "admitted", None, None)
    report = scoring.freeze_unified_costs(
        event_pool(only_scored, default, unknown, admitted), resource_scores((admitted, 800.0, 1200.0)),
    )
    assert report["reference"] == [4, 0]
    assert [scoring.candidate_key(row) for row in report["admitted"]] == [(2, 2)]
    assert report["uncovered"] == [[2, 1], [8, 0]]
    missing_t0 = scoring.freeze_unified_costs(event_pool(only_scored, unknown))
    assert missing_t0["reference"] is None
    assert not missing_t0["admitted"]


def test_alias_of_the_same_ordinary_default_is_never_attempted_as_a_winner():
    default = event_row(4, 0, "ordinary", 100.0, 160.0)
    same_body = event_row(4, 7, "ordinary", 30.0, 50.0, input_sha256="different-projection")
    result = scoring.freeze_unified_costs(
        event_pool(same_body, default), resource_scores((same_body, 250.0, 400.0)),
    )
    assert result["reference"] == [4, 0]
    assert result["decisions"] == result["admitted"] == []


def test_cross_source_order_uses_worst_relative_gain_and_is_stable():
    default = event_row(4, 0, "default", 100.0, 160.0)
    event = event_row(8, 0, "event", 75.0, 128.0)
    resource = event_row(2, 0, "resource", None, None)
    close = event_row(8, 3, "close", 74.0, 128.1)
    alternatives = resource_scores((resource, 790.0, 1264.0))
    before = scoring.freeze_unified_costs(event_pool(default, event, resource), alternatives)
    after = scoring.freeze_unified_costs(event_pool(close, resource, default, event), alternatives)
    assert [scoring.candidate_key(row) for row in before["admitted"]] == [(2, 0), (8, 0)]
    assert [scoring.candidate_key(row) for row in after["admitted"]] == [(2, 0), (8, 0), (8, 3)]
    assert before["admitted"] == after["admitted"][:2]


def test_event_valu_throughput_rejection_cannot_be_replaced_by_resource():
    default = event_row(4, 0, "default", 100.0, 160.0)
    arm = event_row(8, 0, "arm", 67.0, 110.0)
    for baseline, candidate in zip(default["scenarios"], arm["scenarios"], strict=True):
        baseline.update(critical_path_ns=80.0, resource_demand_ns=100.0, valu_partition_demand_ns=99.0)
        candidate.update(critical_path_ns=75.0, resource_demand_ns=98.0)
    result = scoring.freeze_unified_costs(
        event_pool(default, arm, throughput=True), resource_scores((arm, 250.0, 400.0)),
    )
    decision = decisions(result)[8, 0]
    assert decision["comparable"]
    assert decision["rejection"] == scoring.THROUGHPUT_ADVANTAGE_UNSUPPORTED
    assert result["admitted"] == []


def test_scoped_low_grid_rejects_matrix_savings_proportional_to_lost_waves(monkeypatch):
    def counts(row, _profile, *, normal):
        width = row["width"]
        return dict(ready=width, regions={"entry": dict(per_visit_ns=width * 10.,
                    matrix_instructions=width * 16, cross_wave_reductions=0)})

    monkeypatch.setattr(scoped, "score", counts)
    mapping = dict(proved=True, source_sha256="source", context_sha256="context", private_attachments={},
                   source_tree=dict(kind="root", region_id="root", children=[]),
                   region_map={"entry": [{"token": "root", "multiplier": 1}]}, nonempty_regions=["entry"])
    baseline = dict(width=4, trial=0, launch_grid=(16, 1, 1), visit_mapping=mapping | {"arm_id": "off"})
    arm = dict(width=1, trial=2, launch_grid=(16, 1, 1), visit_mapping=mapping | {"arm_id": "arm"})
    candidate, evidence = scoped.pick(baseline, [arm], dict(compute_units=104))
    assert candidate is None
    assert [row["rejected"] for row in evidence["scores"]] == ["single-CTA matrix issue supply loss"]



def test_exact_deployment_ties_use_retained_trial_then_width_across_sources():
    default = event_row(4, 0, "default", 100.0, 160.0)
    event = event_row(8, 1, "a-event", 80.0, 128.0)
    resource = event_row(2, 1, "z-resource", None, None)
    scoped_arm = event_row(4, 2, "b-scoped", None, None)
    supplemental = scoring.comparison_evidence(
        scoped_arm, "scoped", scoring.compare_costs(
            scoring.WaveCost("scoped", (("nominal", 100.0),)),
            scoring.WaveCost("scoped", (("nominal", 80.0),))),
    )
    result = scoring.freeze_unified_costs(
        event_pool(scoped_arm, default, event, resource),
        resource_scores((resource, 800.0, 1280.0)), [[supplemental]],
    )
    assert [row["conservative_speedup"] for row in result["admitted"]] == [1.25] * 3
    assert [scoring.candidate_key(row) for row in result["admitted"]] == [(2, 1), (8, 1), (4, 2)]
    assert [row["source"] for row in result["admitted"]] == [
        "unified-resource-traffic-tie-issue", "unified-event-calendar", "scoped",
    ]


def test_nonidentical_costs_outrank_generation_order():
    def proposal(speedup, trial):
        return dict(conservative_speedup=speedup, num_warps=4, trial=trial,
                    materialized_input_sha256=str(trial))

    earliest = proposal(1.25, 0)
    later = proposal(math.nextafter(1.25, math.inf), 3)
    assert sorted([earliest, later], key=scoring.cost_order) == [later, earliest]


def test_event_qualification_ties_choose_prefix_without_raising_admission():
    default = event_row(4, 0, "default", 112.0, 224.0)
    earlier = event_row(2, 1, "z-earlier", 80.0, 160.0)
    later = event_row(2, 3, "a-later", 80.0, 160.0)
    unadmitted = event_row(4, 1, "equal-to-default", 112.0, 224.0)
    report = event_pool(later, earlier, unadmitted, default)
    result = scoring.freeze_unified_costs(report)
    assert report["unified_proposal"] == earlier
    assert [scoring.candidate_key(row) for row in result["admitted"]] == [(2, 1), (2, 3)]
    assert result["reference"] == [4, 0]
    assert decisions(result)[4, 1]["blocked"]



def test_exact_tie_keeps_earlier_visible_width_when_later_layer_has_smaller_trial():
    default = event_row(4, 0, "default", 100.0, 160.0, first_visible_wave_budget=0)
    prefix_member = event_row(8, 3, "z-prefix", 80.0, 128.0, first_visible_wave_budget=3)
    later_layer = event_row(2, 1, "a-later", None, None, first_visible_wave_budget=5)
    unknown = event_row(1, 1, "fresh-unbound", 80.0, 128.0)
    earlier = scoring.freeze_unified_costs(event_pool(default, prefix_member))
    resource = resource_scores((later_layer, 800.0, 1280.0))
    larger = scoring.freeze_unified_costs(event_pool(later_layer, prefix_member, default), resource)
    with_unknown = scoring.freeze_unified_costs(event_pool(unknown, later_layer, default, prefix_member), resource)

    assert [scoring.candidate_key(row) for row in larger["admitted"]] == [(8, 3), (2, 1)]
    assert earlier["admitted"][0] == larger["admitted"][0]
    incumbent = [row for row in with_unknown["admitted"] if row["num_warps"] != 1]
    assert incumbent == larger["admitted"]
    assert "first_visible_wave_budget" not in decisions(with_unknown)[1, 1]


def test_deployment_uses_order_evidence_from_the_candidate_not_its_price_source():
    default = event_row(4, 0, "default", 100.0, 160.0)
    unknown = event_row(2, 3, "unknown-stage", None, None)
    arm = event_row(8, 1, "known-stage", None, None, first_visible_wave_budget=5)
    price = scoring.compare_costs(scoring.WaveCost("scoped", (("nominal", 100.0),)),
                                  scoring.WaveCost("scoped", (("nominal", 80.0),)))
    offers = [scoring.comparison_evidence(row, "scoped", price) | {"first_visible_wave_budget": 0}
              for row in (arm, unknown)]
    result = scoring.freeze_unified_costs(event_pool(default, unknown, arm), additional_evidence=[offers])
    assert decisions(result)[8, 1]["first_visible_wave_budget"] == 5
    assert "first_visible_wave_budget" not in decisions(result)[2, 3]


def test_fresh_prefix_receipt_matches_width_raw_bytes_and_retained_trial(tmp_path):
    candidates = []
    for trial in range(3):
        path = tmp_path / f"physical-{trial}.ttgir"
        raw = f"ordinary layout {trial}"
        path.write_bytes(raw.encode())
        candidates.append((path, sha256(path.read_bytes()).hexdigest()))

    def parse(path):
        return SimpleNamespace(verify=lambda: True, get_int_attr=lambda _key: 4, str_nodebug=path.read_text)

    def evaluate(module, _context, _profile, _grid, fixed, **_kwargs):
        identity = scoring.digest(module.str_nodebug())
        return json.dumps(dict(
            fixed_program_sha256=fixed, backend_lowering_calls=0, ir_committed=False,
            scoring_projection=scoring.UNIFIED_SCORE_PROJECTION_VERSION,
            trials=[dict(trial=0, materialized_input_sha256=identity, scored_input_sha256=identity,
                         first_visible_wave_budget=99)],
        ))

    native = SimpleNamespace(run_early_layout_search=evaluate)
    options = SimpleNamespace(num_warps=4, layout_analytic_thread_locality=False, layout_execution_context="ctx",
                              layout_analytic_profile="profile", layout_analytic_allow_assumptions=False,
                              layout_analytic_hoist_loop_offsets=False, layout_wave_budget=(5, 5))
    witnesses = {(4, 0): (candidates[0][1], 0), (4, 1): (candidates[1][1], 5),
                 (8, 2): (candidates[2][1], 1), (4, 2): ("other ordinary bytes", 1)}

    def project(folder):
        report = scoring.score_frozen_branch(
            native, parse, candidates, tmp_path / folder, options, (), "program", {},
            frozen_prefix_stages=witnesses,
        )
        return [row.get("first_visible_wave_budget") for row in report["trials"]]

    assert project("first-compile") == [0, 5, None]
    witnesses[4, 2] = candidates[2][1], 1
    assert project("second-compile") == [0, 5, 2]

    # Reset options independently. K/X equality cannot change a common member's layer.
    for k, x in ((5, 10), (10, 5), (5, 5)):
        options.layout_wave_budget = k, x
        assert project(f"fresh-{k}-{x}") == [0, 5, 2]


def test_normal_dedup_keeps_stage_of_first_verified_materialization():
    from triton.backends.hcu.layout_wave_pipeline import _ttgir_members

    rows = [
        dict(early_sha256="head", normal="default"),
        dict(early_sha256="rejected", normal=None, prefix_stage=1),
        dict(early_sha256="first", normal="alias", prefix_stage=1),
        dict(early_sha256="later", normal="alias", prefix_stage=5),
        dict(early_sha256="new", normal="different", prefix_stage=5),
    ]

    def normalize(row):
        if row["normal"] is None:
            raise ValueError("unverified normal layout")
        return row["normal"]

    kept, audit = _ttgir_members(4, rows, normalize, limit=5, retain_prefix_stage=True)
    assert [row["early_sha256"] for row in kept] == ["head", "first", "new"]
    assert [(row["trial"], row["prefix_stage"]) for row in audit if "trial" in row] == [(0, 0), (1, 1), (2, 5)]
    assert all("prefix_stage" not in row for row in audit if "trial" not in row)


@pytest.mark.parametrize("width, extra, event_price, refined", [
    (4, (), None, True),
    (2, (), None, False),
    (4, ("lost-issue-partitions",), None, False),
    (4, ("lost-resident-waves",), None, False),
    (4, ("shared-scenarios-regression",), None, False),
    (4, (), 100.0, False),
])
def test_observable_shared_exchange_refines_only_unpriced_same_width_resource_rejection(
        width, extra, event_price, refined):
    default = event_row(4, 0, "default", 100.0, 100.0)
    arm = event_row(width, 1, "exchange", event_price, event_price)
    coarse = resource_scores((arm, 960.0, 1536.0), reasons=(
        "nominal-or-loop-advantage-below-minimum", "unpriced-dot-atomic-or-layout",
        "incomparable-live-or-LDS-allocation", "missing-projected-LDS-mode-proof", "per-CTA-demand-increases",
        *extra,
    ))
    price = scoring.compare_costs(
        scoring.WaveCost("exchange", (("nominal", 100.0), ("eight-trip", 100.0))),
        scoring.WaveCost("exchange", (("nominal", 96.0), ("eight-trip", 97.0))),
        1.0,
    )
    projected = scoring.comparison_evidence(arm, "projected-collective-shared-exchange", price)
    report = scoring.freeze_unified_costs(event_pool(default, arm), coarse, collective_evidence=[projected])
    assert bool(report["admitted"]) is refined
    if refined:
        assert report["admitted"][0]["source"] == "projected-collective-shared-exchange"
        assert report["admitted"][0]["conservative_speedup"] == pytest.approx(100.0 / 97.0)


def test_shared_exchange_cannot_refine_a_complete_resource_price():
    default = event_row(4, 0, "default", None, None)
    arm = event_row(4, 1, "exchange", None, None)
    coarse = resource_scores((arm, 960.0, 1536.0), reasons=(
        "nominal-or-loop-advantage-below-minimum", "per-CTA-demand-increases",
    ))
    price = scoring.compare_costs(
        scoring.WaveCost("exchange", (("nominal", 100.0),)),
        scoring.WaveCost("exchange", (("nominal", 90.0),)),
        1.0,
    )
    alternative = scoring.comparison_evidence(arm, "projected-collective-shared-exchange", price)
    report = scoring.freeze_unified_costs(event_pool(default, arm), coarse, collective_evidence=[alternative])
    assert report["admitted"] == []
    assert report["decisions"][0]["source"] == "unified-resource-traffic-tie-issue"


@pytest.mark.parametrize("extra, expected", [((), True), (("per-CTA-demand-increases",), False)])
def test_loop_exchange_requires_its_own_full_physical_proof(extra, expected):
    default = event_row(4, 0, "default", None, None)
    arm = event_row(1, 0, "localized-loop", None, None)
    coarse = resource_scores((arm, 978.0, 1564.8), reasons=("nominal-or-loop-advantage-below-minimum", *extra))
    price = scoring.compare_costs(
        scoring.WaveCost("loop", (("nominal", 1000.0), ("eight-trip", 1600.0))),
        scoring.WaveCost("loop", (("nominal", 978.0), ("eight-trip", 1564.8))),
        1.02,
    )
    physical = scoring.comparison_evidence(arm, "projected-loop-collective-exchange-v1", price)
    report = scoring.freeze_unified_costs(event_pool(default, arm), coarse, collective_evidence=[physical])
    assert bool(report["admitted"]) is expected


def test_replicated_dot_work_counts_logical_and_template_services_separately():
    from triton.backends.hcu.layout_transport_estimate import _matrix_work

    dot = dict(available=True, service="bf16_f32_16x16x16", lhs_shape=[64, 256], rhs_shape=[256, 64],
               result_shape=[64, 64], warps_per_cta=8, services_per_wave=64, services_per_accumulator=16,
               independent_accumulators_per_wave=4, services_per_cta=512, replicated_wave_work=dict(
                   logical_waves=4, logical_services_per_cta=256, unpredicated_services_per_cta=512,
                   output_wave_free_bit_mask=4, canonical_output_waves=[0, 1, 2, 3]))
    assert _matrix_work(dot)[1:] == (256, 512, 16)
    dot["replicated_wave_work"]["canonical_output_waves"] = [0, 1, 4, 5]
    with pytest.raises(ValueError, match="inconsistent matrix replica ownership"):
        _matrix_work(dot)


def test_matrix_axis_transport_keeps_complete_event_and_resource_losses():
    default = event_row(4, 0, "default", 100., 160.)
    arm = event_row(4, 1, "axis", 105., 165.)
    price = scoring.compare_costs(scoring.WaveCost("LDS", (("entered", 100.),)),
                                  scoring.WaveCost("LDS", (("entered", 70.),)))
    route = scoring.comparison_evidence(arm, "projected-matrix-axis-transport", price)
    found = scoring.freeze_unified_costs(event_pool(default, arm), axis_evidence=[route])
    assert found["admitted"] == []
    assert found["decisions"][0]["source"] == "unified-event-calendar"
    arm = event_row(4, 1, "axis", None, None)
    missing = ("unpriced-dot-atomic-or-layout", "incomparable-live-or-LDS-allocation", "per-CTA-demand-increases")
    for reasons, applies in ((missing, True), (missing + ("lost-issue-partitions",), False),
                             (missing + ("lost-resident-waves",), False)):
        resource = resource_scores((arm, 980., 1568.), reasons=reasons)
        found = scoring.freeze_unified_costs(event_pool(default, arm), resource, axis_evidence=[route])
        assert bool(found["admitted"]) is applies


def test_first_axis_guard_requires_the_same_normal_scalar_load():
    from triton.backends.hcu.layout_matrix_axis_cost import _guard_and_branch_share_ssa

    program = """
      %cap = tt.load %ptr : !tt.ptr<i32>
      %guard = arith.cmpi sge, %begin, %cap : i32
      cf.cond_br %guard, ^bb1, ^bb2
    ^bb2:
      %end = arith.minsi %extra, %cap : i32
      %inside = arith.cmpi slt, %first, %end : i32
      scf.if %inside {
    """
    assert _guard_and_branch_share_ssa(program)
    assert not _guard_and_branch_share_ssa(program.replace("minsi %extra, %cap", "minsi %extra, %other"))
    assert not _guard_and_branch_share_ssa(program.replace("cmpi sge", "cmpi sgt"))


@pytest.mark.parametrize("reference_limit, candidate_limit, new_valu, rejected", [
    (False, True, 70.0, True),
    (True, True, 70.0, False),
    (False, False, 70.0, False),
    (False, True, 35.0, False),
    (False, True, None, False),
])
def test_new_unpriced_address_basis_cannot_hide_increased_valu_demand(
        reference_limit, candidate_limit, new_valu, rejected):
    from triton.backends.hcu.layout_analytic import BUFFER_COMPOSITION_LIMIT

    before = event_row(4, 0, "default", 434.0, 434.0)
    after = event_row(4, 1, "new", 375.0, 375.0)
    for case in before["scenarios"]:
        case.update(critical_path_ns=363.0, resource_demand_ns=83.0, valu_partition_demand_ns=38.0)
        if reference_limit:
            case["deployment_ineligible_reason"] = BUFFER_COMPOSITION_LIMIT
    for case in after["scenarios"]:
        case.update(critical_path_ns=318.0, resource_demand_ns=76.0, valu_partition_demand_ns=new_valu)
        if candidate_limit:
            # The reason can be listed as an additional restriction when some
            # other scoped composition occupies the primary field.
            case["deployment_ineligible_reason"] = "buffer-static-masked-packet-composition"
            case["deployment_ineligible_reasons"] = [BUFFER_COMPOSITION_LIMIT]
    frozen = event_pool(before, after, throughput=True)
    result, = frozen["unified_event_evidence"]
    assert result["admitted"] is not rejected
    assert result["address_basis_with_valu_growth"] == [rejected, rejected]
    if rejected:
        assert result["rejection"] == "unproved-address-basis-advantage-with-increased-valu-demand"


@pytest.mark.parametrize("mode, applies", [
    ("matching-prune", True), ("different-lower-bound", False), ("complete-loss", False),
    ("unproved-candidate", False), ("unproved-reference", False),
])
def test_sector_can_only_refine_an_equal_non_comparable_calendar_cutoff(mode, applies):
    default = event_row(4, 0, "default", 160.0, 200.0)
    arm = event_row(1, 1, "stripe", None, None)
    for a, b in zip(default["scenarios"], arm["scenarios"], strict=True):
        a["resource_demand_ns"] = 150.0
        b["calendar_demand_pruned"] = 150.00000001
        if mode == "different-lower-bound":
            b["calendar_demand_pruned"] = 153.0
        elif mode == "complete-loss":
            b.pop("calendar_demand_pruned")
            b["predicted_ns"] = 195.0
        elif mode == "unproved-candidate":
            b["deployment_ineligible_reason"] = "runtime-scalar-bf16-mask-scenario-unvalidated"
        elif mode == "unproved-reference":
            a["deployment_ineligible_reason"] = "buffer-address-basis-composition"
    pool = event_pool(default, arm)
    cutoff, = pool["unified_event_evidence"]
    assert scoring.same_resource_bound_cutoff(default, arm, cutoff) is applies
    price = scoring.compare_costs(scoring.WaveCost("sector", (("worst", 101.0),)),
                                  scoring.WaveCost("sector", (("worst", 100.0),)), 1.0)
    evidence = scoring.comparison_evidence(arm, "projected-sector-event-cutoff", price)
    report = scoring.freeze_unified_costs(pool, sector_evidence=[evidence])
    assert bool(report["admitted"]) is applies


def axis_route(row, before, after, *, scope="one-bound-default"):
    from triton.backends.hcu import layout_matrix_axis_cost as axis

    def cost(values):
        return scoring.WaveCost(axis.POLICY, tuple((f"entered/{i}", value) for i, value in enumerate(values)))

    reference, alternative = cost(before), cost(after)
    price = scoring.compare_costs(reference, alternative)
    order = axis.axis_order_evidence(reference, alternative, scope) if price.qualifies else {}
    return scoring.comparison_evidence(row, axis.POLICY, price, **order)


def test_axis_rank_uses_worst_time_after_original_admission():
    default = event_row(4, 0, "default", None, None)
    repeated = event_row(4, 1, "cheaper-repeated", None, None)
    setup = event_row(4, 2, "cheaper-setup", None, None)
    baseline = (100., 400.)
    repeat_price = axis_route(repeated, baseline, (85., 180.))
    setup_price = axis_route(setup, baseline, (75., 250.))
    assert repeat_price["conservative_speedup"] < setup_price["conservative_speedup"]
    report = scoring.freeze_unified_costs(event_pool(default, repeated, setup),
                                          axis_evidence=[repeat_price, setup_price])
    assert [item["trial"] for item in report["admitted"]] == [1, 2]
    assert report["admitted"][0]["matrix_axis_order"]["worst_time_ratio"] == 180 / 400
    assert report["admitted"][0]["scenario_speedups"] == repeat_price["scenario_speedups"]


def test_axis_ranking_cannot_override_original_speedup_margin():
    default = event_row(4, 0, "default", None, None)
    arm = event_row(4, 1, "axis", None, None)
    price = axis_route(arm, (110., 400.), (100., 120.))
    assert not price["admitted"]
    assert "matrix_axis_order" not in price
    assert scoring.freeze_unified_costs(event_pool(default, arm), axis_evidence=[price])["admitted"] == []


def test_axis_order_preserves_old_relative_positions_when_pool_expands():
    default = event_row(4, 0, "default", 100., 160.)
    primary = event_row(4, 1, "event", 80., 128.)
    first = event_row(4, 2, "axis-low", None, None)
    second = event_row(4, 3, "axis-high", None, None)
    newcomer = event_row(4, 4, "new-axis", None, None)
    before = (100., 400.)
    axes = [axis_route(first, before, (85., 180.)), axis_route(second, before, (75., 250.))]
    initial = scoring.freeze_unified_costs(event_pool(default, primary, first, second), axis_evidence=axes)
    expanded = scoring.freeze_unified_costs(
        event_pool(newcomer, second, first, primary, default),
        axis_evidence=[axis_route(newcomer, before, (70., 140.)), *reversed(axes)])
    assert [item["trial"] for item in initial["admitted"]] == [1, 2, 3]
    assert [item["trial"] for item in expanded["admitted"]] == [1, 4, 2, 3]
    assert [item for item in expanded["admitted"] if item["trial"] != 4] == initial["admitted"]


def test_axis_exact_tie_retains_verified_visibility_and_generation_tie_breaks():
    default = event_row(4, 0, "default", None, None)
    later = event_row(4, 1, "found-later", None, None, first_visible_wave_budget=4)
    earlier = event_row(4, 2, "found-earlier", None, None, first_visible_wave_budget=2)
    prices = [axis_route(arm, (100., 400.), (85., 180.)) for arm in (later, earlier)]
    report = scoring.freeze_unified_costs(event_pool(default, later, earlier), axis_evidence=prices)
    assert [item["trial"] for item in report["admitted"]] == [2, 1]


def test_single_scenario_axis_price_keeps_legacy_order():
    default = event_row(4, 0, "default", 100., 160.)
    primary = event_row(4, 1, "event", 80., 128.)
    arm = event_row(4, 2, "axis", None, None)
    price = axis_route(arm, (100.,), (65.,))
    assert "matrix_axis_order" not in price
    report = scoring.freeze_unified_costs(event_pool(default, primary, arm), axis_evidence=[price])
    assert [item["trial"] for item in report["admitted"]] == [2, 1]


def test_distinct_bound_defaults_cannot_share_axis_ordering():
    default = event_row(4, 0, "default", None, None)
    first = event_row(4, 1, "first", None, None)
    second = event_row(4, 2, "second", None, None)
    routes = [axis_route(first, (100., 400.), (85., 180.)),
              axis_route(second, (100., 400.), (85., 180.), scope="different-bound-default")]
    with pytest.raises(ValueError, match="mixed matrix-axis pricing scopes"):
        scoring.freeze_unified_costs(event_pool(default, first, second), axis_evidence=routes)
