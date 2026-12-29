"""P1 Normal pair admission. Compare static lower bounds, never measured winners."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION
from triton.backends.hcu.layout_opt.core.decision_evidence import (
    DecisionEvidence, PairBinding, ScenarioBounds, evaluate,
)
from triton.backends.hcu.layout_opt.policy import decision as d
from test_hcu_p5_qualification import fixture


def direct(ratio=1.002):
    report, pool = fixture(ratio)
    item = pool["decisions"][0]
    item.update(admitted=True, comparable=True, blocked=False, rejection=None)
    report.update(unified_minimum_speedup=1.0, event_domain_checks=[])
    d.begin(report)
    return report, pool


@pytest.mark.parametrize("ratio", [0.95, 1., 1.0001, 1.05, 1.10, 1.11, 1.6])
def test_strict_gain_with_no_minimum_percentage(ratio):
    report, pool = direct(ratio)
    out = d.resolve(report, pool)
    assert bool(out["admitted"]) == (ratio > 1)
    assert DEFAULT_ADMISSION.minimum_speedup == 1.1
    assert report["decision_authority"]["minimum_speedup"] == 1.
    assert not report["decision_authority"]["backend_time_used"]


def test_common_term_is_cancelled_only_if_proved():
    bind = PairBinding("ctx", "old", "new")
    for proved in (True, False):
        point = ScenarioBounds("p", (10, 20), (9, 9.99), common_upper=None, common_proved=proved)
        evidence = DecisionEvidence("service", "closed", bind, scenarios=(point,), coverage=("all-changes",))
        assert not evaluate(evidence, bind).qualifies
        result = evaluate(evidence, bind, admission=DIRECTION_ADMISSION)
        assert result.qualifies == proved and result.minimum_speedup is None
        if proved:
            assert result.delta_ns == pytest.approx((.01, 11))


@pytest.mark.parametrize("obstacle", ["packet", "exchange", "profile", "context", "grid", "foreign", "nan"])
def test_large_nominal_win_cannot_bypass_missing_proof(obstacle):
    report, pool = direct(1.42)
    base, arm = [r["scenarios"][0] for r in report["unified_rows"]]
    a, b = base["service_receipt"], arm["service_receipt"]
    if obstacle == "packet":
        for side, n in ((a, 1280), (b, 2560)):
            side.update(buffer_domain=dict(warnings=[d.qualification.PACKETS],
                        counts=dict(primary_bytes=80, replica_bytes=16, wave_packets=n, wave_batches=40)))
    elif obstacle == "exchange":
        for side, n in ((a, 1), (b, 3)):
            side.update(deployment_limits=["exchange-price-unknown"], exchange=dict(geometries=n))
    elif obstacle == "profile":
        report["unified_profiles"].append("absent")
    elif obstacle == "context":
        report["frozen_logical_lineage"]["context_sha256"] = "unrelated"
    elif obstacle == "grid":
        arm["partition_placement"]["grid_ctas"] += 1
    elif obstacle == "foreign":
        report["unified_rows"][1]["normal_ttgir_sha256"] = "foreign"
    else:
        arm["predicted_ns"] = float("nan")
    assert not d.resolve(report, pool)["admitted"]


def test_producer_endpoint_wins_only_if_it_matches_the_quote():
    report, pool = direct()
    item = pool["decisions"][0]
    arm = report["unified_rows"][1]["scenarios"][0]
    arm["predicted_ns"] = 110
    item.update(completion_quote=dict(model="completion", reference_ns=100.2, candidate_ns=100.))
    assert d.resolve(report, pool)["admitted"]
    item["completion_quote"]["candidate_ns"] = 115
    assert not d.resolve(report, pool)["admitted"]


@pytest.mark.parametrize("delta,valid", [(0.0, False), (-.1, False), (.01, True)])
def test_bound_visits_do_not_invent_a_kernel_speedup(delta, valid):
    report, pool = direct()
    report["frozen_logical_lineage"].update(context_sha256="ctx")
    item = pool["decisions"][0]
    item.update(source=d.VISITS, control_sha256="flow")
    for name in ("conservative_speedup", "scenario_speedups", "ordinary_event_binding"):
        item.pop(name)
    monitor = dict(program="program", context="ctx", control="flow",
                   reference="w4t0abi", candidate="w2t3abi", scenarios=["p"])
    point = dict(minimum_delta_ns=delta, maximum_delta_ns=None, positive_unbounded=True)
    proof = item | dict(shared_logical_visits=True, normal_sha256="w2t3", reference_normal_sha256="w4t0",
                        visit_binding=monitor, scenarios={"p": point}, region_deltas_ns={"p": {"region": delta}})
    report["default_source_cost"] = dict(candidates=[proof])
    out = d.resolve(report, pool)
    assert bool(out["admitted"]) == valid
    if valid:
        assert out["admitted"][0]["direction_only"]
        assert report["decision_authority"]["reviews"][0]["minimum_speedup"] is None
    for key, value in list(monitor.items()):
        monitor[key] = None
        assert not d.resolve(report, pool)["admitted"]
        monitor[key] = value


def test_disagreement_and_missing_evidence_stay_local_to_the_pair():
    report, pool = direct()
    alt = deepcopy(pool["decisions"][0])
    alt.pop("ordinary_event_binding")
    alt.update(source="measured-service-model", whole_kernel_time=True, scenario_speedups={"p": .98},
               conservative_speedup=.98, admitted=False, rejection="below-adoption-margin")
    pool.update(pair_evidence=[alt, alt])
    assert d.resolve(report, pool)["admitted"]  # a label alone cannot bind the claim
    report["frozen_logical_lineage"]["context_sha256"] = "ctx"
    alt.update(context_sha256="ctx", normal_pair=dict(reference="w4t0abi", candidate="w2t3abi"))
    assert not d.resolve(report, pool)["admitted"]
    assert report["decision_authority"]["reviews"][0]["conflicts"] == [alt["source"]]
    alt.update(comparable=False, rejection="missing-price")
    assert d.resolve(report, pool)["admitted"]
    alt.update(comparable=True, normal_projection_sha256="foreign", rejection="below-adoption-margin")
    assert d.resolve(report, pool)["admitted"]


@pytest.mark.parametrize("kind", ["linear", "exchange"])
def test_equal_counts_do_not_prove_unchanged_service(kind):
    report, pool = direct()
    for i, row in enumerate(report["unified_rows"]):
        point = row["scenarios"][0]
        receipt = point["service_receipt"]
        if kind == "linear":
            point.update(deployment_ineligible_reasons=["global-buffer-linear-pricing-unvalidated"])
            receipt["memory"].update(wave_batches={"workload-linear-bounded": 10}, proof_sha256=str(i))
        else:
            point.update(deployment_ineligible_reasons=["exchange-cost-unvalidated"])
            receipt.update(exchange=dict(geometries=2, capacity_bound=False, proof_sha256=str(i)))
    assert not d.resolve(report, pool)["admitted"]
    receipt["memory" if kind == "linear" else "exchange"]["proof_sha256"] = "0"
    # An exchange fingerprint binds geometry. The aggregate workload
    # fingerprint alone cannot bind a changed Normal or its return costs.
    assert bool(d.resolve(report, pool)["admitted"]) == (kind == "exchange")


def test_auxiliary_signal_cannot_replace_a_timing_comparison():
    report, pool = direct()
    item = pool["decisions"][0]
    item.update(source="local-guard", guard_projection_sha256="projection", whole_kernel_time=False,
                conditional_ratios={"p": 1.4}, minimum_ratio=1.4)
    assert not d.resolve(report, pool)["admitted"]
    item.pop("guard_projection_sha256")
    item.update(source=d.WIDTH, pressure_ratio=1.6)
    assert not d.resolve(report, pool)["admitted"]


def test_conditional_calendar_can_use_signed_proof_without_rescuing_uncovered_work():
    report, pool = direct()
    item = pool["decisions"][0]
    report["frozen_logical_lineage"].update(context_sha256="ctx")
    left, right = [arm["scenarios"][0] for arm in report["unified_rows"]]
    right["service_receipt"]["assumed_parameters"] = True
    right["critical_path_ns"] = left["critical_path_ns"]
    d.begin(report)
    assert item["needs_service_review"] and not d.resolve(report, pool)["admitted"]
    proof = dict(num_warps=2, trial=3, admitted=True, shared_logical_visits=True, normal_sha256="w2t3",
                 reference_normal_sha256="w4t0", control_sha256="tree", region_deltas_ns={"p": {"r": 0.5}},
                 scenarios={"p": dict(minimum_delta_ns=.5, maximum_delta_ns=.5)},
                 visit_binding=dict(program="program", context="ctx", reference="w4t0abi",
                                    candidate="w2t3abi", scenarios=["p"], control="tree"))
    report["default_source_cost"] = dict(candidates=[proof])
    chosen, = d.resolve(report, pool)["admitted"]
    assert chosen["source"] == d.VISITS and chosen["direction_only"]
    right["service_receipt"]["memory"]["partial"] = True
    assert not d.resolve(report, pool)["admitted"]


def test_local_reduction_timing_endpoints_can_prove_a_small_gain():
    from test_hcu_local_reduction import work, model
    left, right, a, b = work()
    a.update(cost=[105, 106])
    b.update(cost=[100, 101])
    assert model.compare(left, right, a, b, admission=DIRECTION_ADMISSION)["minimum"] == pytest.approx(105 / 101)
    with pytest.raises(ValueError, match="margin"):
        model.compare(left, right, a, b)
    with pytest.raises(ValueError, match="margin"):
        model.compare(left, right, a, b | dict(cost=[100, 105]), admission=DIRECTION_ADMISSION)


def test_transitive_service_proof_requires_both_edges_and_keeps_parent():
    from triton.backends.hcu.layout_opt.policy.width_cost import promote_variant
    report, pool = direct()
    parent = dict(num_warps=2, trial=0, source=d.WIDTH, comparable=True, admitted=True, blocked=False,
                  materialized_input_sha256="pm", baseline_normal_sha256="w4t0", width_reference_abi="w4t0abi",
                  normal_projection_sha256="p", width_candidate_abi="pa", pressure_ratio=1.02,
                  whole_kernel_time=False, evidence_sources=[])
    parent_row = dict(num_warps=2, trial=0, physical_input_sha256="p", normal_ttgir_sha256="pa",
                      materialized_input_sha256="pm")
    report["unified_rows"].append(parent_row)
    report["wave_risk"] = dict(retained=[(2, 0)])
    previous = pool["decisions"][0] | dict(admitted=False, evidence_sources=[])
    pool.update(decisions=[parent, previous], admitted=[parent], uncovered=[])
    width = dict(resident=3, shared=10)
    item = parent | dict(inventory=dict(width, normal_with_abi_sha256="pa", normal_sha256="p"))
    from triton.backends.hcu.layout_opt.models.control.width_service import POLICY
    from triton.backends.hcu.layout_opt.models.control.grid_completion import _batches
    report["fixed_program"] = dict(grid=[1, 1, 1], execution_context_sha256="one-cta")
    service = dict(policy=POLICY, qualifies=True, logical_sha256="ops", context_sha256="one-cta",
                   grid_ctas=1, compute_units=80, profile_partitions=4,
                   reference_resident=dict(packed=1, unpacked=1), candidate_resident=dict(packed=1, unpacked=1),
                   reference_normal_sha256="w4t0", candidate_normal_sha256="p", reference_abi_sha256="w4t0abi",
                   candidate_abi_sha256="pa", minimum_speedup=1.02,
                   scenarios=[dict(packing=k, quota=1, mode=m, batches=[_batches(1, 80, 1)] * 2,
                                   reference=[102., 102.], candidate=[100., 100.], delta=[2., 2.],
                                   margin_ns=2., minimum_speedup=1.02)
                              for k in ("packed", "unpacked") for m in ("overlap", "ordered")])
    review = dict(accepted=True, num_warps=2, gain=1.02, candidate={"cost": [100, 102]}, paired_service=service)
    report["width_cost"] = dict(reference=dict(width, normal_sha256="w4t0", normal_with_abi_sha256="w4t0abi"),
                                candidates=[item], nonmatrix_review=dict(reference={"cost": [102, 106]}, checks=[review]))
    binding = dict(normal_sha256="w2t3", normal_with_abi_sha256="w2t3abi")
    policy = "normal-local-reduction-v1"
    proof = report["local_reduction"] = dict(head=[2, 0], key=(2, 3), winner=(2, 3),
                                            binding=binding, minimum=1.03, policy=policy)
    refined = promote_variant(pool, parent, previous, binding, policy, service_minimum=1.03)
    out = d.resolve(report, refined)["admitted"]
    assert [p["trial"] for p in out] == [3, 0] and out[0]["direction_only"]
    proof.update(minimum=1.)
    assert d.resolve(report, refined)["admitted"] == [parent]
    proof.update(minimum=1.03)
    review.pop("paired_service")
    assert not d.resolve(report, refined)["admitted"]
    review.update(paired_service=service)
    review.update(accepted=False)
    assert not d.resolve(report, refined)["admitted"]
