"""Checks for the single Normal comparison and deployment boundary."""
from itertools import permutations
import pytest

from triton.backends.hcu.layout_opt.policy import decision as d
from triton.backends.hcu.layout_opt.policy.dispatch import WaveProposal, secondary_request
from triton.backends.hcu.layout_opt.core.cost import RESOURCE_UNPRICED_WORK, RESOURCE_LOST_RESIDENT_WAVES


def fixture():
    def row(i):
        return dict(num_warps=4, trial=i, materialized_input_sha256=f"mat{i}",
                    physical_input_sha256=f"normal{i}", normal_ttgir_sha256=f"abi{i}", input_sha256=f"early{i}",
                    scenarios=[dict(profile_sha256="p", predicted_ns=(120, 100, 90)[i])])
    base, a, b = rows = [row(i) for i in range(3)]
    report = dict(layout_opt_policy=d.UNIFIED_V2, fixed_program_sha256="program", unified_baseline=base,
                  unified_rows=rows, unified_minimum_speedup=1.05)
    report.update(unified_profiles=["p"], frozen_logical_lineage={"layout_only": True})
    for i, arm in enumerate(rows):
        task_count = 30 - i
        receipt = dict(schema="layout-service-receipt-v1", status="scheduled", context_sha256="ctx",
                       profile_sha256="p", input_sha256=f"normal{i}", memory=dict(partial=False),
                       scheduled_tasks=task_count, time_unit="ns")
        arm["scenarios"][0].update(critical_path_ns=80-i, resource_demand_ns=50, service_tasks=task_count,
                                   partition_placement=dict(grid_ctas=32), service_receipt=receipt)
        arm["ordinary_event_binding"] = dict(normal_sha256=f"normal{i}", normal_with_abi_sha256=f"abi{i}",
                                              reference=dict(normal_sha256="normal0", normal_with_abi_sha256="abi0"))
    d.begin(report)
    items = [dict(num_warps=4, trial=i, materialized_input_sha256=f"mat{i}", source=d.EVENT,
                  comparable=True, blocked=False, admitted=True, rejection=None,
                  ordinary_event_binding=rows[i]["ordinary_event_binding"], conservative_speedup=1.4,
                  scenario_speedups={"p": 120 / (100 if i == 1 else 90)}) for i in (1, 2)]
    pool = dict(reference=[4, 0], reference_identity=dict(input_sha256="early0", materialized_input_sha256="mat0",
                normal_sha256="normal0", normal_with_abi_sha256="abi0"), decisions=items, admitted=items,
                admitted_sha256="raw")
    return report, pool


def test_rank_within_scope_and_cap():
    report, pool = fixture()
    result = d.resolve(report, pool)
    assert [x["trial"] for x in result["admitted"]] == [2, 1]
    assert report["decision_authority"]["reviews"][0]["minimum_speedup"] == 1.2
    assert d.resolve(report, pool | dict(decisions=pool["decisions"][::-1]))["admitted"] == result["admitted"]


def test_threshold_and_diagnostics():
    report, pool = fixture()
    pool["decisions"][0].update(conservative_speedup=1.0)
    pool["decisions"][1].update(source="unscoped", scenario_speedups={}, pressure_ratio=20)
    assert not d.resolve(report, pool)["admitted"]
    assert secondary_request(report) is None


def test_partial_capacity_and_launch_are_distinct():
    report, pool = fixture()
    a, b = pool["decisions"]
    proxy = dict(a, source=d.RESOURCE_ADMISSION_SOURCE, resource_rejections=[RESOURCE_UNPRICED_WORK], admitted=False)
    assert d.partial(proxy)
    assert not d.partial(proxy | dict(resource_rejections=[RESOURCE_UNPRICED_WORK, RESOURCE_LOST_RESIDENT_WAVES]))
    b.update(source=d.HARD, rejection="candidate-launch-limit")
    for chain in permutations([a, proxy, b]):
        assert d.collect_choice(chain) == b
    d.resolve(report, pool)
    assert report["decision_authority"]["reviews"][1]["hard"]


def test_preserve_evidence_of_same_scope_against_higher_claim():
    _, pool = fixture()
    a = pool["decisions"][0] | dict(source="aa", whole_kernel_time=True)
    b = a | dict(source="bb", admitted=False, conservative_speedup=0.7)
    for chain in permutations([a, b]):
        assert d.collect_choice(chain) == b


def test_cannot_borrow_unmatched_evidence():
    report, pool = fixture()
    pool["decisions"][0].update(normal_projection_sha256="foreign")
    pool["decisions"][1].update(width_candidate_abi="abi0")
    assert not d.resolve(report, pool)["admitted"]
    pool["reference_identity"]["normal_sha256"] = "wrong"
    with pytest.raises(ValueError):
        d.resolve(report, pool)


def test_only_sealed_risk_survivors_can_reach_backend():
    report, pool = fixture()
    queue = d.resolve(report, pool)["admitted"]
    report["wave_risk"] = {"retained": [[4, 2]]}
    with pytest.raises(ValueError):
        d.seal(report, queue)
    d.seal(report, queue[:1])
    d.require_permit(report, WaveProposal.priced(queue[0]))
    for x in (queue[1], queue[0] | dict(conservative_speedup=99)):
        with pytest.raises(ValueError):
            d.require_permit(report, WaveProposal.priced(x))


def test_control_non_regression_is_not_a_margin():
    report, pool = fixture()
    item = pool["decisions"][0]
    item.update(source="frozen-source-normal-service-v1", control_sha256="flow")
    point = dict(minimum_delta_ns=0.0, maximum_delta_ns=None, positive_unbounded=True)
    report["default_source_cost"] = dict(candidates=[item | dict(
        shared_logical_visits=True, normal_sha256="normal1", reference_normal_sha256="normal0",
        scenarios={"visits": point})])
    d.resolve(report, pool)
    review = report["decision_authority"]["reviews"][0]
    assert review["delta_ns"] == (0, None) and review["direction"] == "non-regressing"
    assert not review["qualified"]


def test_input_scenario_mismatch_prevents_admission():
    report, pool = fixture()
    report["unified_rows"][1]["scenarios"][0]["profile_sha256"] = "different"
    pool["decisions"][1].update(source=d.WIDTH, pressure_ratio=1.8)
    assert not d.resolve(report, pool)["admitted"]
