"""Independent Normal evaluation can corroborate a schedule. It never overrides a veto."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.policy import decision as dec


def pair():
    def arm(w):
        return dict(num_warps=w, trial=0, physical_input_sha256=f"ir{w}", normal_ttgir_sha256=f"abi{w}",
                    materialized_input_sha256=f"mat{w}", scenarios=[point(w, p) for p in ("a", "b")])

    def point(w, p):
        price = 100.0 / w
        return dict(predicted_ns=price, critical_path_ns=price, resource_demand_ns=price,
                    valu_partition_demand_ns=price, partition_placement=dict(grid_ctas=4),
                    service_tasks=w, profile_sha256=p,
                    service_receipt=dict(input_sha256=f"ir{w}", context_sha256="grid", profile_sha256=p,
                                         schema="layout-service-receipt-v1", status="scheduled",
                                         memory=dict(partial=False), time_unit="ns", scheduled_tasks=w,
                                         exchange=dict(geometries=3, capacity_bound=False)))

    base, row = arm(1), arm(2)
    row["ordinary_event_binding"] = dict(
        normal_sha256="ir2", normal_with_abi_sha256="abi2",
        reference=dict(normal_sha256="ir1", normal_with_abi_sha256="abi1"))
    event = dict(num_warps=2, trial=0, source=dec.EVENT, comparable=True, blocked=False, admitted=True,
                 rejection=None, needs_service_review=True, materialized_input_sha256="mat2",
                 ordinary_event_binding=deepcopy(row["ordinary_event_binding"]),
                 scenario_speedups={"a": 2., "b": 2.})
    old = dict(deepcopy(event), admitted=False, rejection="uncovered-exchange-capacity")
    review = dict(num_warps=2, trial=0, direction="faster", hard=False, qualified=False,
                  reason=old["rejection"], pair="pair")
    report = dict(layout_opt_policy=dec.UNIFIED_V2, unified_baseline=base, unified_profiles=["a", "b"],
                  unified_rows=[base, row], fixed_program_sha256="program", unified_event_evidence=[event],
                  decision_authority=dict(policy=dec.VERSION, reviews=[review]))
    return report, old, row, event, review


def test_widening_can_only_request_a_second_service_review():
    report, old, *rest = pair()
    frozen = deepcopy((report, old))
    assert dec.request_exchange_service(report, old)
    assert frozen == (report, old) and not old["admitted"]


@pytest.mark.parametrize("kind", [
    "policy", "context", "launch", "secondary", "removed", "failed", "qualified", "uncertain", "path",
    "total", "work", "nominal", "identity", "mask", "unknown", "count", "reordered", "missing",
    "binding", "opposite", "blocked", "unmatched", "stale", "completion", "price", "alias",
])
def test_no_reopening_on_unbound_or_opposite_evidence(kind):
    report, old, row, event, review = pair()
    endpoint = row["scenarios"][1]
    receipt = endpoint["service_receipt"]
    edits = {
        "policy": (report, "layout_opt_policy", "unified-v1"),
        "context": (receipt, "context_sha256", "other"),
        "launch": (report, "backend_attempts", ["tried"]),
        "secondary": (report, "wave_secondary", {"source": "other"}),
        "removed": (report, "wave_risk", {"removed": [[2, 0]]}),
        "failed": (review, "hard", True),
        "qualified": (review, "qualified", True),
        "uncertain": (review, "direction", "uncertain"),
        "path": (endpoint, "critical_path_ns", 120.),
        "total": (endpoint, "resource_demand_ns", 100.),
        "work": (endpoint, "valu_partition_demand_ns", 100.),
        "nominal": (endpoint, "predicted_ns", 200.),
        "identity": (receipt, "input_sha256", "different"),
        "mask": (receipt["memory"], "partial", True),
        "unknown": (receipt["exchange"], "geometries", None),
        "count": (receipt["exchange"], "geometries", 4),
        "reordered": (report, "unified_profiles", ["b", "a"]),
        "missing": (report, "unified_event_evidence", []),
        "binding": (event["ordinary_event_binding"], "normal_with_abi_sha256", "other"),
        "opposite": (review, "conflicts", ["price"]),
        "blocked": (event, "blocked", True),
        "unmatched": (review, "reason", "missing-price"),
        "stale": (old, "materialized_input_sha256", "stale"),
        "completion": (event, "completion_quote", {"model": "adjusted"}),
        "price": (event["scenario_speedups"], "b", 2.01),
        "alias": (report, "unified_rows", [row, row]),
    }
    target, key, replacement = edits[kind]
    target[key] = replacement
    assert not dec.request_exchange_service(report, old)


def test_nominal_direction_cannot_replace_independent_request_bounds():
    report, _, row, event, review = pair()
    common = dict(domain=[1], memory=[1], stores=[1])
    bound = dict(**common, waves=[1, 1], words=[24, 29], cost=[10., 10.], request_bounds=[[10., 10.], [12., 12.]])
    candidate = dict(**common, waves=[2, 2], words=[19, 20], cost=[8., 8.], request_bounds=[[5., 5.], [8., 8.]])
    quote = dict(num_warps=2, trial=0, source=dec.WIDTH, width_reference_abi="abi1", width_candidate_abi="abi2",
                 materialized_input_sha256="mat2", normal_projection_sha256="ir2", baseline_normal_sha256="ir1",
                 pressure_ratio=1.25)
    inventory = dict(normal_sha256="ir2", normal_with_abi_sha256="abi2", shared=64, resident=2)
    reference = dict(normal_sha256="ir1", normal_with_abi_sha256="abi1", shared=64, resident=2)
    observation = dict(num_warps=2, trial=0, accepted=True, candidate=candidate, gain=1.25, issue_ratio=2.)
    report["width_cost"] = dict(reference=reference,
                                candidates=[dict(quote, inventory=inventory, admitted=True)],
                                nonmatrix_review=dict(bounded_reference=bound, checks=[observation]))
    check = dict(qualified=True, pair="pair")

    def eligible():
        return dec._exchange_service(report, report["unified_baseline"], row, event, review, quote, check, {})

    assert not eligible()
    observation["independent_request_gain"] = 1.25
    assert eligible()
    inventory["shared"] += 1
    assert not eligible()
    inventory["shared"] -= 1
    observation["independent_request_gain"] = 1.
    assert not eligible()
    observation["independent_request_gain"] = 1.25
    candidate["request_bounds"][1][1] = 11.
    assert not eligible()
    candidate["request_bounds"][1][1] = 8.
    check["pair"] = "other"
    assert not eligible()

@pytest.mark.parametrize("failure", ["none", "stale", "altered", "mixed", "incomplete", "unqualified"])
def test_service_gains_do_not_leak_into_calendar_ranking(failure):
    # A width with the lower local estimate still has the faster calendar.
    profiles = ["a", "b", "c"]
    def calendar(times):
        return [dict(profile_sha256=k, predicted_ns=v) for k, v in zip(profiles, times)]
    base = dict(scenarios=calendar([100., 100., 120.]))
    rows = {}
    group = []
    for w, times, gain in [(2, [90., 90., 90.], 3.), (4, [60., 60., 80.], 1.1)]:
        rows[w, 0] = dict(scenarios=calendar(times))
        item = dict(num_warps=w, trial=0, source=dec.WIDTH)
        ratios = {k: p/v for k, p, v in zip(profiles, (100., 100., 120.), times)}
        proof = dict(pair=str(w), independent=dec.WIDTH, scenario_speedups=ratios)
        check = dict(qualified=True, minimum_speedup=gain, claim="paired-service", pair=str(w),
                     joint_exchange_comparison=proof)
        group.append((item, check))
    if failure == "stale":
        proof["pair"] = "old"
    elif failure == "altered":
        ratios["c"] = 1.1
    elif failure == "mixed":
        check.pop("joint_exchange_comparison")
    elif failure == "incomplete":
        ratios.pop("a")
    elif failure == "unqualified":
        check["qualified"] = False
    scores = dec.joint_evidence.ordinary_order(base, rows, group)
    if failure == "none":
        assert scores == {(2, 0): 220./180., (4, 0): 220./140.}
        assert check["ordinary_comparison"]["distinct"] == 2
    else:
        assert not scores
        assert all("ordinary_comparison" not in a for _, a in group)


def test_nomination_loads_the_bound_member_without_rewriting_a_quote():
    report, quote, row, *_ = pair()
    before = deepcopy(report)
    assert "physical_input_sha256" not in quote and "normal_ttgir_sha256" not in quote
    assert dec.verified_normal_member(report, quote) is row
    assert "normal_ttgir_sha256" not in quote and "physical_input_sha256" not in quote
    assert report == before


@pytest.mark.parametrize("stale", ["physical_input_sha256", "normal_ttgir_sha256",
                                   "normal_projection_sha256", "fixed_program_sha256",
                                   "materialized_input_sha256", "width_candidate_abi", "ordinary"])
def test_conflicting_projection_cannot_inherit_a_canonical_identity(stale):
    report, quote, *_ = pair()
    if stale == "ordinary":
        quote["ordinary_event_binding"]["normal_sha256"] = "another"
    else:
        quote[stale] = "another"
    with pytest.raises(ValueError):
        dec.verified_normal_member(report, quote)


def test_missing_duplicate_and_legacy_member():
    report, quote, row, *_ = pair()
    for members in ([], [row, row]):
        report["unified_rows"] = members
        with pytest.raises(ValueError):
            dec.verified_normal_member(report, quote)
    report["layout_opt_policy"] = "unified-v1"
    assert dec.verified_normal_member(report, quote) is quote
