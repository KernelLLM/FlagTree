"""Sensitivity and scope checks at fixed Normal identities."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.policy import joint_evidence as joint


def arm(w, normal, *times):
    return dict(num_warps=w, trial=0, physical_input_sha256=normal,
                scenarios=[dict(profile_sha256=str(i), predicted_ns=t) for i, t in enumerate(times)])


def calendars():
    base = arm(4, "a", 100, 200, 200, 200)
    rows = {(1, 0): arm(1, "b", 96, 100, 100, 100), (2, 0): arm(2, "c", 85, 150, 150, 150)}
    group = []
    for (w, _), row in rows.items():
        prices = {a["profile_sha256"]: a["predicted_ns"] / b["predicted_ns"]
                  for a, b in zip(base["scenarios"], row["scenarios"])}
        group.append((dict(num_warps=w, trial=0, scenario_speedups=prices),
                      dict(qualified=True, claim="schedule", minimum_speedup=min(prices.values()))))
    return base, rows, group


def test_coalesce_columns_across_candidates_not_per_candidate():
    base, rows, group = calendars()
    result = joint.ordinary_order(base, rows, group)
    assert result == pytest.approx({(1, 0): 300 / 196, (2, 0): 300 / 235})
    assert result == joint.ordinary_order(base, rows, list(reversed(group)))
    assert all(r["ordinary_comparison"]["distinct"] == 2 for _, r in group)
    rows[2, 0]["scenarios"][-1]["predicted_ns"] = 125
    group[1][0]["scenario_speedups"]["3"] = 1.6
    assert joint.ordinary_order(base, rows, group)[1, 0] == pytest.approx(500 / 296)


@pytest.mark.parametrize("field", ["negative", "missing", "nan", "pruned", "adjusted", "rejected",
                                    "direction", "work", "foreign", "dup", "bad", "mixed", "different"])
def test_ordinary_order_cannot_grant_or_replace_a_guarded_price(field):
    base, rows, group = calendars()
    item, review = group[0]
    point = rows[1, 0]["scenarios"][0]
    if field == "negative":
        point["predicted_ns"] = 101.
        item["scenario_speedups"]["0"] = 100 / 101
    elif field == "missing":
        item["scenario_speedups"].pop("1")
    elif field == "nan":
        point["predicted_ns"] = float("nan")
    elif field == "pruned":
        point["calendar_demand_pruned"] = True
    elif field == "adjusted":
        review["endpoint_basis"] = "producer-bound"
    elif field == "rejected":
        review["qualified"] = False
    elif field == "direction":
        item["direction_only"] = True
    elif field == "work":
        review["claim"] = "work"
    elif field == "foreign":
        point["profile_sha256"] = "x"
    elif field == "dup":
        base["scenarios"][0]["profile_sha256"] = "1"
    elif field == "bad":
        base["scenarios"][0]["predicted_ns"] = 0
    elif field == "mixed":
        review["minimum_speedup"] = None
    else:
        item["scenario_speedups"]["0"] = 100.
    saved = deepcopy(group)
    assert not joint.ordinary_order(base, rows, group)
    assert group == saved


def local():
    r = dict(state="local-work-covered", scope="transport", reference_sha256="a", candidate_sha256="b",
             difference=dict(proved=True, active_read_lanes=[[96, 64], [64, 48]], active_write_lanes=[32, 64]))
    item = dict(service_state=r["state"], service_scope=r["scope"], whole_kernel_time=False)
    return [{}, arm(4, "a"), arm(2, "b"), dict(physical_input_sha256="b", service_review=r),
            [(item, dict(qualified=True, pair="ab", claim="service")),
             (dict(whole_kernel_time=True), dict(qualified=True, pair="ab", claim="service"))]]


@pytest.mark.parametrize("what", ["bound", "wrong", "unknown", "same", "wider", "zero", "signed"])
def test_coverage_depends_on_changed_work_and_exact_pair(what):
    args = local()
    review = args[3]["service_review"]
    if what == "wrong":
        review["reference_sha256"] = "another-reference"
    if what == "unknown":
        review["difference"].pop("active_write_lanes")
    if what in ("same", "wider"):
        args[2]["num_warps"] = 4 if what == "same" else 8
    if what == "zero":
        review["difference"].update(active_write_lanes=[0], active_read_lanes=[[4], [2]])
    if what == "signed":
        args[-1][0][0].pop("service_state")
        args[-1][0][1]["claim"] = "signed-difference"
    joint.combine(*args)
    check, complete = [i for _, i in args[-1]]
    assert check["qualified"] == (what in ("same", "wider", "zero", "signed"))
    assert complete["qualified"]
    if what == "bound":
        assert check["exposure"]["increased"] == ["read", "write"]


def signed():
    old = dict(packed=6, unpacked=5)
    new = dict(packed=15, unpacked=14)
    supply = dict(compensated=True, basis="unpredicated-normal-template", replaced_width_guard="width",
                  grid_ctas=2048, compute_units=80, resident_scenarios=[old, new])
    ref = dict(width=4, normal_sha256="a", issue_residency=old, matrix_geometry=[
        dict(logical_waves=1, physical_waves=4, replica_execution_proved=False)])
    c = dict(width=1, num_warps=1, trial=0, reference_normal_sha256="a", normal_sha256="b",
             issue_residency=new, matrix_supply=supply)
    report = dict(default_source_cost=dict(reference=ref, candidates=[c]))
    return [report, arm(4, "a"), arm(1, "b"), {}, [({}, dict(qualified=True, pair="ab", claim="signed-difference"))]]


@pytest.mark.parametrize("case", ["missing", "template", "known", "other", "unbound", "zero", "same", "tail"])
def test_replica_issue_and_occupancy_are_not_two_independent_gains(case):
    args = signed()
    ref = args[0]["default_source_cost"]["reference"]
    row = args[0]["default_source_cost"]["candidates"][0]
    supply = row["matrix_supply"]
    if case == "missing":
        del row["matrix_supply"]
    if case == "known":
        ref["matrix_geometry"][0]["replica_execution_proved"] = True
    if case == "other":
        args[1]["physical_input_sha256"] = "another-reference"
    if case == "unbound":
        supply["resident_scenarios"] = []
    if case == "zero":
        supply["compute_units"] = 0
    if case == "same":
        row["issue_residency"].update(packed=24, unpacked=20)
    if case == "tail":
        row["issue_residency"].update(packed=24, unpacked=20)
        supply["grid_ctas"] = 80 * 23 + 1
    joint.combine(*args)
    check = args[-1][0][1]
    assert check["qualified"] == (case in ("missing", "known", "same"))
    if case in ("tail", "template"):
        assert check["reason"] == "uncovered-replica-residency"
        assert len(check["exposure"]["resident_waves"]) == 4
