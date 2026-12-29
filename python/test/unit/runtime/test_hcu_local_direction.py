"""Conditional directions are secondary inputs, never absolute kernel prices."""
import pytest
from triton.backends.hcu.layout_opt.policy import supplement as s


def arm(w, n, gap):
    placement = dict(waves_per_cta=w, grid_ctas=64, compute_units=8, partitions=4, hard_veto=False,
                     bounds=dict(complete_pure_work=True, cta_to_cu_map="native-round-robin-fixed",
                                 total_valu_ns=n, largest_cu_valu_ns=n / 8), gap=gap)
    return dict(num_warps=w, trial=0, scenarios=[dict(profile_sha256="p", partition_placement=placement,
                                                      critical_path_ns=n, predicted_ns=n, resource_demand_ns=n)])


@pytest.mark.parametrize("change", ["hard", "pressure", "profile", "grid", "coverage", "trial"])
def test_calendar_requires_matching_work_and_mapping(change):
    base, row = arm(4, 12, None), arm(2, 8, s.UNRESOLVED)
    assert s.placement(base, row) == {"p": 1.5}
    a = row["scenarios"][0]
    if change == "hard":
        a["partition_placement"]["hard_veto"] = True
    elif change == "pressure":
        a["resource_demand_ns"] = 13
    elif change == "profile":
        a["profile_sha256"] = "other"
    elif change == "grid":
        a["partition_placement"]["grid_ctas"] = 1
    elif change == "coverage":
        a["partition_placement"]["bounds"]["complete_pure_work"] = False
    else:
        row["trial"] = 1
    assert not s.placement(base, row)


def test_removal_requires_all_paths_and_capacity():
    metrics = dict(observable_shared_conversion=True, nonincreasing_total_live_words=True, shared_decrease=True,
                   preserves_collective_kind=True, less_collective_work=True, latency_nonincrease=True,
                   base_nonworse=True, resident_waves=[3, 3], predicted=[1.3, 1.2], retained_shared_conversions=[2, 0])
    assert s._collective(metrics) == dict(nominal=1.3, **{"eight-trip": 1.2})
    assert not s._collective(metrics | dict(resident_waves=[3, 2]))
    assert not s._collective(metrics | dict(retained_shared_conversions=[2, 1]))
    assert not s._collective(metrics | dict(predicted=[1.3, .99]))


def test_transport_requires_saving_on_both_axes():
    pair = dict(reference_sha256="old", candidate_sha256="new")
    path = dict(issue_ns=dict(delta=[1, 2]), dependency_ns=dict(delta=[1, 3]))
    record = dict(cost_comparable=True, rejected=[s.RESOURCE_UNPRICED_WORK],
                  paired_work=pair | dict(reductions=["barriers", "on_chip_exchange_bytes", "lds_bytes"]),
                  transport_difference=pair | dict(regions={"r": path}), nominal_speedup=1.1,
                  eight_trip_speedup=1.1, envelope_speedup=1.01)
    old, new = [dict(physical_input_sha256=p) for p in ("old", "new")]
    assert s._transport(old, new, record)
    assert not s._transport(new, old, record)
    assert not s._transport(old, new, record | dict(rejected=[s.RESOURCE_UNPRICED_WORK, "hard"]))
    path["dependency_ns"]["delta"][0] = -1
    assert not s._transport(old, new, record)


@pytest.mark.parametrize("veto", [dict(backend_attempts=[{}]), dict(wave_risk=dict(removed=[(1, 0)])),
                                  dict(wave_risk=dict(errors=["unverified"])), dict(wave_secondary=True)])
def test_closed_chain_stays_closed(veto):
    report = dict(decision_authority=dict(reviews=[]), fixed_program_sha256="a",
                  frozen_logical_lineage=dict(layout_only=True, fixed_program_sha256="a"))
    assert s.collect(report | veto, dict(reference=(4, 0)), {}) == {}


def test_missing_placement_does_not_erase_a_consistent_calendar_loss():
    base, row = arm(4, 10, None), arm(2, 12, s.UNRESOLVED)
    conflict = s.adverse_calendar(base, row)
    assert conflict["direction"] == "slower" and s.UNRESOLVED in conflict["remaining_limits"]
    row["scenarios"][0]["profile_sha256"] = "foreign"
    assert s.adverse_calendar(base, row) is None
    assert s.adverse_calendar(base, arm(2, 8, s.UNRESOLVED)) is None
