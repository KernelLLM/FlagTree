"""A matched pair of issue-round witnesses carries no end-to-end price."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.policy import joint_evidence as model


def fixture():
    def member(w):
        return dict(physical_input_sha256=f"p{w}", normal_ttgir_sha256=f"d{w}", materialized_input_sha256=f"m{w}",
                    num_warps=w, trial=0)

    def site(i):
        return dict(kind=("load", "store")[i], operation=i, logical_operation=0, control_region="region",
                    maximum_payload_bytes=1024, charged_payload_bytes=1024, segment_bytes=16,
                    bound_available=True, charged_wave_packets=4, maximum_wave_issue_slots=8,
                    data_dependent_address=False, has_ssa_mask=True, maximum_element_request_slots=512)

    def work(w):
        return dict(available=True, input_sha256=f"p{w}", projected_memory_request_bounds=dict(
            operations=[site(0), site(1)]))

    proof = dict(reference_sha256="p4", candidate_sha256="p2", reductions=["partition_service_ns"])
    return dict(rejected=[], paired_work=proof), member(4), member(2), work(4), work(2)


def review(record, base, row, a, b):
    model.observe_issue_rounds(record, base, row, a, b)
    entries = [dict(x, normal_resource_observation={}) for x in (base, row)]
    return model._store_exposure(dict(resource_fallback=dict(scores=entries)), base, row, record)


@pytest.mark.parametrize("also_lds", [False, True])
def test_issue_rounds_are_a_local_counterexample_only(also_lds):
    record, base, row, a, b = fixture()
    if also_lds:
        record["paired_work"]["reductions"].append("lds_bytes")
    original = deepcopy([a, b])
    risk = review(record, base, row, a, b)
    assert risk["reason"] == "uncovered-wave-issue-rounds"
    assert risk["issue"]["sites"]["load"]["rounds"] == [1, 2]
    assert "delta_ns" not in risk and record["rejected"] == [] and [a, b] == original
    assert model._round_exposure(record, base, dict(row, normal_ttgir_sha256="stale")) is None


@pytest.mark.parametrize("field, value", [
    ("kind", "store"), ("maximum_payload_bytes", 2048), ("maximum_element_request_slots", 256),
    ("charged_payload_bytes", 1023), ("charged_wave_packets", 2), ("bound_available", False),
    ("data_dependent_address", True), ("control_region", "other"), ("has_ssa_mask", False),
    ("segment_bytes", 64), ("operation", 4), ("logical_operation", 2), ("charged_wave_packets", True),
    ("maximum_wave_issue_slots", 3), ("charged_wave_packets", -2),
])
def test_incomplete_or_conflicting_site_gives_no_objection(field, value):
    record, base, row, a, b = fixture()
    b["projected_memory_request_bounds"]["operations"][0][field] = value
    assert review(record, base, row, a, b) is None


@pytest.mark.parametrize("bad", ["reference", "candidate", "source", "unavailable", "prior", "alternate", "widen",
                                 "path", "alias", "region", "less", "unbound"])
def test_independent_or_unmatched_evidence_survives(bad):
    r, x, y, a, b = fixture()
    if bad in ("reference", "candidate"):
        r["paired_work"][bad + "_sha256"] = "stale"
    if bad == "source":
        b["input_sha256"] = "stale"
    if bad == "unavailable":
        a["available"] = False
    if bad == "prior":
        r["rejected"] = ["other"]
    if bad == "alternate":
        r["paired_work"]["reductions"].append("unique_link_bytes")
    if bad == "widen":
        y["num_warps"] = 8
    if bad == "path":
        a["projected_memory_request_bounds"]["operations"].pop()
    if bad == "unbound":
        x["normal_ttgir_sha256"] = ""
    for w in (a, b):
        ops = w["projected_memory_request_bounds"]["operations"]
        if bad == "region":
            ops[0]["control_region"] = "another"
        if bad == "alias":
            ops.append(ops[0])
        if bad == "less":
            ops.append(dict(ops[0], operation=4, charged_wave_packets=8 if w is a else 2))
    assert review(r, x, y, a, b) is None

def test_conversion_changes_numbering_but_not_memory_site_order():
    r, x, y, a, b = fixture()
    first, last = b["projected_memory_request_bounds"]["operations"]
    first["operation"], last["operation"] = 12, 29
    assert review(r, x, y, a, b)["issue"]["sites"]["store"]["operations"] == [1, 29]


@pytest.mark.parametrize("kind", ["decreasing", "duplicate", "negative", "missing", "reordered"])
def test_malformed_visit_cannot_supply_pressure(kind):
    r, x, y, a, b = fixture()
    ops = b["projected_memory_request_bounds"]["operations"]
    if kind == "missing":
        del ops[0]["operation"]
    elif kind == "reordered":
        ops.reverse()
    else:
        ops[0]["operation"] = {"negative": -1, "duplicate": 1, "decreasing": 12}[kind]
    assert review(r, x, y, a, b) is None


def link_pair():
    record, base, row, left, right = fixture()
    for work, width, unique in [(left, 4, 16), (right, 2, 18)]:
        ops = work["projected_memory_request_bounds"]["operations"]
        ops.append(dict(ops[0], operation=2, charged_payload_bytes=32 * width))
        for op in ops:
            op["charged_wave_packets"] = width
        total = 2048 + width * 32
        cta = dict(global_payload_bytes=total)
        waves = dict(projected_services_ns=dict(global_link_payload=total / 16),
                     unique_pointwise_wave_groups=unique)
        work.update(per_cta=cta, eight_trip_per_cta=cta.copy(), aggregate_execution_available=True,
                    service_demand_ns=total / 16, eight_trip_demand_ns=total / 16,
                    physical_wave_work=dict(complete=True, per_cta=waves, eight_trip_per_cta=deepcopy(waves)))
    record["nominal_speedup"] = 2176 / 2112
    return record, base, row, left, right


def test_width_scaled_read_traffic_does_not_ensure_link_savings():
    r, x, y, a, b = link_pair()
    issue = review(r, x, y, a, b)
    assert issue["reason"] == "unverified-distinct-link-reduction"
    assert issue["traffic"]["requests"] == [2176, 2112]
    assert issue["traffic"]["unique_pointwise_groups"] == [16, 18]
    y["normal_ttgir_sha256"] = "other"
    entries = [dict(t, normal_resource_observation={}) for t in (x, y)]
    assert model._store_exposure(dict(resource_fallback=dict(scores=entries)), x, y, r) is None


@pytest.mark.parametrize("edit", ["price", "cta", "trip", "other", "groups", "missing", "widen",
                                  "store", "count", "unrelated", "issue", "full", "geometry"])
def test_link_sensitivity_is_specific_to_matched_physical_observations(edit):
    r, x, y, a, b = link_pair()
    ops = b["projected_memory_request_bounds"]["operations"]
    if edit == "price":
        r["nominal_speedup"] = 1.01
    if edit == "cta":
        b["per_cta"]["global_payload_bytes"] -= 8
    if edit == "trip":
        b["eight_trip_demand_ns"] *= 2
    if edit == "other":
        r["paired_work"]["reductions"].append("lds_bytes")
    if edit == "groups":
        for name in ("per_cta", "eight_trip_per_cta"):
            b["physical_wave_work"][name]["unique_pointwise_wave_groups"] = 15
    if edit == "missing":
        a["physical_wave_work"]["complete"] = False
    if edit == "widen":
        y["num_warps"] = 8
    if edit == "store":
        for arm in (a, b):
            arm["projected_memory_request_bounds"]["operations"][-1]["kind"] = "store"
    if edit == "count":
        ops[-1]["charged_payload_bytes"] += 2
    if edit == "unrelated":
        a["service_demand_ns"] += 1
    if edit == "issue":
        ops[-1]["charged_wave_packets"] = 3
    if edit == "full":
        ops[-1]["maximum_payload_bytes"] = ops[-1]["charged_payload_bytes"]
    if edit == "geometry":
        ops[0]["maximum_payload_bytes"] *= 2
    assert review(r, x, y, a, b) is None
