"""A vector global request has a physical queue even without buffer-domain rows."""
from copy import deepcopy
from itertools import product

import pytest
from triton.backends.hcu.layout_opt.scheduling import request_queue as queue
from triton.backends.hcu.layout_opt.policy.completion_delta import calendar


def raw():
    return dict(global_wave_requests=[dict(direction="load", lane_bytes=4, wave_requests=4)],
                global_request_queue=dict(requests_per_wave=4, modeled_packets=4),
                width_specific_memory_services=True, time_unit="ns", score_available=True,
                resource_demands=[dict(resource=f"cu0:slot0:wave{i}:global_inflight", channels=4,
                                       busy_channel_ns=400 - 100 * i, demand_lower_bound_ns=100 - 25 * i)
                                  for i in range(2)])


@pytest.mark.parametrize("alter", [
    lambda q: q.update(global_wave_requests=[]), lambda q: q.update(score_available=False),
    lambda q: q.update(calendar_demand_pruned=True), lambda q: q.update(time_unit="us"),
    lambda q: q["global_request_queue"].update(modeled_packets=3),
    lambda q: q["global_request_queue"].update(requests_per_wave=2),
    lambda q: q["resource_demands"][0].update(demand_lower_bound_ns=200),
    lambda q: q["resource_demands"][0].update(busy_channel_ns=float("nan")),
    lambda q: q["resource_demands"][0].update(resource="unbound:global_inflight"),
    lambda q: q["resource_demands"].append(q["resource_demands"][0]),
    lambda q: q["resource_demands"].clear(),
])
def test_partial_queue_evidence_is_never_free(alter):
    q = raw()
    alter(q)
    assert queue.observe(q) is None


def point(n, t, p, d):
    return dict(service_receipt=dict(input_sha256=n, context_sha256="ctx", profile_sha256="v", memory={}),
                service_tasks=18, profile_sha256="v", predicted_ns=t, critical_path_ns=p, resource_demand_ns=d,
                coverage={"tt.store|tensor:!tt.ptr<f32>,tensor:f32->": 2},
                partition_placement=dict(grid_ctas=1, compute_units=4, partitions=4, waves_per_cta=2))


def test_queue_proof_is_bound_and_never_a_scalar_alias():
    q = queue.observe(raw())
    assert q["requests"] == 4 and q["maximum_busy_ns"] == 400
    left, right = point("a", 400, 130, 140), point("b", 320, 110, 110)
    assert queue.pair({}, left, right) is None
    scalar = dict(left, coverage={"tt.load|scalar:!tt.ptr<i32>->scalar:i32": 1})
    assert queue.pair({}, scalar, scalar) == ()
    report = dict(completion_requests={"a": {"v": queue.seal(left, q)}, "b": {"v": queue.seal(right, deepcopy(q))}})
    assert queue.pair(report, left, right) == (400, 400)
    assert queue.pair(report, left, dict(right, service_tasks=19)) is None
    assert queue.pair(report, left, dict(right, profile_sha256="other")) is None
    q["requests"] = 500
    assert queue.pair(report, left, right) is None


def test_queue_can_reverse_an_apparently_shorter_calendar():
    a = point("a", 400, 130, 140)
    b = point("b", 320, 110, 110)
    rates = dict(global_batch_interval=4, global_bandwidth=13.)
    assert calendar(a, b, rates, queues=None) is None
    assert calendar(a, b, rates, queues=(300, 200))["non_regressing"]
    d = calendar(a, b, rates, queues=(300, 600))
    assert d["endpoints_ns"]["serialized_returns"] == (400, 600)
    assert d["worst_ns"] == 200 and not d["non_regressing"]


def test_two_return_endpoints_cover_all_common_capacities():
    for t, u, x, y in product(range(1, 8), repeat=4):
        if u <= t and max(u, y) <= max(t, x):
            for k in [1, 1.125, 2, 4, 8, 16]:
                assert max(u, y / k) <= max(t, x / k)
