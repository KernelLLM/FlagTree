"""A proved register path may break only an existing, equal-width resource tie."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_unified_scoring import _order_register_ties
from triton.backends.hcu.layout_wave_cost import RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE
from triton.backends.hcu.layout_wave_supply import _localized_exchange, _refine_lds_ties, SHARED_MODES


def projection(w, shared):
    demand = dict(lds_bytes=64 * shared, barriers=shared, shuffle_bytes=256 * shared,
                  global_payload_bytes=512, compute_service_ns_cu=10, vmem_wave_packets=5)
    work = dict(available=True, aggregate_execution_available=True, assumptions={},
                per_cta=demand, eight_trip_per_cta=dict(demand),
                service_demand_ns=15 + shared * w, eight_trip_demand_ns=15 + shared * w,
                wave_exposure=dict(first_result_chain_ns_per_cta=2 + shared))
    allocations = dict.fromkeys(SHARED_MODES, 32) if shared else {SHARED_MODES[0]: 0}
    resource = dict(pressure_available=True, packed_words_per_thread=32, unpacked_words_per_thread=48,
                    num_warps=w, shared_candidates=allocations)
    route = dict(route="shared-transfer" if shared else "register-only",
                 dependency=dict(value_flow_closed=True, same_block_ssa_closed=True,
                                 observable_consumers=["global-or-shared-store"]))
    return dict(input_sha256=str((w, shared)), resources=resource, work=work,
                collective_domains=[("tt.reduce", 0, 4, 16)], conversion_sites=[route])


def prove(item, *, ref=None, peer=None, cap=15, threshold=1.1):
    caps = dict(wave_size=64, register_allocation_words_per_wave=256, shared_allocation_bytes_per_cta=256,
                max_ctas_per_cu=16, max_waves_per_cu=32, register_words_per_cu=65536, shared_bytes_per_cu=65536)
    return _localized_exchange(ref or projection(4, 1), peer or projection(2, 1), item, caps, [2, 3], 4, threshold,
                               {"per_cta": cap, "eight_trip_per_cta": cap})


def test_projection_must_prove_a_real_reduction_at_the_same_price():
    q = projection(2, 0)
    assert prove(q)["projected_minimum_speedup"] == 19 / 15
    assert not prove(q, cap=14)
    assert not prove(q, threshold=19 / 15)
    assert not prove(q, peer=projection(2, 0))
    assert not prove(q, ref=projection(4, 0))
    assert not prove(projection(2, 1))


@pytest.mark.parametrize("field, value", [
    ("available", False), ("aggregate_execution_available", False),
    ("assumptions", {"scalar-fma-equivalent-dot": 2}), ("eight_trip_demand_ns", float("nan")),
    ("wave_exposure", {"first_result_chain_ns_per_cta": 3}),
])
def test_incomplete_or_nonimproving_projection_fails_closed(field, value):
    x = projection(2, 0)
    x["work"][field] = value
    assert not prove(x)


@pytest.mark.parametrize("key, value", [
    ("barriers", 1), ("lds_bytes", 1), ("shuffle_bytes", 1),
    ("global_payload_bytes", 513), ("vmem_wave_packets", 6), ("compute_service_ns_cu", 11),
    ("vmem_wave_packets", float("nan")), ("compute_service_ns_cu", -1),
])
def test_repeated_projection_also_must_prove_no_other_demand_increase(key, value):
    x = projection(2, 0)
    x["work"]["eight_trip_per_cta"][key] = value
    assert not prove(x)


def test_reject_unmatched_producer_open_flow_or_occupancy_loss():
    x = projection(2, 0)
    x["collective_domains"] = [("tt.reduce", 0, 16, 4)]
    assert not prove(x)
    x = projection(2, 0)
    x["conversion_sites"][0]["dependency"]["value_flow_closed"] = False
    assert not prove(x)
    x = projection(2, 0)
    x["conversion_sites"][0]["dependency"]["observable_consumers"] = []
    assert not prove(x)
    x = projection(2, 0)
    x["resources"]["unpacked_words_per_thread"] = 240
    assert not prove(x)
    x = projection(2, 0)
    x["resources"]["shared_candidates"] = {SHARED_MODES[0]: 32}
    assert not prove(x)


def test_no_projection_without_equal_cost_and_eligible_same_width_peer():
    def unexpected(*_):
        raise AssertionError("must not enter projection")
    records = [dict(num_warps=4, trial=0, rejected=[], candidate_scenarios_ns=[["a", 2]]),
               dict(num_warps=2, trial=1, rejected=[RESOURCE_CTA_DEMAND_INCREASE],
                    candidate_scenarios_ns=[["a", 2]])]
    for delta in (False, True):
        if delta:
            records[0].update(num_warps=2, candidate_scenarios_ns=[["a", 1]])
        assert not list(_refine_lds_ties(records, (8, 0), {}, {}, {}, unexpected, {}, [3], 4, 1.1))


def test_order_only_swaps_verified_peer_slots():
    a = dict(num_warps=2, trial=0, source=RESOURCE_ADMISSION_SOURCE, scenario_speedups={"nominal": 1.2})
    b = dict(a, trial=4, register_exchange={"peer_trial": 0})
    c = dict(a, num_warps=8)
    d = dict(b, trial=5)
    assert _order_register_ties([a, c, b, d]) == [b, c, a, d]
    assert _order_register_ties([c, b]) == [c, b]
    e = deepcopy(b)
    e["scenario_speedups"]["nominal"] -= .001
    assert _order_register_ties([a, e]) == [a, e]
