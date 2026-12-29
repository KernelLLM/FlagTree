from triton.backends.hcu.layout_cfg_resource_cost import _same_mixed_service
from triton.backends.hcu.layout_issue_envelope import plane_value, traffic_planes


HARDWARE = {
    'resources': {'compute_units': {'value': 1}},
    'parameters': {key: {'value': 1} for key in ('shared_bandwidth', 'barrier_latency', 'global_bandwidth',
                                                'wave_exchange_bandwidth', 'global_batch_interval')},
}
GRID = [2, 1, 1]
PROFILE = {'hardware_profile': HARDWARE}


def path(*, compute=7, packets=2, duplicate=1, ready=0, payload=5):
    work = dict(compute_service_ns_cu=compute, lds_bytes=0, shuffle_bytes=0,
                barriers=0, global_payload_bytes=payload, vmem_wave_packets=packets)
    exposure = dict(partition_service_ns=0, dependency_window_ns=ready, cta_turnover_ns=0)
    price = plane_value(traffic_planes(work, duplicate, exposure, GRID, HARDWARE), 1, 1)
    return dict(per_cta=work, eight_trip_per_cta=work, repeated_read_bytes_per_cta=duplicate,
                eight_trip_repeated_read_bytes_per_cta=duplicate, wave_exposure=exposure,
                service_demand_ns=price, eight_trip_demand_ns=price)


def test_common_mixture_retains_both_paths_and_keeps_inactive_tie():
    inactive = path(packets=1, payload=1, compute=1, duplicate=0)
    reference = {'true': path(), 'false': inactive}
    candidate = {'true': path(compute=5, payload=4), 'false': inactive}
    assert _same_mixed_service(reference, candidate, GRID, PROFILE) is None
    candidate['false'] = path(packets=2, payload=1, compute=1, duplicate=0)
    assert _same_mixed_service(reference, candidate, GRID, PROFILE) == 'per-CTA-proved-path-demand-increases'


def test_same_total_is_insufficient_when_one_shared_service_plane_regresses():
    quiet = path(packets=1, payload=1, compute=1, duplicate=0)
    reference = {'true': path(), 'false': quiet}
    # Its independent read fraction increases link work although full traffic and compute improve.
    candidate = {'true': path(compute=5, duplicate=0), 'false': quiet}
    assert _same_mixed_service(reference, candidate, GRID, PROFILE) == 'proved-path-service-plane-increases'
    candidate['true'] = path(ready=15, compute=5, payload=4)
    assert _same_mixed_service(reference, candidate, GRID, PROFILE) == 'proved-path-service-plane-increases'
