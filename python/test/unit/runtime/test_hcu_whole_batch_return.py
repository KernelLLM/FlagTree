"""Bind priced Normal wave batches to their consumers and CTA drains."""
from copy import deepcopy

from test_hcu_bound_mem_service import packet_count
from test_hcu_memory_service_p18 import RATES, arm, service
from triton.backends.hcu.layout_opt.models.memory.batch_return import return_classes
from triton.backends.hcu.layout_opt.scheduling.service_coverage import STATIC_MASK, observe_traced


def _native_quotes(raw, batches, *, direction="load", width=2):
    item, = raw["buffer_service_domain_diagnostics"]["operations"]
    item.update(direction=direction, lane_bytes_min=width, lane_bytes_max=width)
    raw["buffer_concurrency"]["batches"] = [
        dict(direction=direction, lane_bytes=width, packets=count, wave_batches=number,
             waves_per_cta=raw["num_warps"], active_ctas_per_cu=1)
        for count, number in batches
    ]
    return item


def test_exact_inventory_reconciles_heterogeneous_whole_batches():
    raw = arm(5., [5., 7.])
    item = _native_quotes(raw, [(1, 1), (2, 1)])
    item.update(wave_packets=3, packet_wait=dict(packets_per_wave_batch_min=1, packets_per_wave_batch_max=2,
                multi_packet_wave_batches=1, whole_result_wave_batches=2, uniform_packet_progress_wave_batches=0))
    assert return_classes(raw, {1: item}, linear_required=False) == ({1}, False)
    assert service.observe(raw, RATES, upper=True)["wave_packets"] == 3

    wrong_packet_count = deepcopy(raw)
    wrong_packet_count["buffer_concurrency"]["batches"][1]["packets"] = 3
    assert service.observe(wrong_packet_count, RATES, upper=True)["reason"] == "unbounded-candidate-packet-wait"

    wrong_width = deepcopy(raw)
    wrong_width["buffer_concurrency"]["batches"][1]["lane_bytes"] = 4
    assert service.observe(wrong_width, RATES, upper=True)["reason"] == "unbounded-candidate-packet-wait"


def test_static_multi_packet_lookup_requires_a_whole_result():
    raw = arm(5., [5., 7.])
    item = _native_quotes(raw, [(2, 2)])
    packet_count(item, 2)
    raw.update(input_sha256="input", profile_payload_sha256="profile", execution_context_sha256="context",
               score_available=True, deployment_ineligible_reasons=[STATIC_MASK])
    raw["buffer_concurrency"]["batches"][0].update(packet_order="static-packet-offsets", active_packet_lanes=100)
    qualified = observe_traced(raw, RATES, upper=True)
    assert set(qualified["covered_limits"]) == {STATIC_MASK, service._WAIT_GROUPS}
    assert qualified["static_packet_binding"]["table_hits"] == 2

    item["packet_wait"].update(whole_result_wave_batches=0, uniform_packet_progress_wave_batches=2)
    assert observe_traced(raw, RATES, upper=True)["reason"] == "unpriced-candidate-service"


def test_whole_store_return_is_part_of_cta_drain():
    raw = arm(5., [5.])
    _native_quotes(raw, [(1, 1)], direction="store")
    graph_nodes, schedule_nodes = raw["service_graph"]["tasks"], raw["schedule"]["tasks"]
    for task in (graph_nodes[1], schedule_nodes[1]):
        task["label"] = task["label"].replace("buffer_load", "buffer_store")
    graph_nodes.append(dict(id=2, label="cta0:complete", latency_ns=0., dependencies=[1], holds=[], services=[]))
    schedule_nodes.append(dict(id=2, label="cta0:complete", start_ns=10., duration_ns=0., finish_ns=10., reservations=[]))
    raw["service_task_count"] = 3
    raw["cta_assignments"][0]["end_task"] = 2
    assert service.observe(raw, RATES, upper=True)["wave_batches"] == 1

    wrong_direction = deepcopy(raw)
    wrong_direction["buffer_service_domain_diagnostics"]["operations"][0]["direction"] = "load"
    wrong_direction["buffer_concurrency"]["batches"][0]["direction"] = "load"
    assert service.observe(wrong_direction, RATES, upper=True)["reason"] == "unmatched-buffer-return-direction"

    graph_nodes[2].update(dependencies=[], issue_dependencies=[1])
    assert service.observe(raw, RATES, upper=True)["reason"] == "unbound-cta-buffer-drain"


def test_ssa_consumer_cannot_start_before_whole_load_completes():
    raw = arm(5., [5., 7.])
    graph_nodes = raw["service_graph"]["tasks"]
    graph_nodes[2]["dependencies"] = [1]
    assert service.observe(raw, RATES, upper=True)["reason"] == "inconsistent-scheduled-dependency"
