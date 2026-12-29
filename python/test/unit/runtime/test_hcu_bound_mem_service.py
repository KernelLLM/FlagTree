"""Normal memory bounds require a complete, physically matched quote."""

from copy import deepcopy

from test_hcu_memory_service_p18 import arm, compare, service


def packet_count(item, count):
    batches = item["wave_batches"]
    item["wave_packets"] = batches * count
    item["packet_wait"] = dict(
        packets_per_wave_batch_min=count, packets_per_wave_batch_max=count,
        multi_packet_wave_batches=batches if count > 1 else 0,
        whole_result_wave_batches=batches, uniform_packet_progress_wave_batches=0)


def layer(raw, entries):
    """Attach the native receipt format, including strict/workload counts."""
    raw["deployment_ineligible_reasons"] = [service.LINEAR]
    raw.pop("buffer_concurrency", None)
    work = raw["buffer_service_domain_diagnostics"]
    quotes = []
    for item, (count, strict) in zip(work["operations"], entries, strict=True):
        packet_count(item, count)
        quotes.append(dict(
            direction=item["direction"], packets=count, wave_batches=item["wave_batches"],
            waves_per_cta=raw["num_warps"], active_ctas_per_cu=1,
            pricing_level="strict" if strict else "workload",
            method="same-work" if strict else "workload-boundary"))
    workload = sum(item["wave_batches"] for item in quotes if item["pricing_level"] == "workload")
    work["warnings"] = ["unvalidated-workload-geometry-prices"] if workload else []
    raw["global_buffer_linear_pricing"] = dict(
        source="independent calibration fixture", mode="workload-v1", target_candidate_timings_used=False,
        partial_schedule=False, wave_batches=sum(item["wave_batches"] for item in quotes),
        workload_wave_batches=workload, batches=quotes)


def test_exact_whole_result_batch_serializes_multipacket_issue_and_link():
    reference = arm(40., [40.], linear=True)
    for packets, completion in [(2, 18.), (3, 21.)]:
        candidate = arm(5., [5., 7.])
        layer(candidate, [(packets, True)])
        result = compare(reference, candidate)
        assert result["eligible"]
        assert result["candidate"]["wave_packets"] == 2 * packets
        assert result["candidate"]["wave_batches"] == 2
        assert result["candidate"]["endpoint_ns"] == completion
        assert result["delta_lower_ns"] == 40. - completion
        assert set(result["covered_limits"]) == {service.LINEAR, service._WAIT_GROUPS}


def test_workload_estimate_reports_break_even_without_authorizing_a_candidate():
    reference = arm(40., [40.], linear=True)
    candidate = arm(5., [5., 7.])
    for packets in (1, 2, 4):
        layer(candidate, [(packets, False)])
        result = compare(reference, candidate)
        assert result["eligible"] is False
        assert result["covered_limits"] == []
        assert result["candidate"]["open_batch_tasks"] == {"load": 2}
        assert result["break_even"] == dict(known_service_allowance_ns=31., open_tasks=2,
                                            max_budget_steps_on_path=1,
                                            sufficient_budget_per_open_task_ns=31.,
                                            requires_strictly_smaller_bound=True)
        other = compare(arm(8., [8.], linear=True), candidate)
        assert not other["eligible"]
        assert other["break_even"]["sufficient_budget_per_open_task_ns"] == 0.


def test_break_even_counts_open_returns_on_a_serial_dependency_path():
    reference, candidate = arm(40., [40.]), arm(5., [5., 10.])
    layer(candidate, [(1, False)])
    candidate["service_graph"]["tasks"][2]["dependencies"] = [1]
    result = compare(reference, candidate)
    budget = result["break_even"]
    assert not result["eligible"]
    assert budget["max_budget_steps_on_path"] == 2
    assert budget["sufficient_budget_per_open_task_ns"] == 18.


def test_workload_price_only_opens_its_own_reconciled_packet_class():
    candidate = arm(5., [5., 7.])
    operations = candidate["buffer_service_domain_diagnostics"]["operations"]
    operations[0].update(wave_batches=1, primary_reference_bytes=16)
    operations.append(dict(operations[0], operation=2))
    for group in (candidate["service_graph"], candidate["schedule"]):
        label = group["tasks"][2]["label"]
        group["tasks"][2]["label"] = label.replace(":1:", ":2:")
    # Keep the same logical operation sites in the reference.
    reference = deepcopy(candidate)
    reference["schedule"]["makespan_ns"] = reference["predicted_kernel_time_ns"] = 47.
    reference["service_graph"]["tasks"][0]["latency_ns"] = 40.
    reference["schedule"]["tasks"][0].update(duration_ns=40., finish_ns=40.)
    for start, event in zip((40., 42.), reference["schedule"]["tasks"][1:], strict=True):
        event.update(start_ns=start, finish_ns=start + 5.)
        for reservation in event["reservations"]:
            reservation.update(start_ns=start, end_ns=start + 2.)
    layer(reference, [(1, False), (1, False)])
    layer(candidate, [(1, True), (2, False)])
    result = compare(reference, candidate)
    assert not result["eligible"]
    assert result["break_even"]["open_tasks"] == 1
    assert result["candidate"]["open_batch_tasks"] == {"load": 1}
    assert result["reference"]["resource_window"]["resource"] == "global_device"


def test_split_packets_and_mismatched_batch_count_do_not_bind_whole_return():
    reference, candidate = arm(40., [40.]), arm(5., [5., 7.])
    layer(candidate, [(2, True)])
    split = deepcopy(candidate)
    for group in (split["service_graph"], split["schedule"]):
        group["tasks"][1]["label"] += ":buffer_packet0"
    assert compare(reference, split)["reason"] == "unbound-whole-packet-batch"
    changed = deepcopy(candidate)
    changed["global_buffer_linear_pricing"]["batches"][0]["packets"] = 3
    assert compare(reference, changed)["reason"] == "unpriced-candidate-service"
    changed = deepcopy(candidate)
    wait = changed["buffer_service_domain_diagnostics"]["operations"][0]["packet_wait"]
    wait["whole_result_wave_batches"] = 0
    assert compare(reference, changed)["reason"] == "unpriced-candidate-service"


def test_extra_workload_quote_cannot_hide_behind_the_strict_batch_count():
    reference, candidate = arm(40., [40.]), arm(5., [5., 7.])
    layer(candidate, [(2, True)])
    prices = candidate["global_buffer_linear_pricing"]
    prices["batches"].append(dict(prices["batches"][0], packets=3, pricing_level="workload",
                                  method="workload-boundary"))
    prices.update(wave_batches=4, workload_wave_batches=2)
    result = compare(reference, candidate)
    assert not result["eligible"]
    assert result["break_even"]["open_tasks"] == 2
