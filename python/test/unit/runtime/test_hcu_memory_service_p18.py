"""Frozen changed-service bounds cover issue, link contention and exposure."""
from copy import deepcopy

from triton.backends.hcu.layout_opt.models.memory import paired_service as service
from triton.backends.hcu.layout_opt.policy import qualification


RATES = dict(wave_packet_ns=3., device_bytes_per_ns=8., segment_bytes=16, grid_ctas=1, compute_units=80)


def arm(compute, starts, *, linear=False):
    width = len(starts)
    issue = [f"cu0:slot0:wave{i}:memory_issue" for i in range(width)]
    graph = dict(schema="early-service-graph-v2", unit="ns",
                 resources=[dict(id=name, channels=1) for name in ["global_device", *issue]], tasks=[])
    events = []

    def add(label, latency, start, dependencies, demands):
        i = len(events)
        graph["tasks"].append(dict(id=i, label=label, latency_ns=latency, dependencies=dependencies, holds=[],
                                   services=[dict(resource=k, duration_ns=v) for k, v in demands.items()]))
        events.append(dict(id=i, label=label, start_ns=start, duration_ns=latency, finish_ns=start + latency,
                           reservations=[dict(resource=k, channel=0, start_ns=start, end_ns=start + v)
                                         for k, v in demands.items()]))

    add("cta0:w0:0:arith.addi", compute, 0., [], {})
    for wave, start in enumerate(starts):
        add(f"cta0:w{wave}:1:amdg.buffer_load", 5., start, [0], {issue[wave]: 2., "global_device": 2.})
    predicted = max(x["finish_ns"] for x in events)
    domain = dict(reference_bytes_scope="model segments before device-service adjustments", grid_ctas=1,
                  waves_per_cta=width, reference_bytes_are_hardware_transactions=False,
                  hardware_cache_hits_claimed=False, hardware_wait_groups_claimed=False, warnings=[],
                  operations=[dict(operation=1, direction="load", reference_counts_available=True,
                                   wave_packets=width, wave_batches=width, primary_reference_bytes=16 * width,
                                   replica_reference_bytes=0, packet_wait=dict(multi_packet_wave_batches=0))])
    return dict(service_graph=graph, schedule=dict(available=True, makespan_ns=predicted, tasks=events),
                deployment_ineligible_reasons=[service.LINEAR] if linear else [], omitted_pure_work=[],
                service_task_count=len(events), cta_assignments=[dict(cta=0, cu=0, resident_slot=0,
                                                                    begin_task=0, end_task=len(events) - 1)],
                buffer_concurrency=dict(source="rated test fixture", completion_granularity="whole wave batch result",
                                        batches=[dict(direction="load", packets=1, active_ctas_per_cu=1,
                                                      waves_per_cta=width, wave_batches=width)]),
                buffer_service_domain_diagnostics=domain, grid_ctas=1, num_warps=width,
                predicted_kernel_time_ns=predicted)


def compare(reference, candidate):
    return service.compare(service.observe(reference, RATES, upper=False),
                           service.observe(candidate, RATES, upper=True))


def test_more_packets_and_tasks_fit_only_when_path_coverage_is_positive():
    baseline, candidate = arm(40., [40.], linear=True), arm(5., [5., 7.])
    proof = compare(baseline, candidate)
    assert proof["eligible"]
    assert proof["reference"]["wave_packets"] == 1
    assert proof["candidate"]["wave_packets"] == 2
    assert proof["candidate"]["device_link_busy_ns"] == 4.
    assert proof["candidate"]["endpoint_ns"] == 13.
    assert proof["delta_lower_ns"] == 27.
    broken = compare(arm(12., [12.], linear=True), candidate)
    assert broken["reason"] == "nonpositive-changed-service-bound"
    assert broken["delta_lower_ns"] == -1.
    assert not compare(arm(13., [13.], linear=True), candidate)["eligible"]


def test_resource_window_witness_covers_parallel_dependency_paths():
    baseline, candidate = arm(3., [3.], linear=True), arm(5., [5., 7.])
    name = "cu0:scalar_alu"
    baseline["service_graph"]["resources"].append(dict(id=name, channels=1))
    for start in (3., 12.):
        index = len(baseline["service_graph"]["tasks"])
        label = f"cta0:w0:{index + 1}:arith.addi"
        baseline["service_graph"]["tasks"].append(
            dict(id=index, label=label, latency_ns=9., dependencies=[0], holds=[],
                 services=[dict(resource=name, duration_ns=9.)]))
        baseline["schedule"]["tasks"].append(
            dict(id=index, label=label, start_ns=start, finish_ns=start + 9., duration_ns=9.,
                 reservations=[dict(resource=name, channel=0, start_ns=start, end_ns=start + 9.)]))
    baseline["schedule"]["makespan_ns"] = baseline["predicted_kernel_time_ns"] = 21.
    baseline["service_task_count"] = 4
    baseline["cta_assignments"][0]["end_task"] = 3
    result = compare(baseline, candidate)
    assert result["eligible"] and result["delta_lower_ns"] == 8.
    assert result["reference"]["path_ns"] == 12.
    assert result["reference"]["resource_window"] == dict(
        bound_ns=21., resource=name, channels=1, head_ns=3., tail_ns=0., busy_channel_ns=18.)
    baseline["service_graph"]["resources"][-1]["channels"] = 2
    assert not compare(baseline, candidate)["eligible"]


def test_candidate_price_change_requires_a_bounded_return_and_single_packet_wait():
    baseline, candidate = arm(40., [40.], linear=True), arm(5., [5., 7.], linear=True)
    assert compare(baseline, candidate)["reason"] == "unpriced-candidate-service"
    candidate["deployment_ineligible_reasons"].clear()
    candidate["buffer_service_domain_diagnostics"]["operations"][0]["wave_packets"] = 3
    assert compare(baseline, candidate)["reason"] == "unbounded-candidate-packet-wait"
    candidate["buffer_service_domain_diagnostics"]["operations"][0]["wave_packets"] = 2
    candidate["buffer_concurrency"]["batches"].clear()
    assert compare(baseline, candidate)["reason"] == "unbound-candidate-return-endpoint"


def test_only_strict_same_work_knots_can_cover_all_candidate_linear_returns():
    baseline, candidate = arm(40., [40.], linear=True), arm(5., [5., 7.], linear=True)
    knots = candidate.pop("buffer_concurrency")["batches"]
    knots[0].update(method="same-work", pricing_level="strict")
    layer = dict(mode="workload-v1", source="test measured knots", target_candidate_timings_used=False,
                 partial_schedule=False, wave_batches=2, workload_wave_batches=0, batches=knots)
    candidate["global_buffer_linear_pricing"] = layer
    assert compare(baseline, candidate)["eligible"]
    knots[0]["method"] = "active-slots"
    assert compare(baseline, candidate)["reason"] == "unpriced-candidate-service"


def test_missing_link_coverage_and_different_physical_domains_are_not_evidence():
    baseline, candidate = arm(40., [40.]), arm(5., [5., 7.])
    changed = deepcopy(candidate)
    changed["buffer_service_domain_diagnostics"]["operations"][0]["primary_reference_bytes"] += 16
    assert compare(baseline, changed)["reason"] == "unreconciled-packet-or-segment-coverage"
    changed = deepcopy(candidate)
    changed["service_graph"]["resources"][0]["channels"] = 2
    assert compare(baseline, changed)["reason"] == "unmatched-device-link-domain"
    changed = deepcopy(candidate)
    changed["cta_assignments"][0]["resident_slot"] = 1
    assert compare(baseline, changed)["reason"] == "unmatched-cta-contention-domain"


def test_reference_can_drop_replicas_but_candidate_must_price_them():
    baseline, candidate = arm(40., [40.]), arm(5., [5., 7.])
    baseline["service_graph"]["resources"].append(dict(id="replicated_read_cache", channels=1))
    baseline["service_graph"]["tasks"][1]["services"][1]["resource"] = "replicated_read_cache"
    baseline["schedule"]["tasks"][1]["reservations"][1]["resource"] = "replicated_read_cache"
    baseline["replica_cache_effective_bytes"] = 16
    baseline["buffer_service_domain_diagnostics"]["operations"][0].update(
        primary_reference_bytes=0, replica_reference_bytes=16)
    result = compare(baseline, candidate)
    assert result["eligible"]
    assert result["reference"]["replica_reference_bytes"] == 16
    assert compare(candidate, baseline)["reason"] == "unbounded-replica-service"


def test_register_forwarding_proof_does_not_cover_unknown_matrix_movement():
    baseline, candidate = arm(40., [40.]), arm(5., [5., 7.])
    candidate["deployment_ineligible_reasons"] = ["layout-region-pricing-unvalidated"]
    candidate["layout_region_pricing"] = dict(target_candidate_timings_used=False, shared_plan_recovered=False,
                                              register_forwarding=[dict(new_scratch_bytes=0,
                                                                        cross_lane_or_wave_work=False)])
    assert compare(baseline, candidate)["eligible"]
    candidate["layout_region_pricing"]["matrix_operand_regions"] = [dict(operation=2)]
    assert compare(baseline, candidate)["reason"] == "unpriced-candidate-service"


def test_task_packet_growth_or_changed_memory_hash_triggers_recheck():
    def point(tasks=20, packets=5, sha="a"):
        return dict(service_tasks=tasks, service_receipt=dict(memory=dict(proof_sha256=sha),
                    buffer_domain=dict(counts=dict(wave_packets=packets))))

    assert not qualification.changed_service(point(), point(tasks=19, packets=4))
    assert qualification.changed_service(point(), point(sha="b"))
    assert qualification.changed_service(point(), point(packets=6))
    assert qualification.changed_service(point(), point(tasks=21))


def test_qualification_reuses_bound_pair_and_rejects_stale_or_nonpositive_proof():
    old, new = arm(40., [40.], linear=True), arm(5., [5., 7.])

    def row(raw, key):
        width, trial = key
        tasks, price = raw["service_task_count"], raw["predicted_kernel_time_ns"]
        stem = f"normal-{width}-{trial}"
        point = dict(profile_sha256="p", service_tasks=tasks, predicted_ns=price,
                     critical_path_ns=price, resource_demand_ns=2.,
                     partition_placement=dict(grid_ctas=1))
        point["service_receipt"] = dict(schema="layout-service-receipt-v1", status="scheduled",
                                        time_unit="ns", input_sha256=stem, context_sha256="ctx",
                                        profile_sha256="p", scheduled_tasks=tasks,
                                        memory=dict(partial=False, proof_sha256=f"price-{width}"),
                                        buffer_domain=dict(proof_sha256=f"packet-{width}", counts=dict(
                                            primary_bytes=16 * width, replica_bytes=0,
                                            wave_packets=width, wave_batches=width)))
        return dict(num_warps=width, trial=trial, materialized_input_sha256=f"{stem}-materialized",
                    physical_input_sha256=stem, normal_ttgir_sha256=f"{stem}-ABI", scenarios=[point])

    base, candidate = row(old, (1, 0)), row(new, (2, 3))
    before, after = base["scenarios"][0], candidate["scenarios"][0]
    before["deployment_ineligible_reasons"] = [service.LINEAR]
    binding = dict(normal_sha256=candidate["physical_input_sha256"],
                   normal_with_abi_sha256=candidate["normal_ttgir_sha256"],
                   reference=dict(normal_sha256=base["physical_input_sha256"],
                                  normal_with_abi_sha256=base["normal_ttgir_sha256"]))
    candidate["ordinary_event_binding"] = binding
    ratio = before["predicted_ns"] / after["predicted_ns"]
    item = dict(num_warps=2, trial=3, source=qualification.EVENT, admitted=True, comparable=True,
                ordinary_event_binding=binding, materialized_input_sha256=candidate["materialized_input_sha256"],
                conservative_speedup=ratio, scenario_speedups={"p": ratio})
    report = dict(frozen_logical_lineage=dict(layout_only=True, fixed_program_sha256="program"),
                  fixed_program_sha256="program", unified_profiles=["p"],
                  unified_baseline=base, unified_rows=[base, candidate], unified_event_evidence=[item])
    assert qualification.corroborate(report, base, candidate, item, item)["reason"] == "larger-buffer-work"
    proof = compare(old, new)
    qualification.collect_changed_services(report, lambda *_: proof)
    checked = qualification.corroborate(report, base, candidate, item, item)
    assert checked["eligible"] and checked["minimum_changed_service_ratio"] == 40. / 13.
    after["service_receipt"]["buffer_domain"]["proof_sha256"] = "substituted-memory"
    assert not qualification.corroborate(report, base, candidate, item, item)["eligible"]
    after["service_receipt"]["buffer_domain"]["proof_sha256"] = "packet-2"
    proof["delta_lower_ns"] = 0.
    assert not qualification.corroborate(report, base, candidate, item, item)["eligible"]
    # A fully covered calendar keeps its existing eligibility, even when
    # the task and packet counts rise and a diagnostic proof fails.
    before["deployment_ineligible_reasons"].clear()
    assert qualification.corroborate(report, base, candidate, item, item)["eligible"]
