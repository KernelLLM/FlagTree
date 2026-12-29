"""Synthetic CTA, slot and LDS exchange receipts for the paired calendar."""

from copy import deepcopy

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.physical import LDS_CAPACITY_SCHEMA
from triton.backends.hcu.layout_opt.models.memory import resident_bounds


def _node(index, label, dependencies=(), services=(), latency=0.0):
    return dict(id=index, label=label, dependencies=list(dependencies), holds=[],
                services=[dict(resource=name, duration_ns=duration) for name, duration in services],
                latency_ns=latency)


def _grid(ctas=5, cus=2, width=4, resident=1):
    nodes, assignments, resources = [], [], {"global_device"}
    slots = {}
    for cta in range(ctas):
        cu, slot = cta % cus, (cta // cus) % resident
        index = len(nodes)
        issue = f"cu{cu}:slot{slot}:wave0:memory_issue"
        resources.add(issue)
        dependency = (slots[cu, slot],) if (cu, slot) in slots else ()
        nodes.extend([
            _node(index, f"cta{cta}:admit", dependency),
            _node(index + 1, f"cta{cta}:w0:0:amdg.buffer_load", (index,),
                  ((issue, 1.0), ("global_device", 2.0)), 4.0),
            _node(index + 2, f"cta{cta}:complete", (index + 1,)),
        ])
        assignments.append(dict(cta=cta, cu=cu, resident_slot=slot, begin_task=index, end_task=index + 2))
        slots[cu, slot] = index + 2
    raw = dict(grid_ctas=ctas, num_warps=width, service_task_count=len(nodes), cta_assignments=assignments,
               capacity=dict(available=True, resident_ctas_per_cu=resident),
               service_graph=dict(tasks=nodes, resources=[dict(id=name, channels=1) for name in sorted(resources)]))
    rates = dict(grid_ctas=ctas, compute_units=cus, max_ctas_per_cu=8, max_waves_per_cu=6,
                 shared_bytes_per_cu=65536)
    return raw, rates


def test_single_resident_slot_keeps_cta_turnover_tail_and_one_device_link():
    raw, rates = _grid()
    result = resident_bounds.inspect(raw, rates)
    assert result["eligible"]
    assert result["predecessors"] == {6: (2,), 9: (5,), 12: (8,)}
    assert result["nominal_rounds"]["full_resident_rounds"] == 2
    assert result["nominal_rounds"]["tail_ctas"] == result["nominal_rounds"]["tail_active_cus"] == 1
    assert result["nominal_device_link_busy_ns"] == 10.0
    assert result["capacity"]["physical_slot_upper"] == 1
    assert not result["hardware_placement_claimed"]


def test_nominal_multiple_slot_residency_and_templates_do_not_establish_a_bound():
    raw, rates = _grid(resident=2)
    rates["max_waves_per_cu"] = 16
    result = resident_bounds.inspect(raw, rates)
    assert result["reason"] == "unbounded-multiple-resident-cta-contention"
    assert result["nominal_rounds"]["full_resident_rounds"] == 1
    assert result["nominal_rounds"]["tail_ctas"] == 1
    assert result["nominal_device_link_busy_ns"] == 10.0
    assert not result["eligible"]
    raw["exact_cta_graph_reuse"] = {"resident_slots": 4}
    assert resident_bounds.inspect(raw, rates)["reason"] == "unexpanded-resident-grid-trace"


def test_turnover_must_follow_complete_cta_and_resource_names_must_match_assignment():
    raw, rates = _grid()
    bad_turnover = deepcopy(raw)
    bad_turnover["service_graph"]["tasks"][6]["dependencies"] = [1]
    assert resident_bounds.inspect(bad_turnover, rates)["reason"] == "unbound-cta-admission-or-turnover"
    bad_drain = deepcopy(raw)
    bad_drain["service_graph"]["tasks"][2]["dependencies"] = [0]
    assert resident_bounds.inspect(bad_drain, rates)["reason"] == "unbound-cta-completion-before-slot-reuse"
    bad_local = deepcopy(raw)
    bad_local["service_graph"]["tasks"][4]["services"][0]["resource"] = "cu0:slot0:wave0:memory_issue"
    assert resident_bounds.inspect(bad_local, rates)["reason"] == "cross-cta-local-resource-owner"


def test_only_descriptor_bound_normal_lds_allocation_can_cap_slots():
    raw, rates = _grid()
    rates["max_waves_per_cu"] = 16
    raw["input_sha256"] = "normal"
    raw["ordinary_event_binding"] = dict(normal_sha256="normal", normal_with_abi_sha256="abi")
    raw["normal_lds_capacity"] = dict(schema=LDS_CAPACITY_SCHEMA, available=True, allocated_bytes=32769,
                                      allocation_config={"name": "normal"},
                                      allocation_config_sha256=digest('{"name":"normal"}'),
                                      **raw["ordinary_event_binding"])
    proof = resident_bounds.inspect(raw, rates)
    assert proof["eligible"] and proof["capacity"]["upper_limit_by_resource"]["verified_normal_lds_allocation"] == 1
    raw["normal_lds_capacity"]["normal_with_abi_sha256"] = "other-abi"
    assert resident_bounds.inspect(raw, rates)["reason"] == "unbounded-multiple-resident-cta-contention"


def test_layout_exchange_phase_geometry_and_release_stay_separate_from_cu_capacity():
    raw, rates = _grid(ctas=1, cus=1, width=1)
    graph = raw["service_graph"]
    graph["resources"].append(dict(id="cu0:shared", channels=1))
    nodes = graph["tasks"]
    nodes[2:] = [
        _node(2, "cta0:convert4:w0:round0:lds_write", (1,), (("cu0:shared", 4.0),), 4.0),
        _node(3, "cta0:convert4:round0:release", (2,), latency=3.0),
        _node(4, "cta0:convert4:w0:round0:lds_read", (3,), (("cu0:shared", 6.0),), 6.0),
        _node(5, "cta0:complete", (4,)),
    ]
    raw["service_task_count"] = len(nodes)
    raw["cta_assignments"][0]["end_task"] = 5
    phase = dict(lane_bytes=4, groups_per_wave=2, bank_rounds=3)
    raw["layout_exchange"] = dict(operations=[dict(operation=4, route="lds", repetitions=1, scope="cta",
                                                  scratch_bytes=512, cta_barriers=1, write=phase, read=phase)])
    raw["semantic_coverage"] = {"ttg.convert_layout|lds": 1}
    raw["layout_exchange_capacity_accounting"] = dict(policy="wave-only", geometries=[dict(operation=4)])
    proof = resident_bounds.inspect(raw, rates)
    assert proof["nominal_peak_cu_lds_busy_ns"] == 10.0
    assert proof["nominal_peak_cu_service_request_ns"] == {"shared": 10.0}
    exchange = proof["exchange"]
    assert exchange["trace_phase_tasks"] == {"lds_write": 1, "release": 1, "lds_read": 1}
    assert exchange["sites"][0]["read"]["logical_bank_rounds"] == 3
    assert exchange["sites"][0]["trace_cta_visits"] == 1
    assert exchange["sensitivity_policy"] == "wave-only"
    assert not exchange["eligible"] and not exchange["hardware_capacity_bound"]
    nodes[4]["dependencies"] = [2]
    raw["semantic_coverage"]["ttg.convert_layout|lds"] = 2
    unbound = resident_bounds.inspect(raw, rates)["exchange"]
    assert "unbound-layout-exchange-barrier-dependencies" in unbound["uncovered"]
    assert "unreconciled-layout-exchange-visit-count" in unbound["uncovered"]
