"""Fixed-grid ownership and residency checks for a reconciled Normal trace."""

from collections import Counter, defaultdict
from math import fsum, isfinite
import json
import re

from ...core.identity import digest
from ...core.physical import LDS_CAPACITY_SCHEMA


SCHEMA = "resident-service-domain-v1"
_CU = re.compile(r"cu(\d+):")
_SLOT = re.compile(r"slot(\d+):wave(\d+):")
_EXCHANGE = re.compile(r"cta(\d+):convert(\d+):(?:w(\d+):)?round(\d+):(lds_write|lds_read|release|reuse)\Z")


def _positive(value):
    return type(value) is int and value > 0


def _time(value):
    return type(value) in (float, int) and isfinite(value) and value >= 0


def _lds_allocation(raw):
    receipt = raw.get("normal_lds_capacity") or {}
    binding = raw.get("ordinary_event_binding") or {}
    size = receipt.get("allocated_bytes")
    config = receipt.get("allocation_config")
    if (receipt.get("schema") != LDS_CAPACITY_SCHEMA or receipt.get("available") is not True
            or type(size) is not int or size < 0 or not config or not raw.get("input_sha256")
            or binding.get("normal_sha256") != raw["input_sha256"]
            or not binding.get("normal_with_abi_sha256")
            or any(receipt.get(key) != binding[key] for key in ("normal_sha256", "normal_with_abi_sha256"))
            or receipt.get("allocation_config_sha256") != digest(json.dumps(
                config, sort_keys=True, separators=(",", ":")))):
        return None
    return size


def _capacity(raw, rates, width):
    native = raw.get("capacity") or {}
    scenario = (native.get("scenarios") or {}).get("unpacked:current_attributes") or native
    nominal = scenario.get("resident_ctas_per_cu") if scenario.get("available") is True else None
    allocated = _lds_allocation(raw)
    lds_cu = rates.get("shared_bytes_per_cu")
    max_waves, max_ctas = rates.get("max_waves_per_cu"), rates.get("max_ctas_per_cu")
    caps = {}
    if _positive(max_ctas):
        caps["architectural_cta_limit"] = max_ctas
    if _positive(max_waves):
        caps["architectural_wave_limit"] = max_waves // width
    if allocated is not None and allocated > 0 and _positive(lds_cu):
        # Rounding the allocation up could only tighten this upper limit.
        caps["verified_normal_lds_allocation"] = lds_cu // allocated
    return dict(nominal_resident_ctas_per_cu=nominal,
                physical_slot_upper=min(caps.values()) if caps else None,
                upper_limit_by_resource=caps, allocated_lds_bytes_per_cta=allocated)


def _cta_lifetime(nodes, cta, begin, end, previous):
    admission, completion = nodes[begin], nodes[end]
    if (admission["label"] != f"cta{cta}:admit" or completion["label"] != f"cta{cta}:complete"
            or tuple(admission["dependencies"]) != (() if previous is None else (previous,))
            or admission.get("issue_dependencies") or admission["latency_ns"] != 0
            or admission["services"] or admission["holds"] or begin == end):
        raise ValueError("unbound-cta-admission-or-turnover")
    # Traverse only completion edges. An issue release does not drain work.
    required = {end}
    for i in range(end, begin, -1):
        node = nodes[i]
        finished, issued = node["dependencies"], node.get("issue_dependencies", ())
        if (not (finished or issued) or any(type(parent) is not int or not begin <= parent < i
                                            for parent in (*finished, *issued))):
            raise ValueError("unbound-cta-lifetime-dependency")
        if i in required:
            required.update(finished)
        elif node["latency_ns"] or node["services"] or node["holds"]:
            raise ValueError("unbound-cta-completion-before-slot-reuse")


def _assignment_domain(raw, grid, cus, width, nominal):
    graph = raw["service_graph"]
    nodes, assignments = graph["tasks"], raw["cta_assignments"]
    if not nodes or len(nodes) != raw.get("service_task_count") or len(assignments) != grid:
        raise ValueError("incomplete-task-inventory")
    channels = {row["id"]: row["channels"] for row in graph["resources"]}
    if (len(channels) != len(graph["resources"]) or channels.get("global_device") != 1
            or any(not _positive(count) for count in channels.values())):
        raise ValueError("unmatched-device-link-domain")
    local_work, device_work, predecessors = defaultdict(list), [], {}
    slot_ends = {}
    next_task = 0
    for cta, assignment in enumerate(assignments):
        begin, end = assignment["begin_task"], assignment["end_task"]
        cu, slot = assignment["cu"], assignment["resident_slot"]
        if (any(type(item) is not int for item in (begin, end, cu, slot, assignment.get("cta")))
                or assignment["cta"] != cta or cu != cta % cus or slot != (cta // cus) % nominal
                or begin != next_task or not begin <= end < len(nodes)):
            raise ValueError("unmatched-cta-contention-domain")
        previous = slot_ends.get((cu, slot))
        if previous is not None:
            predecessors[begin] = (previous,)
        slot_ends[cu, slot] = end
        next_task = end + 1
        if grid > cus:
            _cta_lifetime(nodes, cta, begin, end, previous)
        for node in nodes[begin:end + 1]:
            for name in (*node["holds"], *(item["resource"] for item in node["services"])):
                if name not in channels:
                    raise ValueError("unbound-shared-resource-owner")
                if local := _CU.match(name):
                    wave = _SLOT.match(name, local.end())
                    if (int(local[1]) != cu or name.startswith("slot", local.end()) and (
                            not wave or int(wave[1]) != slot or int(wave[2]) >= width)):
                        raise ValueError("cross-cta-local-resource-owner")
                elif name not in ("global_device", "replicated_read_cache"):
                    raise ValueError("unbound-shared-resource-owner")
            for request in node["services"]:
                name, duration = request["resource"], request["duration_ns"]
                if not _time(duration):
                    raise ValueError("invalid-resident-service-demand")
                if name == "global_device":
                    device_work.append(duration)
                elif duration and (local := _CU.match(name)) and not _SLOT.match(name, local.end()):
                    service = name[local.end():]
                    if service == "shared" and channels[name] != 1:
                        raise ValueError("unbound-cu-lds-service-channel")
                    local_work[cu, service].append(duration)
    if next_task != len(nodes):
        raise ValueError("incomplete-task-inventory")
    peak_by_resource = {}
    for (_, service), costs in local_work.items():
        peak_by_resource[service] = max(fsum(costs), peak_by_resource.get(service, 0.0))
    return predecessors, dict(nominal_device_link_busy_ns=fsum(device_work),
                              nominal_peak_cu_service_request_ns=peak_by_resource,
                              nominal_peak_cu_lds_busy_ns=peak_by_resource.get("shared", 0.0),
                              nominal_cus_with_lds_service=sum(service == "shared" for _, service in local_work))


def _tail(grid, cus, slots):
    full_rounds, tail = divmod(grid, cus * slots)
    extra_slots, extra_cus = divmod(tail, cus)
    return dict(full_resident_rounds=full_rounds, tail_ctas=tail,
                tail_active_cus=min(tail, cus), tail_full_slot_layers=extra_slots,
                tail_partial_layer_cus=extra_cus, resident_slots_per_cu=slots)


def _phase_follows(nodes, task, dependency):
    parents = nodes[task]["dependencies"]
    # Padded layouts can insert address calculation before an LDS phase.
    return dependency in parents or any(
        nodes[parent]["label"].endswith(":padding_address") and dependency in nodes[parent]["dependencies"]
        for parent in parents)


def _exchange_paths(sites, phases, nodes, width):
    covered = set()
    geometry_ok, sync_ok = True, True
    observed = {(cta, op) for cta, op, _, _, _ in phases if op in sites}
    visits_by_site = Counter()
    for cta, op in observed:
        site = sites[op]
        visits = len(phases.get((cta, op, 0, "lds_write", 0), ()))
        visits_by_site[op] += visits
        prior_reads = [()] * visits
        geometry_ok &= visits > 0
        for repetition in range(site["repetitions"]):
            def ids(phase, wave=None):
                key = cta, op, repetition, phase, wave
                covered.add(key)
                return phases.get(key, ())

            writes = [ids("lds_write", wave) for wave in range(width)]
            reads = [ids("lds_read", wave) for wave in range(width)]
            cta_sync = site["scope"] == "cta"
            release = ids("release") if cta_sync else ()
            reuse = ids("reuse") if cta_sync and repetition else ()
            if (any(len(tasks) != visits for tasks in (*writes, *reads))
                    or cta_sync and (len(release) != visits or repetition and len(reuse) != visits)):
                geometry_ok = False
                continue
            for visit in range(visits):
                write_ids = [wave[visit] for wave in writes]
                read_ids = [wave[visit] for wave in reads]
                if cta_sync:
                    sync_ok &= set(write_ids) <= set(nodes[release[visit]]["dependencies"])
                    sync_ok &= all(_phase_follows(nodes, read, release[visit]) for read in read_ids)
                    if repetition:
                        sync_ok &= set(prior_reads[visit]) <= set(nodes[reuse[visit]]["dependencies"])
                        sync_ok &= all(_phase_follows(nodes, write, reuse[visit]) for write in write_ids)
                else:
                    sync_ok &= all(_phase_follows(nodes, read, write) for read, write in zip(read_ids, write_ids))
                    if repetition and prior_reads[visit]:
                        sync_ok &= all(_phase_follows(nodes, write, read)
                                       for write, read in zip(write_ids, prior_reads[visit]))
                prior_reads[visit] = read_ids
    geometry_ok &= set(sites) == visits_by_site.keys() and phases.keys() <= covered
    return geometry_ok, sync_ok, visits_by_site


def _exchange(raw, width, allocated):
    layout = raw.get("layout_exchange") or {}
    sensitivity = raw.get("layout_exchange_capacity_accounting") or {}
    sites = {}
    for row in layout.get("operations", ()):
        if not any(key in row for key in ("read", "write", "scratch_bytes", "cta_barriers")):
            continue
        op = row.get("operation")
        repetitions, scratch = row.get("repetitions"), row.get("scratch_bytes")
        scope, barriers = row.get("scope"), row.get("cta_barriers")
        if (type(op) is not int or op < 0 or op in sites or not _positive(repetitions) or not _positive(scratch)
                or scope not in ("wave", "cta") or type(barriers) is not int
                or barriers != (2 * repetitions - 1 if scope == "cta" else 0)):
            raise ValueError("unbound-layout-exchange-geometry")
        site = dict(operation=op, route=row.get("route"), repetitions=repetitions, scope=scope,
                    scratch_bytes=scratch, cta_barriers_per_visit=barriers,
                    fits_verified_lds=None if allocated is None else scratch <= allocated)
        for side in ("read", "write"):
            phase = row.get(side) or {}
            if any(not _positive(phase.get(k)) for k in ("lane_bytes", "groups_per_wave", "bank_rounds")):
                raise ValueError("unbound-layout-exchange-bank-geometry")
            site[side] = dict(lane_bytes=phase["lane_bytes"], groups_per_wave=phase["groups_per_wave"],
                              logical_bank_rounds=phase["bank_rounds"],
                              groups_per_cta_visit=width * repetitions * phase["groups_per_wave"])
        sites[op] = site
    graph = raw.get("service_graph") or {}
    nodes = graph.get("tasks") or ()
    assignments = raw.get("cta_assignments") or ()
    phase_tasks = Counter()
    phases = defaultdict(list)
    wrong_owner = False
    for index, node in enumerate(nodes):
        if match := _EXCHANGE.fullmatch(node["label"]):
            cta, operation, wave, repetition, phase = match.groups()
            cta = int(cta)
            if (cta >= len(assignments) or assignments[cta]["cta"] != cta or node["id"] != index
                    or not assignments[cta]["begin_task"] <= index <= assignments[cta]["end_task"]):
                wrong_owner = True
                continue
            key = cta, int(operation), int(repetition), phase, None if wave is None else int(wave)
            phases[key].append(index)
            phase_tasks[phase] += 1
    blockers = []
    if wrong_owner:
        blockers.append("unbound-layout-exchange-phase-owner")
    if any(site["fits_verified_lds"] is not True for site in sites.values()):
        blockers.append("layout-exchange-scratch-allocation-unverified")
    if sites:
        geometry_ok, sync_ok, visits = _exchange_paths(sites, phases, nodes, width)
        coverage = raw.get("semantic_coverage")
        by_route = Counter()
        for op, site in sites.items():
            site["trace_cta_visits"] = visits[op]
            by_route[site["route"]] += visits[op]
        if not geometry_ok:
            blockers.append("incomplete-layout-exchange-phase-inventory")
        if coverage is not None and any(coverage.get(f"ttg.convert_layout|{route}") != count
                                        for route, count in by_route.items()):
            blockers.append("unreconciled-layout-exchange-visit-count")
        if not sync_ok:
            blockers.append("unbound-layout-exchange-barrier-dependencies")
    if sites or phases or sensitivity.get("geometries"):
        blockers.append("unpriced-cu-lds-bank-and-barrier-service")
    return dict(sites=list(sites.values()), trace_phase_tasks=dict(phase_tasks),
                sensitivity_policy=sensitivity.get("policy"), hardware_capacity_bound=False,
                eligible=not blockers, uncovered=blockers)


def preflight(raw, rates):
    """Reject unbounded sharing before asking native code for a large graph."""
    grid, cus, width = rates["grid_ctas"], rates["compute_units"], raw["num_warps"]
    if grid <= cus:
        return None
    cap = _capacity(raw, rates, width)
    limit = cap["physical_slot_upper"]
    if limit == 1:
        return None
    reason = ("missing-physical-resident-slot-limit" if limit is None else
              "no-feasible-resident-slot" if limit < 1 else "unbounded-multiple-resident-cta-contention")
    return dict(schema=SCHEMA, eligible=False, reason=reason, grid_ctas=grid, compute_units=cus,
                waves_per_cta=width, capacity=cap, target_ctas_per_cu=[grid // cus, (grid + cus - 1) // cus],
                possible_rounds=[_tail(grid, cus, slots) for slots in range(
                    1, min(limit or 0, (grid + cus - 1) // cus) + 1)],
                conditional_model_only=True, hardware_placement_claimed=False)


def inspect(raw, rates):
    """Bind explicit CTA coverage, conservative slot limits, and scratch phases.

    CU assignments remain those of the frozen calendar. Matching return
    tariffs and complete changed work are checked by the caller.
    """
    info = dict(schema=SCHEMA, eligible=False, reason=None, predecessors={},
                conditional_model_only=True, hardware_placement_claimed=False)
    try:
        grid, cus, width = raw["grid_ctas"], rates["compute_units"], raw["num_warps"]
        if any(not _positive(n) for n in (grid, cus, width)) or grid != rates["grid_ctas"]:
            raise ValueError("unmatched-cta-contention-domain")
        info.update(grid_ctas=grid, compute_units=cus, waves_per_cta=width,
                    target_ctas_per_cu=[grid // cus, (grid + cus - 1) // cus])
        cap = _capacity(raw, rates, width)
        info["capacity"] = cap
        info["exchange"] = _exchange(raw, width, cap["allocated_lds_bytes_per_cta"])
        nominal = 1 if grid <= cus else cap["nominal_resident_ctas_per_cu"]
        if _positive(nominal):
            info["nominal_rounds"] = _tail(grid, cus, nominal)
        if raw.get("repeated_grid") or raw.get("exact_cta_graph_reuse"):
            raise ValueError("unexpanded-resident-grid-trace")
        if not _positive(nominal):
            raise ValueError("missing-native-resident-slot-count")
        predecessors, workload = _assignment_domain(raw, grid, cus, width, nominal)
        info.update(workload)
        if grid > cus:
            if cap["physical_slot_upper"] is None:
                raise ValueError("missing-physical-resident-slot-limit")
            if cap["physical_slot_upper"] <= 0 or nominal > cap["physical_slot_upper"]:
                raise ValueError("native-residency-exceeds-physical-slot-limit")
            if cap["physical_slot_upper"] != 1:
                raise ValueError("unbounded-multiple-resident-cta-contention")
            if workload["nominal_cus_with_lds_service"] or not info["exchange"]["eligible"]:
                raise ValueError("unpriced-resident-cu-lds-and-barrier-service")
        return info | dict(eligible=True, active_ctas_per_cu=1, predecessors=predecessors)
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as error:
        return info | dict(reason=str(error).strip("'") or type(error).__name__)
