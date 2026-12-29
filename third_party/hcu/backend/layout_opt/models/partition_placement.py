"""Placement scope for the per-CU VALU calendar on gfx936."""


from math import fsum, isclose, isfinite, prod
import re

from ..core.cost import WaveCost, valid_cost
from ..core.identity import event_input_identity
from ..core.profiles import UNIFIED_V2, deployment_limits
from .pointwise_completion import stream_completion


UNRESOLVED = "low-wave-multi-cta-partition-placement-unvalidated"
UNKNOWN = "partition-placement-domain-unknown"
PLACEMENT_BOUNDS = "valu-partition-placement-bounds"
_VALU_RESOURCE = re.compile(r"cu(\d+):partition(\d+):valu\Z")
_CU_RESOURCE = re.compile(r"cu(\d+):")


def placement_scope(width, grid_ctas, compute_units, partitions, demand):
    """A nominal most-loaded partition is not a physical lower bound.

    Equal work per partition is sufficient for a complete four-wave CTA,
    or an isolated CTA per active CU. Hardware placement traces also show
    two occupied partitions where round-robin predicts four for consecutive
    narrow CTAs. Keep the graph and its aggregate physical work in that case.
    """
    fields = dict(waves_per_cta=width, grid_ctas=grid_ctas, compute_units=compute_units, partitions=partitions,
                  partitioned_valu_ns=demand, hard_veto=False)
    if type(demand) in (float, int) and demand == 0:
        return fields | dict(status="no-partitioned-service", gap=None)
    if (any(type(n) is not int or n <= 0 for n in (width, grid_ctas, compute_units, partitions))
            or partitions != 4 or compute_units != 80 or width not in (1, 2, 4, 8, 16)):
        return fields | dict(status="outside-placement-study", gap=UNKNOWN)
    if width % partitions == 0:
        return fields | dict(status="complete-cta-spans-partitions", gap=None)
    if grid_ctas <= compute_units:
        return fields | dict(status="at-most-one-cta-per-active-cu", gap=None)
    return fields | dict(status="multiple-narrow-ctas", gap=UNRESOLVED)


def uncertain_placement(scenario):
    return bool((scenario.get("partition_placement") or {}).get("gap"))


def placement_bounds(raw, point):
    """Bound the fixed-CU service graph under different VALU placements.

    Keep the native CTA-to-CU map, resident-slot dependencies and prices. The
    lower bound uses only the dependency path, other services and conserved
    VALU work. For the upper bound, order requests by their nominal start and
    insert their VALU service intervals as extra delays. This gives a feasible
    calendar even if all VALU requests share a partition. Non-VALU reservations
    keep their original order and separation. CU-local resource names alone
    do not certify the absence of cross-CU dependencies.
    """
    scope = point["partition_placement"]
    calendar = point.get("predicted_ns")
    path = point.get("critical_path_ns")
    partition = raw.get("compute_partitioning") or {}
    if (scope["gap"] not in (None, UNRESOLVED) or scope["hard_veto"]
            or type(scope["grid_ctas"]) is not int or type(scope["compute_units"]) is not int
            or scope["grid_ctas"] <= scope["compute_units"]
            or raw.get("time_unit") != "ns"
            or partition.get("count") != scope["partitions"] or partition.get("pipelines") != ["valu"]
            or not valid_cost(calendar) or not valid_cost(path) or path > calendar
            or not valid_cost(point.get("resource_demand_ns"))):
        return None
    work = [[] for _ in range(scope["compute_units"])]
    other = 0.0
    cu_local = True
    seen = set()
    for item in raw.get("resource_demands", ()):
        key = item.get("resource")
        bound, busy, channels = (item.get(k) for k in ("demand_lower_bound_ns", "busy_channel_ns", "channels"))
        if (not isinstance(key, str) or key in seen or type(channels) is not int or channels < 1
                or any(type(v) not in (float, int) or not isfinite(v) or v < 0 for v in (bound, busy))
                or not isclose(bound, busy / channels, rel_tol=1e-9)):
            return None
        seen.add(key)
        if match := _VALU_RESOURCE.fullmatch(key):
            cu, index = map(int, match.groups())
            if cu >= scope["compute_units"] or index >= scope["partitions"] or channels != 1:
                return None
            work[cu].append(busy)
        else:
            if ":partition" in key:
                return None
            other = max(other, bound)
            if busy:
                match = _CU_RESOURCE.match(key)
                cu_local &= bool(match and int(match.group(1)) < scope["compute_units"])
    largest_cu = max(map(fsum, work))
    total = fsum(fsum(cu) for cu in work)
    nominal_partition = max((cost for cu in work for cost in cu), default=0.0)
    claimed = point.get("valu_partition_demand_ns")
    if (not valid_cost(total) or not valid_cost(claimed)
            or not isclose(nominal_partition, claimed, rel_tol=1e-9)
            or not isclose(max(other, nominal_partition), point["resource_demand_ns"], rel_tol=1e-9)):
        return None
    lower = max(path, other, largest_cu / scope["partitions"])
    # Also bound complete-CTA layouts for a paired quote. Knowing that all
    # partitions are occupied does not fix the placement of unequal waves.
    added = total
    upper = calendar + added
    if not valid_cost(upper) or lower > upper:
        return None
    return dict(method=PLACEMENT_BOUNDS, lower_ns=lower, upper_ns=upper,
                largest_cu_valu_ns=largest_cu, total_valu_ns=total,
                valu_issue_lower_ns=largest_cu / scope["partitions"],
                valu_issue_upper_ns=largest_cu, cu_local=cu_local,
                concentrated_valu_lower_ns=max(path, other, largest_cu),
                independent_cu_upper_ns=calendar + largest_cu,
                complete_pure_work=raw.get("omitted_pure_work") == [],
                added_serial_ns=added, cta_to_cu_map="native-round-robin-fixed")


def serialized_cu_calendar(raw, point):
    """Right-shift the full trace, putting all VALU requests on one channel per CU.

    Result and issue dependencies release as before. Other resources keep
    their original channels and reservation order, including shared resources.
    Remapping the now nonoverlapping VALU requests to any set of partitions
    preserves feasibility for this fixed graph and its unchanged prices.
    """
    graph, schedule, assignments = (raw.get(k) for k in ("service_graph", "schedule", "cta_assignments"))
    if (not graph or not schedule or not assignments or schedule.get("available") is not True
            or graph.get("schema") not in ("early-service-graph-v1", "early-service-graph-v2")
            or graph.get("unit") != "ns" or raw.get("repeated_grid") or raw.get("exact_cta_graph_reuse")):
        return None
    scope = point["partition_placement"]
    grid, cus = scope["grid_ctas"], scope["compute_units"]
    nodes, trace = graph.get("tasks", ()), schedule.get("tasks", ())
    if not nodes or len(nodes) != len(trace) or len(nodes) != point.get("service_tasks") or len(assignments) != grid:
        return None
    owners = []
    for index, assignment in enumerate(assignments):
        begin, end = assignment.get("begin_task"), assignment.get("end_task")
        if (assignment.get("cta") != index or assignment.get("cu") != index % cus
                or begin != len(owners) or type(end) is not int or not begin <= end < len(nodes)):
            return None
        owners.extend([index % cus] * (end - begin + 1))
    if len(owners) != len(nodes):
        return None
    # A release at the same nominal time has an earlier task id. Each
    # positive-length reservation on an unchanged channel starts strictly
    # after its predecessor, so the sweep is a topological order for both.
    finish, release = [None] * len(nodes), [None] * len(nodes)
    channel_end = {}
    resources = {entry["id"]: entry["channels"] for entry in graph["resources"]}
    partitions = {name: int(match.group(1)) for name in resources if (match := _VALU_RESOURCE.fullmatch(name))}
    for event in sorted(trace, key=lambda task: (task["start_ns"], task["id"])):
        index, nominal = event["id"], event["start_ns"]
        if type(index) is not int or not 0 <= index < len(nodes) or finish[index] is not None:
            return None
        node = nodes[index]
        duration = event["duration_ns"]
        issue_delay = node.get("issue_release_delay_ns", 0.)
        if (node["id"] != index or not 0 <= issue_delay <= duration
                or not isclose(event["finish_ns"], nominal + duration, rel_tol=1e-9)):
            return None
        start = nominal
        for kind, ends in (("dependencies", finish), ("issue_dependencies", release)):
            for dependency in node.get(kind, ()):
                if type(dependency) is not int or not 0 <= dependency < index or ends[dependency] is None:
                    return None
                start = max(start, ends[dependency])
        demands = {s["resource"]: s["duration_ns"] for s in node["services"]}
        demands.update((hold, duration) for hold in node["holds"])
        occupied = []
        seen = set()
        for reservation in event["reservations"]:
            name, channel = reservation["resource"], reservation["channel"]
            demand = demands.pop(name, None)
            if (demand is None or not 0 <= demand <= duration or type(channel) is not int
                    or not 0 <= channel < resources.get(name, 0)
                    or reservation["start_ns"] != nominal
                    or not isclose(reservation["end_ns"], nominal + demand, rel_tol=1e-9)):
                return None
            if demand == 0:
                continue
            if name in partitions:
                if partitions[name] != owners[index] or resources[name] != 1:
                    return None
                key = (None, owners[index])
            else:
                key = name, channel
            if key in seen:
                return None
            seen.add(key)
            start = max(start, channel_end.get(key, 0.))
            occupied.append((key, demand))
        if demands:
            return None
        for key, demand in occupied:
            channel_end[key] = start + demand
        finish[index], release[index] = start + duration, start + issue_delay
    # Keep a separately priced launch/turnover floor when it dominates.
    upper = max(point["predicted_ns"], max(finish))
    return upper if valid_cost(upper) else None


def placement_comparison(reference, candidate, evaluator, admission, *, diagnostics, upper_endpoint=None):
    """Use the weakest pair of endpoints across the same frozen profiles."""
    if (getattr(evaluator, "policy", None) != UNIFIED_V2
            or not evaluator.has_partition_issue_bounds or not evaluator.grid):
        return None
    profiles = [p[1] for p in getattr(evaluator, "profiles", ())]
    grid = prod(evaluator.grid)
    rows = reference, candidate
    if (not profiles or len(set(profiles)) != len(profiles) or not getattr(evaluator, "context_sha", None)
            or any(len(row["scenarios"]) != len(profiles) or row.get("failure")
                   or row.get("ordinary_event_identity_conflict")
                   or not row.get("materialized_input_sha256")
                   or not all((row.get("ordinary_event_binding") or {}).get(k)
                              for k in ("normal_sha256", "normal_with_abi_sha256")) for row in rows)
            or not any(uncertain_placement(p) for row in rows for p in row["scenarios"])):
        return None
    costs = []
    limitations = set()
    bounds = []
    for row, endpoint in zip(rows, ("lower_ns", "upper_ns"), strict=True):
        prices = []
        quotes = []
        for profile, point in zip(profiles, row["scenarios"], strict=True):
            scope = point.get("partition_placement") or {}
            quote = scope.get("bounds") or {}
            receipt = point.get("service_receipt") or {}
            if (scope.get("hard_veto") is not False or scope.get("gap") not in (None, UNRESOLVED)
                    or scope.get("grid_ctas") != grid or scope.get("waves_per_cta") != row["num_warps"]
                    or quote.get("method") != PLACEMENT_BOUNDS or not valid_cost(quote.get(endpoint))
                    or point.get("profile_sha256") != profile or receipt.get("profile_sha256") != profile
                    or receipt.get("context_sha256") != evaluator.context_sha
                    or receipt.get("input_sha256") != event_input_identity(row)
                    or receipt.get("status") != "scheduled" or point.get("failure")
                    or "calendar_demand_pruned" in point):
                return None
            if quote.get("complete_pure_work") is not True:
                limitations.add("unverified-pure-work")
            limitations.update(deployment_limits(point))
            limitations.update((receipt.get("buffer_domain") or {}).get("warnings") or ())
            memory = receipt.get("memory") or {}
            if memory.get("partial") is not False or memory.get("mode") != "workload-v1" or memory.get("wave_batches"):
                limitations.add("incomplete-memory-work")
            if (receipt.get("exchange") or {}).get("geometries") != 0:
                limitations.add("unverified-partition-independent-exchange")
            prices.append((profile, quote[endpoint]))
            quotes.append(quote)
        costs.append(WaveCost(PLACEMENT_BOUNDS, tuple(prices)))
        bounds.append(quotes)
    weakest = min(before / after for (_, before), (_, after) in
                  zip(costs[0].scenarios_ns, costs[1].scenarios_ns, strict=True))
    audit = dict(scope=PLACEMENT_BOUNDS, grid_ctas=grid, legacy_weakest=weakest, whole_kernel_time=False)
    pairs = tuple(zip(*bounds, strict=True))
    if all(valid_cost(q.get("independent_cu_upper_ns")) for pair in pairs for q in pair):
        # The shortcut is conditional on isolation of the complete CU graphs.
        # Shared reservations and cross-CU edges can propagate local delays.
        speedups = [(ref["lower_ns"] / alt["independent_cu_upper_ns"],
                     ref["independent_cu_upper_ns"] / alt["lower_ns"]) for ref, alt in pairs]
        lo, hi = min(s[0] for s in speedups), max(s[1] for s in speedups)
        direction = "candidate-faster" if lo > 1 else "reference-faster" if hi < 1 else "overlap"
        audit["independent_cu"] = dict(lower_speedup=lo, upper_speedup=hi, direction=direction,
                                       shared_service=any(not q["cu_local"] for pair in pairs for q in pair),
                                       cross_cu_edges_checked=False, diagnostic_only=True)
    if (upper_endpoint is not None and not limitations and not admission.qualifies_speedup(weakest)
            and all(valid_cost(alt.get("concentrated_valu_lower_ns")) and
                    admission.qualifies_speedup(ref["lower_ns"] / alt["concentrated_valu_lower_ns"])
                    for ref, alt in pairs)):
        prices = []
        endpoints = []
        for profile, point, (ref, alt) in zip(profiles, candidate["scenarios"], pairs, strict=True):
            upper = alt["upper_ns"]
            if not admission.qualifies_speedup(ref["lower_ns"] / upper):
                verified = upper_endpoint(candidate, point)
                floor = alt["concentrated_valu_lower_ns"]
                if (valid_cost(verified) and verified < upper and
                        (verified >= floor or isclose(verified, floor, rel_tol=1e-9))):
                    upper = max(verified, floor)
                    endpoints.append(dict(profile_sha256=profile, upper_ns=upper))
            if not admission.qualifies_speedup(ref["lower_ns"] / upper):
                # The fixed admission rule needs every profile. Leave the
                # original paired endpoints when replay cannot prove that.
                break
            prices.append((profile, upper))
        audit["serialized_cu_calendar"] = dict(endpoints=endpoints, qualified=len(prices) == len(profiles))
        if audit["serialized_cu_calendar"]["qualified"]:
            costs[1] = WaveCost(PLACEMENT_BOUNDS, tuple(prices))
            weakest = min(ref["lower_ns"] / upper for (ref, _), (_, upper) in zip(pairs, prices, strict=True))
    eligible = not limitations and admission.qualifies_speedup(weakest)
    audit.update(weakest=weakest, diagnostic_only=not eligible, remaining_limits=sorted(limitations))
    diagnostics["partition_placement_comparison"] = audit
    return (*costs, audit) if eligible else None


def balanced_valu(raw, point):
    """Conditional equal-wave issue price. Keep physical placement unresolved.

    A straight-line template with uniform memory geometry must reproduce
    every bucket of the balanced demand histogram. Aggregate demand alone
    cannot establish equal per-wave work.
    """
    scope = point["partition_placement"]
    grid, width = scope["grid_ctas"], scope["waves_per_cta"]
    partition = raw.get("compute_partitioning") or {}
    domain = point["service_receipt"].get("buffer_domain") or {}
    coverage = raw.get("semantic_coverage")
    mixed = point.get("deployment_ineligible_reasons") == ["buffer-mixed-resident-cta-windows"]
    if (scope["status"] not in ("multiple-narrow-ctas", "complete-cta-spans-partitions")
            or width not in (1, 2, 4) or grid < scope["compute_units"] * scope["partitions"]
            or (not mixed and point.get("deployment_ineligible_reasons") != [])
            or raw.get("time_unit") != "ns" or partition.get("count") != scope["partitions"]
            or partition.get("pipelines") != ["valu"]
            or raw.get("grid_memory_geometry_reuse_proved") is not True
            or raw.get("uniform_loop_control_priced") is not True or raw.get("uniform_cfg_edges_traversed") != 0
            or raw.get("scheduled_cta_templates") != grid or raw.get("dynamic_access_scenes") != grid
            or raw.get("control_flow_scenarios") or raw.get("reduction_implementations") != []
            or raw.get("omitted_pure_work") != [] or not coverage
            or any(type(n) is not int or n <= 0 or n % grid for n in coverage.values())
            or not valid_cost(domain.get("operations"))):
        return None
    counts = domain.get("counts") or {}
    waves = grid * width
    if counts.get("wave_packets") != waves * domain["operations"] or counts.get("wave_batches") != counts["wave_packets"]:
        return None
    values = {}
    for item in raw.get("resource_demands", ()):
        key = item["resource"]
        if ":partition" in key and key.endswith(":valu"):
            if key in values or not valid_cost(item.get("demand_lower_bound_ns")):
                return None
            values[key] = item["demand_lower_bound_ns"]
    if values.keys() != {f"cu{cu}:partition{i}:valu" for cu in range(scope["compute_units"])
                         for i in range(scope["partitions"])}:
        return None
    low, extra = divmod(waves, len(values))
    unit = fsum(values.values()) / waves
    for index, demand in enumerate(sorted(values.values(), reverse=True)):
        if not isclose(demand, unit * (low + (index < extra)), rel_tol=1e-9):
            return None
    peak = low + bool(extra)
    quote = dict(waves=waves, partitions=len(values), peak_waves=peak, wave_ns=unit, service_ns=peak * unit)
    if completion := stream_completion(raw, point, quote):
        quote["completion"] = completion
    elif not (mixed and width in (1, 4) and grid > len(values)):
        return None
    return quote
