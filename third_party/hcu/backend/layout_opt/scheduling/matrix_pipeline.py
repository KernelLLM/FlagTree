"""Supply and overlap scenarios for the operand pipeline of frozen Normal dots."""

from collections import Counter, defaultdict
from itertools import product
from math import ceil, fsum

from ..calibration.physical_tariffs import matrix_tariffs
from ..models.control.matrix_supply import issue_rounds, paired_matrix_regions
from ..models.exchange.transport_estimate import scoped_transport


def observe_operand_paths(ops, closure):
    """Record same-invocation SSA paths independently of the tariff ledger."""
    names = [op.get_name() for op in ops]
    blocks = [op.get_block() for op in ops]
    inputs = [tuple(op.get_operand(i).id() for i in range(op.get_num_operands())) for op in ops]
    owners = {op.get_result(i).id(): n for n, op in enumerate(ops) for i in range(op.get_num_results())}
    users = defaultdict(list)
    for ordinal, operands in enumerate(inputs):
        for value in operands:
            users[value].append(ordinal)
    routes = {row["operation"]: row for row in closure["conversion_routes"]}
    observations = defaultdict(list)
    for dot in closure["scoped_work"]["matrix"]["dots"]:
        dest, region = dot["operation"], dot["control_region"]
        if not 0 <= dest < len(ops) or names[dest] != "tt.dot" or len(inputs[dest]) != 3 or blocks[dest] is None:
            continue
        block = blocks[dest].id()
        for role, value in enumerate(inputs[dest][:2]):
            stages = []
            consumer = dest
            while (owner := owners.get(value)) is not None and owner < consumer:
                name = names[owner]
                if blocks[owner] is None or blocks[owner].id() != block:
                    break
                if name in {"tt.load", "hcug.buffer_load"}:
                    observations[region].append((dest, role, owner, tuple(stages)))
                    break
                if len(inputs[owner]) != 1 or users[value] != [consumer]:
                    break
                if name == "ttg.convert_layout":
                    route = routes.get(owner, {})
                    if (route.get("available") is not True
                            or route.get("frequency", {}).get("control_region") != region
                            or route.get("route") != "register-only-or-identity"):
                        break
                elif name == "ttg.local_load":
                    descriptor, = inputs[owner]
                    alloc = owners.get(descriptor)
                    if (alloc is None or alloc >= owner or names[alloc] != "ttg.local_alloc"
                            or blocks[alloc] is None or blocks[alloc].id() != block or len(inputs[alloc]) != 1
                            or [user for user in users[descriptor] if names[user] != "ttg.local_dealloc"] != [owner]):
                        break
                    stages.append((alloc, owner))
                    owner = alloc
                else:
                    break
                consumer = owner
                value, = inputs[owner]
    return dict(observations)


def _consumer_path(arm, region, dots, packets, routes, observations):
    """Cover the region's LDS by tracing each dot's actual operands."""
    issues, roles = set(), []
    explicit = defaultdict(list)
    for row in packets:
        if row["transport_kind"] == "explicit-local":
            explicit[row["operation"]].append(row)
    sites = defaultdict(list)
    for row in arm["normal_memory_accesses"]:
        if row["kind"] == "load" and row.get("bound_available") is True and row["control_region"] == region:
            sites[row["operation"]].append(row.get("logical_operation"))
    consumed, keys = set(), set()
    for dot, operand, source, stages in observations:
        key = dot, operand
        logical = sites[source]
        if key in keys or len(logical) != 1 or type(logical[0]) is not int or logical[0] < 0:
            issues.add("unbound-local-operand-provenance")
            continue
        keys.add(key)
        roles.append((dot, operand, logical[0]))
        for alloc, read in stages:
            if alloc in consumed or read in consumed or any(
                    len(explicit[op]) != 1 or explicit[op][0]["read"] is not direction
                    or explicit[op][0].get("available") is not True
                    for op, direction in ((alloc, False), (read, True))):
                issues.add("unbound-local-operand-provenance")
                continue
            consumed.update((alloc, read))
    if consumed != set(explicit):
        issues.add("unbound-local-operand-consumer")
    positions = {dot: index for index, dot in enumerate(sorted({dot for dot, _, _ in roles}))}
    if not explicit and not packets and not any(route.get("route") != "register-only-or-identity" for route in routes):
        # No LDS or shuffle service occurs here. An unbound SSA feed only
        # establishes the empty local release, never a paired VMEM producer.
        no_movement = True
    else:
        no_movement = False
    if not no_movement and (len(dots) != 1 or sorted(operand for _, operand, _ in roles) != [0, 1]):
        issues.add("unproved-complete-dot-release")
    if any(row["transport_kind"] != "explicit-local" for row in packets) or any(
            row.get("available") is not True or row.get("route") != "register-only-or-identity" for row in routes):
        issues.add("unbound-nonlocal-conversion-dependency")
    if not arm["synchronous_local_only"]:
        issues.add("unbound-asynchronous-dependency")
    if any(dot["template"] != dot["logical"] for dot in dots):
        issues.add("unproved-matrix-replica-execution")
    return dict(issues=sorted(issues), roles=sorted((positions[dot], operand, site) for dot, operand, site in roles),
                complete=not issues, no_movement=no_movement, allow_intervals=True,
                closure=dict(operations=packets, conversion_routes=routes))


def _operand_path(arm, region, dots):
    """Bind exclusive local release to an operand and its logical load site."""
    closure = arm["closure"]
    packets = [row for row in closure["operations"] if row["frequency"]["control_region"] == region]
    routes = [row for row in closure["conversion_routes"] if row["frequency"]["control_region"] == region]
    if arm.get("matrix_consumer_paths") is not None:
        return _consumer_path(arm, region, dots, packets, routes, arm["matrix_consumer_paths"].get(region, ()))
    groups = defaultdict(list)
    issues = []
    for row in packets:
        if row["transport_kind"] != "explicit-local":
            continue
        group = row.get("physical_dependency_group", row.get("dependency_group"))
        mode = row.get("physical_dependency_mode", row.get("dependency_mode"))
        if group is None or mode != "cta-write-before-read":
            issues.append("unbound-explicit-local-dependency")
        else:
            groups[group].append(row)
    if any(not row["available"] or row["route"] != "register-only-or-identity" for row in routes):
        issues.append("unbound-nonlocal-conversion-dependency")
    if not arm["synchronous_local_only"]:
        issues.append("unbound-asynchronous-dependency")
    logical = defaultdict(list)
    for row in arm["normal_memory_accesses"]:
        if row["kind"] == "load" and row.get("bound_available") is True:
            logical[row["operation"]].append(row.get("logical_operation"))
    bindings = arm["matrix_operand_bindings"].get(region, ())
    roles, bound = [], set()
    for operand, alloc, load in bindings:
        phases = groups.get(alloc, ())
        sites = logical.get(load, ())
        if (len(phases) != 2 or {row["read"] for row in phases} != {False, True}
                or len(sites) != 1 or type(sites[0]) is not int or sites[0] < 0 or alloc in bound):
            issues.append("unbound-local-operand-provenance")
            continue
        roles.append((operand, sites[0]))
        bound.add(alloc)
    if groups.keys() - bound:
        issues.append("unbound-local-operand-consumer")
    if len(dots) != 1 or (groups and sorted(role for role, _ in roles) != [0, 1]):
        issues.append("unproved-complete-dot-release")
    if any(dot["template"] != dot["logical"] for dot in dots):
        issues.append("unproved-matrix-replica-execution")
    return dict(issues=sorted(set(issues)), roles=sorted(roles), complete=not issues and len(roles) == 2,
                no_movement=False, allow_intervals=False, groups=sorted(bound),
                closure=dict(operations=packets, conversion_routes=routes))


def _matrix_work(dots, tariffs, width, partitions, count, resident, endpoint):
    """Use exact integer coefficients for measured prices and open price axes."""
    known = [0., 0., 0.]
    open_prices = [Counter(), Counter(), Counter()]
    rounds = issue_rounds(count, resident, width, partitions)
    for row in dots:
        kind = row["shape"][0]
        issue_axis = int(endpoint or row["chains"] == 1)
        for index, axis, coefficient in (
            (0, issue_axis, row["per_wave"] * rounds),
            (1, 2, row["depth"] * ceil(count / resident)),
            (2, 2, row["depth"] * count),
        ):
            if kind in tariffs:
                known[index] += coefficient * tariffs[kind][axis]
            else:
                open_prices[index][f"{kind}/{axis}"] += coefficient
    return tuple(zip(known, open_prices, strict=True))


def _memory_requests(arm, region, mode):
    memory = arm["memory_regions"]
    if region in memory:
        if mode not in memory[region]:
            raise ValueError("unavailable-matrix-feed-memory-mode")
        return memory[region][mode]
    if any(row["control_region"] == region for row in arm["normal_memory_accesses"]):
        raise ValueError("unavailable-matrix-feed-memory-region")
    work = arm.get("physical_regions", {}).get(region, {})
    if any(work.get(key, 0) for key in ("global_wave_packets", "global_payload_bytes")):
        raise ValueError("unavailable-matrix-feed-memory-region")
    return 0, 0


def _pipeline(arm, region, dots, path, profile, tariffs, count, resident, memory_mode, endpoint, transport_cache):
    """Bound operand supply separately for full resident batches and the tail."""
    params = profile["parameters"]
    parts = profile["partitions"]
    global_packets, payload = _memory_requests(arm, region, memory_mode)
    full, tail = divmod(count, resident)
    vmem, lds_issue, lds_ready, critical_lds = 0., 0., 0., 0.
    for batches, ctas in ((full, resident), (int(bool(tail)), tail)):
        if not batches:
            continue
        partitions = min(parts, ctas * arm["width"])
        vmem += batches * ctas * global_packets * params["global_batch_interval"] / partitions
        key = ctas, endpoint
        if key not in transport_cache:
            price_profile = profile | dict(normal_lds_endpoint=endpoint, normal_width=arm["width"],
                                           normal_single_resident=arm["hardware_resident_cta_limit"] == 1,
                                           normal_resident_ctas_in_price=ctas)
            if path["allow_intervals"]:
                transport_cache[key] = scoped_transport(path["closure"], price_profile, partitions,
                    arm["normal_shared_bytes"], allow_explicit_intervals=True).get(region, ())
            else:
                transport_cache[key] = scoped_transport(path["closure"], price_profile, partitions,
                                                        arm["normal_shared_bytes"]).get(region, ())
        stages = transport_cache[key]
        terms = [row["bounds"][endpoint] for row in stages]
        lds_issue += batches * ctas * fsum(term["issue_ns"] for term in terms)
        ready = [max(term["issue_ns"], term["dependency_ns"])
                 for term in terms]
        serial = [max(term["issue_ns"], stage["bounds"][1]["dependency_ns"])
                  + stage.get("possible_membar_sites", 0) * params["barrier_latency"]
                  if stage.get("kind") == "explicit-local-interval" else span
                  for stage, term, span in zip(stages, terms, ready, strict=True)]
        lds_ready += batches * ctas * fsum(serial)
        critical_lds += batches * max(ready, default=0.)
    issue, chain, serial_chain = _matrix_work(dots, tariffs, arm["width"], parts, count, resident, endpoint)
    # The issue reservation and dependency span describe the same MMAC
    # instructions. An overlap endpoint takes the maximum of resource and
    # readiness branches; the serialized model drains memory before MMAC.
    low = ((vmem + lds_issue + issue[0], issue[1]), chain, (critical_lds, Counter()))
    high = ((vmem + lds_ready + issue[0], issue[1]),
            (vmem + lds_ready + serial_chain[0], serial_chain[1]))
    return dict(overlap=low, serialized=high, global_wave_packets=count * global_packets,
                global_payload_bytes=count * payload, vmem_issue_ns=vmem, lds_issue_ns=lds_issue,
                lds_serial_ns=lds_ready, matrix_issue=issue, matrix_chain=chain)


def _difference(reference, candidate):
    """Bound max(reference) - max(candidate) for nonnegative unknown prices."""
    floors = []
    for cost, axes in candidate:
        matches = [known - cost for known, work in reference
                   if all(work[key] >= amount for key, amount in axes.items())]
        if not matches:
            return None
        floors.append(max(matches))
    return min(floors)


def _common_matrix_price(old, new):
    axes = [tuple(work for key in ("overlap", "serialized") for _, work in quote[key])
            for quote in (old, new)]
    return axes[0] == axes[1] and any(axes[0])


def compare_matrix_pipeline(reference, candidate, maps, profile):
    """Compare per-CU matrix feed and issue. Whole-path authorization stays separate."""
    report = dict(policy="normal-matrix-pipeline-v1", available=False, decision_authority=False,
                  missing_tariffs=sorted({kind for arm in (reference, candidate)
                                          for kind in arm.get("missing_matrix_tariffs", ())}), regions=[])
    try:
        arms = reference, candidate
        grid = reference["grid_ctas"]
        units, parts = profile["caps"]["compute_units"], profile["partitions"]
        if (any(type(n) is not int or n <= 0 for n in (grid, units, parts))
                or candidate["grid_ctas"] != grid):
            raise ValueError("unpaired-matrix-grid")
        counts = sorted({grid // min(units, grid), ceil(grid / units)})
        pairs = paired_matrix_regions(reference, candidate, maps)
        tariffs = matrix_tariffs(profile)
        logical_memory = reference.get("matrix_memory_program_sha256")
        common_memory = (isinstance(logical_memory, str) and len(logical_memory) == 64
                         and all(c in "0123456789abcdef" for c in logical_memory)
                         and logical_memory == candidate.get("matrix_memory_program_sha256"))
        for regions, rows in pairs.items():
            dots = tuple(zip(*rows))
            paths = [_operand_path(arm, region, work)
                     for arm, region, work in zip(arms, regions, dots, strict=True)]
            observed = all(path["allow_intervals"] for path in paths)
            no_movement = all(path["no_movement"] for path in paths)
            report["regions"].append(section := dict(regions=regions, scenarios=[],
                                                     dependencies=[path["issues"] for path in paths],
                                                     operand_paths=[path["roles"] for path in paths],
                                                     complete_release=all(path["complete"] for path in paths),
                                                     no_local_movement=no_movement,
                                                     template_waves=[arm["width"] for arm in arms],
                                                     nominal_feed_per_cta=[_memory_requests(arm, region, "nominal")
                                                         for arm, region in zip(arms, regions, strict=True)]))
            blocked = any(path["issues"] for path in paths) or paths[0]["roles"] != paths[1]["roles"]
            if observed and not no_movement and not all(len(path["roles"]) == 2 for path in paths):
                blocked = True
            unknown = [(a, b) for a, b in rows if a["shape"][0] not in tariffs]
            same_unknown_issue = all(a == (b | {"region": a["region"]}) for a, b in unknown)
            if unknown and not observed and not all(len(path["roles"]) == 2 for path in paths):
                blocked = True
            if blocked:
                section["reason"] = "unpaired-matrix-operand-release"
            elif not common_memory:
                section["reason"] = "unpaired-matrix-feed-program"
            elif not observed and not same_unknown_issue:
                section["reason"] = "unverified-common-matrix-tariff-domain"
            transport_cache = [{}, {}]
            for count, mode in product(counts, ("capacity", "packed", "unpacked")):
                limits = [arm["issue_residency"][mode] for arm in arms]
                if any(type(limit) is not int or not 0 < limit <= arm["resident_cta_limit"]
                       for arm, limit in zip(arms, limits, strict=True)):
                    raise ValueError("unproved-matrix-residency")
                for slots in range(1, min(count, max(limits)) + 1):
                    residencies = [min(slots, limit) for limit in limits]
                    outcome = dict(ctas=count, mode=mode, slots=slots, resident_ctas=residencies,
                                   resident_batches=[divmod(count, resident) for resident in residencies],
                                   template_ready_waves=[resident * arm["width"] for arm, resident in
                                                         zip(arms, residencies, strict=True)],
                                   partition_rounds=[issue_rounds(count, resident, arm["width"], parts)
                                                     for arm, resident in zip(arms, residencies, strict=True)],
                                   priced_endpoints=[])
                    section["scenarios"].append(outcome)
                    if "reason" in section:
                        continue
                    if unknown and not observed and residencies[0] != residencies[1]:
                        outcome["reason"] = "unverified-common-matrix-tariff-residency"
                        continue
                    for memory, endpoint in product(("nominal", "segment-upper", "masked-empty"), (0, 1)):
                        a, b = (_pipeline(arm, region, work, path, profile, tariffs, count, resident, memory,
                                          endpoint, cache)
                                for arm, region, work, path, resident, cache in zip(
                                    arms, regions, dots, paths, residencies, transport_cache, strict=True))
                        low = _difference(a["overlap"], b["serialized"])
                        reverse = _difference(b["overlap"], a["serialized"])
                        outcome["priced_endpoints"].append(dict(memory=memory, tariff_endpoint=endpoint,
                            reference=a, candidate=b, common_unknown_price=_common_matrix_price(a, b),
                            minimum_delta_ns=low, maximum_delta_ns=None if reverse is None else -reverse))
        report["available"] = bool(report["regions"]) and all(
            row["scenarios"] and all(case["priced_endpoints"] for case in row["scenarios"])
            for row in report["regions"])
    except (ArithmeticError, KeyError, TypeError, ValueError) as exc:
        report["reason"] = str(exc)
    return report


def source_pipeline_windows(report, *, symbolic=False):
    """Yield complete same-domain regions on the same set of priced scenarios."""
    if not report["available"] or (report["missing_tariffs"] and not symbolic):
        return {}
    if not symbolic and all(section.get("no_local_movement") for section in report["regions"]):
        return {}
    paired = {}
    for section in report["regions"]:
        if not section.get("complete_release"):
            return {}
        scenarios = {}
        for case in section["scenarios"]:
            count, residents = case["ctas"], tuple(case["resident_ctas"])
            for row in case["priced_endpoints"]:
                name = count, residents, row["memory"], row["tariff_endpoint"]
                if section.get("no_local_movement"):
                    # Ordinary pricing already includes matrix issue and
                    # readiness. An empty local path adds no new constraint.
                    scenarios[name] = (((), ()), ((), ())) if symbolic else ((0., 0.), (0., 0.))
                    continue
                endpoints = []
                for role in ("reference", "candidate"):
                    quote = row[role]
                    lower, upper = (quote[key] for key in ("overlap", "serialized"))
                    if symbolic:
                        endpoints.append((lower, upper))
                    else:
                        if any(axes for _, axes in (*lower, *upper)):
                            return {}
                        endpoints.append((max(value for value, _ in lower), max(value for value, _ in upper)))
                endpoints = tuple(endpoints)
                if name in scenarios and scenarios[name] != endpoints:
                    return {}
                scenarios[name] = endpoints
        if paired and paired.keys() != scenarios.keys():
            return {}
        for name, endpoints in scenarios.items():
            pair = paired.setdefault(name, ({}, {}))
            for region, destination, bound in zip(section["regions"], pair, endpoints, strict=True):
                destination[region] = bound
    return paired
