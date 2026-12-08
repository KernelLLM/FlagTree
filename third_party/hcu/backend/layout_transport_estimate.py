"""Compare early conversions after the normal layout projection."""

from collections import defaultdict
import json
from math import ceil, isfinite, prod

from .layout_scoped_estimate import MINIMUM_SPEEDUP, bundled_profile, region_weights
from .layout_wave_supply import round_up, supply


UNRESOLVED = {
    "matrix issue is outside this projection",
    "multi-block control multiplicity unresolved",
    "padded conversion unresolved",
    "warp shuffle specialization unresolved",
}


def physical_profile(options):
    payload = json.loads(options.layout_analytic_resource_fallback_profile)
    hardware = payload["hardware_profile"]
    caps = {name: row["value"] for name, row in hardware["resources"].items()}
    caps["wave_size"] = hardware["wave_size"]
    prices = payload["layout_exchange"]
    return dict(
        caps=caps, partitions=payload["compute_partitioning"]["count"],
        parameters={name: row["value"] for name, row in hardware["parameters"].items()},
        lds={(row["direction"], row["lane_bytes"], row["bank_rounds"]): row for row in prices["lds"]},
        wave={row["mechanism"]: row for row in prices["wave"]},
        matrix_ns=bundled_profile()["single_wave_mmac_ns"],
    )


def lds_phase(packet, profile, issue_partitions):
    width = packet["vector_bits"] // 8
    rounds = packet.get("physical_logical_bank_rounds", packet.get("logical_bank_rounds", 0))
    if rounds <= 0 or packet["vector_bits"] % 8:
        raise ValueError("invalid native LDS packet geometry")
    bank_class = 1 << (rounds - 1).bit_length()
    key = "read" if packet["read"] else "write", width, bank_class
    if key not in profile["lds"]:
        raise ValueError(f"unpriced LDS class {key}")
    price = profile["lds"][key]
    waves = packet["physical_waves"]
    repeats = packet.get("repetitions", 1)
    packets = packet["vector_groups"] / repeats
    if min(waves, repeats, packets) <= 0 or packets != int(packets):
        raise ValueError("invalid native LDS repetition")
    bytes_per_cta = packets * width * waves * profile["caps"]["wave_size"]
    issue = max(packets * price["issue_ns"] * waves / issue_partitions,
                bytes_per_cta / profile["parameters"]["shared_bandwidth"])
    ready = max(issue, price["completion_ns"] + (packets - 1) * price["issue_ns"])
    if packet.get("dynamic_padding_address"):
        alu = profile["wave"]["lane_alu"]
        issue += 3 * packets * alu["issue_ns"] * waves / issue_partitions
        ready += 3 * alu["completion_ns"] + 3 * (packets - 1) * alu["issue_ns"]
    return issue, ready, repeats


def paired_lds(packets, route, profile, issue_partitions):
    phases = [lds_phase(packet, profile, issue_partitions) for packet in packets]
    rounds = {phase[2] for phase in phases}
    modes = {packet.get("dependency_mode") for packet in packets}
    complete = (len(packets) == 2 and {packet["read"] for packet in packets} == {True, False}
                and len(rounds) == 1 and len(modes) == 1
                and None not in modes and all(p["dependency_group"] == packets[0]["dependency_group"]
                                              for p in packets))
    if not complete:
        raise ValueError("LDS write-to-read dependency is unbound")
    repeats = rounds.pop()
    mode = modes.pop()
    if mode not in ("wave-write-before-read", "cta-write-before-read"):
        raise ValueError("unknown LDS release scope")
    cta_barriers = 2 * repeats - 1 if mode == "cta-write-before-read" else 0
    if route and (route["repetitions"] != repeats or route["cta_barriers"] != cta_barriers):
        raise ValueError("LDS dependency disagrees with the native route")
    issue = sum(phase[0] for phase in phases) * repeats
    release = cta_barriers * profile["parameters"]["barrier_latency"]
    completion = sum(phase[1] for phase in phases) * repeats + release
    return dict(issue_ns=issue, dependency_ns=completion, cta_barriers=cta_barriers)


def wave_shuffle(route, profile, issue_partitions):
    geo = route["wave_geometry"]
    words = geo["packed_words_per_wave"]
    waves = geo["physical_waves"]
    mixed = geo["mixed_transpositions"]
    lane_permutation = geo["lane_permutation"]
    if min(words, waves) <= 0 or len(mixed) > 1:
        raise ValueError("unpriced wave shuffle decomposition")

    # Pure lane permutations issue a shuffle per packed word. A mixed bit
    # exchange may use a half-word exchange or an HCU specialized route.
    # The generic index/pack/select path gives the higher service endpoint.
    lower_groups = upper_groups = words
    arithmetic = int(lane_permutation)
    if mixed:
        bit = mixed[0]["lane_bit"]
        if not 0 <= bit < 6 or words % 2:
            raise ValueError("invalid lane-register shuffle decomposition")
        lower_groups = words // 2
        if not lane_permutation:
            upper_groups = words // 2
        arithmetic += 2 + 2 * words * (1 if mixed[0]["plain"] else 2)
    if geo["packed"] or geo["payload_bits"] < 32:
        arithmetic += 2 * words
    if not mixed and not lane_permutation:
        raise ValueError("native wave shuffle has no lane movement")
    lower = profile["wave"]["dpp" if mixed and not lane_permutation else "ds_bpermute"]
    upper = profile["wave"]["ds_bpermute"]
    alu = profile["wave"]["lane_alu"]
    issue_lower = lower_groups * lower["issue_ns"] * waves / issue_partitions
    issue_upper = (upper_groups * upper["issue_ns"] + arithmetic * alu["issue_ns"]) * waves / issue_partitions
    dep_lower = max(issue_lower, lower["completion_ns"] + (lower_groups - 1) * lower["issue_ns"])
    dep_upper = max(issue_upper, upper["completion_ns"] + (upper_groups - 1) * upper["issue_ns"]
                    + 2 * alu["completion_ns"] + arithmetic * alu["issue_ns"])
    return (dict(issue_ns=issue_lower, dependency_ns=dep_lower, cta_barriers=0),
            dict(issue_ns=issue_upper, dependency_ns=dep_upper, cta_barriers=0))


def scoped_transport(closure, profile, issue_partitions, scratch_bytes):
    routes = {route["operation"]: route for route in closure["conversion_routes"]}
    grouped = defaultdict(list)
    regions = defaultdict(list)
    for packet in closure["operations"]:
        if not packet["available"]:
            raise ValueError("unavailable packet geometry")
        kind = packet["transport_kind"]
        dependency_group = packet.get("physical_dependency_group", packet.get("dependency_group"))
        dependency_mode = packet.get("physical_dependency_mode", packet.get("dependency_mode"))
        if dependency_group is None or dependency_mode is None:
            raise ValueError(f"unbound dependency for {kind}")
        grouped[kind, packet["frequency"]["control_region"], dependency_group].append(
            dict(packet, dependency_group=dependency_group, dependency_mode=dependency_mode))
    for (kind, region, group), packets in grouped.items():
        route = routes.get(group) if kind == "implicit-layout-conversion" else None
        if kind == "implicit-layout-conversion" and not route:
            raise ValueError("implicit shared phases have no conversion route")
        if route and not 0 < route["scratch_bytes"] <= scratch_bytes:
            raise ValueError("implicit route exceeds the current LDS allocation")
        timing = paired_lds(packets, route, profile, issue_partitions)
        regions[region].append(dict(kind=kind, operation=group, bounds=(timing, timing)))
    for op_id, route in routes.items():
        if not route["available"]:
            raise ValueError("unavailable native conversion route")
        if route["route"] == "warp-shuffle":
            region = route["frequency"]["control_region"]
            regions[region].append(dict(kind="warp-shuffle", operation=op_id,
                                        bounds=wave_shuffle(route, profile, issue_partitions)))
        elif route["route"] == "lds":
            key = ("implicit-layout-conversion", route["frequency"]["control_region"], op_id)
            if key not in grouped:
                raise ValueError("native LDS conversion has no read-write pair")
        elif route["route"] != "register-only-or-identity":
            raise ValueError("unknown native conversion route")
    return regions


def work_estimate(row, profile, issue_partitions, resident_ctas, grid_ctas):
    closure = row["transport_closure"]
    physical = row["projected"]["physical"]
    scope = closure["scoped_work"]
    if not closure["available"] or set(physical["unresolved"]) - UNRESOLVED:
        raise ValueError("unresolved early physical service")
    matrix = scope["matrix"]
    if not matrix["complete"]:
        raise ValueError("unresolved matrix projection")
    current = row["resource_contract"]["resources"]["lds_current"]
    if not current["available"]:
        raise ValueError("current LDS allocation unavailable")
    packets = scoped_transport(closure, profile, issue_partitions, current["allocated_bytes"])
    issue_matrix = defaultdict(float)
    wide_matrix = False
    for dot in matrix["dots"]:
        issue_matrix[dot["control_region"]] += dot["services_per_cta"] * profile["matrix_ns"] / issue_partitions
        wide_matrix |= bool(dot.get("replicated_wave_work"))
    regions = {}
    trips = region_weights(scope)
    physical_regions = physical["per_control_region_invocation"]
    params = profile["parameters"]
    for name in sorted(physical_regions.keys() | packets.keys() | issue_matrix.keys()):
        work = physical_regions.get(name, {})
        weight = prod(value for path, value in trips.items() if name == path or name.startswith(path + "/"))
        stages = packets.get(name, ())
        bounds = [[stage["bounds"][index] for stage in stages] for index in (0, 1)]
        read_write_issue = [sum(t["issue_ns"] for t in endpoint) for endpoint in bounds]
        # The structural projection can contain the same implicit barriers.
        # Keep its residual collective/IR synchronization only after removing
        # the known implicit sites. The explicit write/read timing exposes LDS
        # completion, but explicit barrier insertion remains an upper bound.
        implicit_barriers = sum(s["bounds"][1]["cta_barriers"] for s in stages
                                if s["kind"] == "implicit-layout-conversion")
        residual_sync = max(0, work.get("cta_barriers", 0) - implicit_barriers) * params["barrier_latency"]
        global_issue = max(work.get("global_wave_packets", 0) * params["global_batch_interval"] / issue_partitions,
                           work.get("global_payload_bytes", 0) / params["global_bandwidth"])
        scalar_issue = (work.get("unclassified_scalar_wave_groups", 0)
                        * profile["caps"]["wave_size"] / params["local_compute_rate"])
        core = work.get("valu_ns_cu", 0) + issue_matrix[name] + scalar_issue
        collective_shuffle = work.get("shuffle_wave_words", 0) * profile["caps"]["wave_size"] * 4
        core += collective_shuffle / params["wave_exchange_bandwidth"] + residual_sync
        # A complete pair is ordered write -> visibility -> read. Independent
        # pairs may overlap. The envelope allows all pairs to serialize, and
        # counts resident CTA batches only on the exposed completion path.
        cta_dependency = [max((t["dependency_ns"] for t in bounds[0]), default=0),
                          sum(t["dependency_ns"] for t in bounds[1])]
        grid_issue = [max(core, global_issue, read_write_issue[0]) * grid_ctas,
                      (max(core, global_issue) + read_write_issue[1]) * grid_ctas]
        score = [max(grid_issue[0], cta_dependency[0] * ceil(grid_ctas / resident_ctas)),
                 max(grid_issue[1], (core + cta_dependency[1]) * ceil(grid_ctas / resident_ctas))]
        regions[name] = dict(trips=weight, transport_issue_ns=read_write_issue, transport_dependency_ns=cta_dependency,
                             matrix_ns=issue_matrix[name], global_issue_ns=global_issue, score_ns=score,
                             routes=stages)
    return dict(
        score_ns=[sum(r["score_ns"][index] * r["trips"] for r in regions.values()) for index in (0, 1)],
        transport_issue_ns=[sum(r["transport_issue_ns"][index] * r["trips"] for r in regions.values())
                            for index in (0, 1)],
        regions=regions, replicated_matrix=wide_matrix,
    )


def projection(native, row, options, grid, load, *, needs_residency):
    ordinary = load(row, False)
    scored = load(row, True)
    closure = json.loads(native.project_layout_transport_closure(
        ordinary, options.arch, options.num_stages, options.matrix_instr_nonkdim,
        options.kpack, options.mmac_layout_force, options.layout_execution_context))
    physical = json.loads(native.projected_structural_service(
        scored, options.layout_execution_context, options.layout_analytic_resource_fallback_profile, grid))
    resources = None
    if needs_residency:
        resources = json.loads(native.early_wave_supply_resources(scored))
        resources["num_warps"] = row["num_warps"]
    if not closure.get("shared_transport") or not physical.get("physical_wave_work"):
        raise ValueError("missing transport or physical projection")
    return dict(key=(row["num_warps"], row["trial"]), transport_closure=closure["shared_transport"],
                resource_contract={"resources": closure["resources"]}, resources=resources,
                projected={"physical": physical["physical_wave_work"]})


def scenario_estimates(row, grid, profile):
    caps = profile["caps"]
    partitions = profile["partitions"]
    if 0 < grid <= caps["compute_units"]:
        # Each active CU gets one CTA, so packed/unpacked register pressure
        # cannot change the number of CTA batches of a launchable kernel.
        # The selected layout still goes through the normal backend.
        warps = row["key"][0]
        local = row["resource_contract"]["resources"]["lds_current"]
        if (not local["available"] or not 0 < warps <= caps["max_waves_per_cu"]
                or round_up(local["allocated_bytes"], caps["shared_allocation_bytes_per_cta"]) >
                caps["shared_bytes_per_cu"]):
            raise ValueError("unproven single-CTA launch capacity")
        issue = min(warps, partitions)
        record = dict(issue_partitions=issue, ready_waves=warps, resident_ctas=1,
                      **work_estimate(row, profile, issue, 1, 1))
        scenarios = {"single-cta-per-cu": record}
        return scenarios, scenarios
    groups = sorted({grid // caps["compute_units"], ceil(grid / caps["compute_units"])})
    capacities = supply(row["resources"], caps, groups, partitions, align_shared_modes=True)
    if not capacities or any(min(pair) <= 0 for pair in capacities.values()):
        # Keep diagnostic transport timing with one CTA. Selection still
        # requires both sets of usable capacity scenarios.
        ready = min(row["key"][0], profile["partitions"])
        diagnostic = work_estimate(row, profile, ready, 1, groups[-1])
        return {}, dict(rejected="unproven early register or LDS residency", diagnostic=diagnostic)
    records = {}
    reused = {}
    for scenario, (issue, ready) in capacities.items():
        ctas = ready // row["key"][0]
        parameters = issue, ctas, scenario[2]
        if parameters not in reused:
            reused[parameters] = work_estimate(row, profile, *parameters)
        records[scenario] = dict(issue_partitions=issue, ready_waves=ready, resident_ctas=ctas,
                                 **reused[parameters])
    return records, {str(key): score for key, score in records.items()}


def compare(reference, alternative, baseline, candidate):
    old = reference["transport_closure"]["scoped_work"]
    new = alternative["transport_closure"]["scoped_work"]
    if old["cfg"] or new["cfg"]:
        return None, "unresolved CFG block frequency"
    controls = old["structured_control"]
    if controls != new["structured_control"] or any(
        not op["scalar_expression_available"]
        or (op["kind"] == "scf.if" and "exact_condition" not in op)
        for op in controls
    ):
        return None, "unproved common structured control"
    dot_geometry = ("control_region", "service", "lhs_shape", "rhs_shape", "result_shape")
    lhs_dots, rhs_dots = ([tuple(dot[name] for name in dot_geometry) for dot in scope["matrix"]["dots"]]
                          for scope in (old, new))
    if lhs_dots != rhs_dots:
        return None, "matrix tile definitions differ across projections"
    if not baseline or baseline.keys() != candidate.keys():
        return None, "incomparable early residency scenarios"
    nominal_margins = []
    for key, lhs in baseline.items():
        rhs = candidate[key]
        if lhs["replicated_matrix"] or rhs["replicated_matrix"]:
            return None, "unproved replicated matrix issue"
        if any(rhs[name] < lhs[name] for name in ("ready_waves", "issue_partitions", "resident_ctas")):
            return None, "layout lowers runnable wave or CTA capacity"
        previous, following = lhs["score_ns"][0], rhs["score_ns"][1]
        if not isfinite(previous + following) or min(previous, following) <= 0:
            return None, "invalid transport calendar interval"
        if rhs["transport_issue_ns"][1] >= lhs["transport_issue_ns"][0]:
            return None, "no transport issue reduction across the modeled endpoints"
        nominal_margins.append(previous / following)
    if min(nominal_margins) <= MINIMUM_SPEEDUP:
        return None, "transport advantage overlaps the dependency and issue envelope"
    return min(nominal_margins), None


def try_frozen_transport_pool(baseline, rows, options, grid, native, load):
    frozen = []
    candidates = []
    try:
        profile = physical_profile(options)
        grid_ctas = prod(grid)
        if grid_ctas <= 0:
            raise ValueError("invalid transport grid")
        needs_residency = grid_ctas > profile["caps"]["compute_units"]
        reference = projection(native, baseline, options, grid, load, needs_residency=needs_residency)
        if not any(r["route"] != "register-only-or-identity" for
                   r in reference["transport_closure"]["conversion_routes"]):
            return None, {"rejected": "no retained nonlocal conversion to explain"}
        old, reference_detail = scenario_estimates(reference, grid_ctas, profile)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        return None, {"rejected": str(error)}
    for row in rows:
        key = row["num_warps"], row["trial"]
        if (key == reference["key"] or not row.get("input_sha256")
                or row.get("failure") == "candidate changed logical shapes, types, attributes or SSA"):
            continue
        try:
            alternative = projection(native, row, options, grid, load, needs_residency=needs_residency)
            new, detail = scenario_estimates(alternative, grid_ctas, profile)
            speedup, reason = compare(reference, alternative, old, new)
            if speedup is None:
                detail = dict(detail, rejected=reason)
            else:
                candidates.append((-speedup, key, row))
                detail = dict(detail, predicted_speedup=speedup)
        except (KeyError, RuntimeError, ValueError) as error:
            detail = {"rejected": str(error)}
        frozen.append(dict(key=key, **detail))
    selected = min(candidates, key=lambda candidate: candidate[:2])[2] if candidates else None
    return selected, dict(baseline=reference_detail, scores=frozen)
