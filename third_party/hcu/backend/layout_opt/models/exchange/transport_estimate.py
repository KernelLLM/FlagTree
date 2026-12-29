"""Compare retained conversions from the priced candidate module."""

from collections import Counter, defaultdict
from hashlib import sha256
import json

from ...core.physical import allocation_for_resources
from math import ceil, isfinite, prod

from ..control.scoped_estimate import MINIMUM_SPEEDUP, bundled_profile, region_weights
from ...core.identity import digest
from ...calibration.physical_tariffs import (LDS_WRITE_B16_16_ROUNDS, LDS_WRITE_B16_W8_GROUP,
                                             LDS_WRITE_B32_W8_TWO_PACKETS, accepted_lds_write_4byte,
                                             lds_bases_match, measured_lds8_burst)
from ...scheduling.issue_supply import normal_supply_resources, round_up, supply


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
        caps=caps, partitions=payload["compute_partitioning"]["count"], target=hardware["target"],
        arch=getattr(options, "arch", hardware["target"]),
        parameters={name: row["value"] for name, row in hardware["parameters"].items()},
        lds={(row["direction"], row["lane_bytes"], row["bank_rounds"]): row for row in prices["lds"]},
        wave={row["mechanism"]: row for row in prices["wave"]},
        typed_services=payload.get("semantic_services", {}),
        matrix_ns=bundled_profile()["single_wave_mmac_ns"],
    )


def lds_phase(packet, profile, issue_partitions, *, include_single_wave=False):
    width = packet["vector_bits"] // 8
    rounds = packet.get("physical_logical_bank_rounds", packet.get("logical_bank_rounds", 0))
    if rounds <= 0 or packet["vector_bits"] % 8:
        raise ValueError("invalid native LDS packet geometry")
    bank_class = 1 << (rounds - 1).bit_length()
    key = "read" if packet["read"] else "write", width, bank_class
    expanded = key == ("write", 2, 16) and "normal_lds_endpoint" in profile
    price = profile["lds"].get(key)
    waves = packet["physical_waves"]
    repeats = packet.get("repetitions", 1)
    if repeats <= 0:
        raise ValueError("invalid native LDS repetition")
    packets = packet["vector_groups"] / repeats
    if min(waves, packets) <= 0 or packets != int(packets):
        raise ValueError("invalid native LDS repetition")
    exact_lds8 = measured_lds8_burst(packet, profile, issue_partitions, packets, rounds)
    if exact_lds8 is not None:
        # The individual issue window failed to yield a reliable isolated
        # lower bound. Charge the qualified full-CTA drain exactly once.
        service = 0., exact_lds8[profile["normal_lds_endpoint"]], repeats
        return (*service, None) if include_single_wave else service
    calibrated_w8 = issue_partitions == 4 and profile.get("normal_width") == waves == 8
    exact_two = (key == ("write", 4, 32) and packets == 2 and calibrated_w8 and
                 lds_bases_match(packet, (16,), (1, 32, 64, 128, 256, 512), (2, 4, 8)))
    half_registers = (32, 64, 128) if packets == 8 else (32, 64, 128, 4096, 8192)
    exact_halfword = (key == ("write", 2, 16) and calibrated_w8 and
                      profile.get("normal_single_resident") is True and packets in LDS_WRITE_B16_W8_GROUP and
                      lds_bases_match(packet, half_registers, (1, 2, 256, 512, 1024, 2048), (4, 8, 16)))
    if (price is None and key in {("write", 4, 16), ("write", 4, 32)} and
            profile.get("normal_width") == waves and packets == 4):
        price = accepted_lds_write_4byte(bank_class, profile["normal_width"], issue_partitions,
                                         profile["normal_lds_endpoint"])
    if price is None and not expanded and not exact_two:
        raise ValueError(f"unpriced LDS class {key}")
    bytes_per_cta = packets * width * waves * profile["caps"]["wave_size"]
    linked = bytes_per_cta / profile["parameters"]["shared_bandwidth"]
    if exact_two or exact_halfword:
        end = profile["normal_lds_endpoint"]
        cta_price = LDS_WRITE_B32_W8_TWO_PACKETS if exact_two else LDS_WRITE_B16_W8_GROUP[packets]
        issue_floor, completion = cta_price[end]
        issue = max(linked, issue_floor)
        ready = max(issue, completion)
        # This measurement already drains the whole wave group. There is
        # no independent one-wave latency in the W8 CTA receipt.
        one_ready = None
    elif expanded:
        end = profile["normal_lds_endpoint"]
        tariff = LDS_WRITE_B16_16_ROUNDS
        one_issue, one_completion = tariff["single_wave"][end]
        one_ready = max(linked / waves, packets * one_issue, one_completion + (packets - 1) * one_issue)
        if end and waves > 1:
            # Preserve the measured CTA window and serialize cohorts when
            # there are more than four waves. This is not a per-wave rate.
            issue_ns, completion_ns = tariff["four_wave_window_upper"]
            cohorts = ceil(waves / 4)
            issue = max(linked, packets * issue_ns * cohorts)
            # The four-wave window and the isolated wave drain have
            # independent support. Allow waves sharing the LDS banks
            # to finish serially in the conservative readiness scenario.
            # Keep the issue reservation unchanged.
            ready = max(issue, (completion_ns + (packets - 1) * issue_ns) * cohorts,
                        one_ready * waves)
        else:
            issue_ns, completion_ns = tariff["single_wave"][end]
            issue = max(linked, packets * issue_ns * waves / issue_partitions)
            ready = max(issue, completion_ns + (packets - 1) * issue_ns)
    else:
        one_ready = max(linked / waves, packets * price["issue_ns"],
                        price["completion_ns"] + (packets - 1) * price["issue_ns"])
        issue = max(packets * price["issue_ns"] * waves / issue_partitions, linked)
        ready = max(issue, price["completion_ns"] + (packets - 1) * price["issue_ns"])
    if packet.get("dynamic_padding_address"):
        alu = profile["wave"]["lane_alu"]
        issue += 3 * packets * alu["issue_ns"] * waves / issue_partitions
        address_ready = 3 * alu["completion_ns"] + 3 * (packets - 1) * alu["issue_ns"]
        ready += address_ready
        if one_ready is not None:
            one_ready += address_ready
    if include_single_wave:
        return issue, ready, repeats, one_ready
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


def _explicit_local_interval(packet, profile, issue_partitions, scratch_bytes):
    name = packet.get("operation_name")
    if (name not in {"ttg.local_alloc", "ttg.local_load", "ttg.local_store"}
            or (name == "ttg.local_load") != packet.get("read")
            or not packet.get("relative_mapping") or scratch_bytes <= 0):
        raise ValueError("unbound synchronous explicit-local geometry")
    issue, ready, repeats, one_ready = lds_phase(packet, profile, issue_partitions, include_single_wave=True)
    issue *= repeats
    if issue == 0. and one_ready is None and packet["vector_bits"] == 64:
        # Do not multiply a measured CTA burst by its waves; at most one
        # additional membar is already carried by the regular site ledger.
        reservations = [dict(issue_ns=0., dependency_ns=value*repeats, cta_barriers=0,
                             calibration="gfx936-lds8-wave64-burst-drain-v1")
                        for value in measured_lds8_burst(packet, profile, issue_partitions,
                                                        packet["vector_groups"]/repeats,
                                                        packet.get("physical_logical_bank_rounds",
                                                                   packet.get("logical_bank_rounds", 0)))]
        return tuple(reservations)
    # The dependency need not match a write in the same loop or branch.
    # Use the individually priced issue floor and allow the wave services
    # to drain serially.  Count possible CTA fences separately.
    # Keep the concurrent CTA window and a genuinely distinct serial
    # per-wave endpoint. Never replicate the issue bill for the whole CTA.
    upper = max(issue, ready * repeats)
    if one_ready is not None:
        upper = max(upper, one_ready * packet["physical_waves"] * repeats)
    return (dict(issue_ns=issue, dependency_ns=issue, cta_barriers=0),
            dict(issue_ns=issue, dependency_ns=upper, cta_barriers=0))


def scoped_transport(closure, profile, issue_partitions, scratch_bytes, *, allow_explicit_intervals=False):
    routes = {route["operation"]: route for route in closure["conversion_routes"]}
    grouped = defaultdict(list)
    regions = defaultdict(list)
    independent_sites = set()
    for packet in closure["operations"]:
        if not packet["available"]:
            raise ValueError("unavailable packet geometry")
        kind = packet["transport_kind"]
        dependency_group = packet.get("physical_dependency_group", packet.get("dependency_group"))
        dependency_mode = packet.get("physical_dependency_mode", packet.get("dependency_mode"))
        region = packet["frequency"]["control_region"]
        if dependency_group is None or dependency_mode is None:
            if (kind != "explicit-local" or not allow_explicit_intervals
                    or dependency_group is not None or dependency_mode is not None):
                raise ValueError(f"unbound dependency for {kind}")
            site = region, packet["operation"]
            if not region or site in independent_sites:
                raise ValueError("duplicate or unmapped explicit-local site")
            independent_sites.add(site)
            bounds = _explicit_local_interval(packet, profile, issue_partitions, scratch_bytes)
            regions[region].append(dict(kind="explicit-local-interval", operation=site[1],
                                        bounds=bounds, possible_membar_sites=1))
            continue
        grouped[kind, region, dependency_group].append(
            dict(packet, dependency_group=dependency_group, dependency_mode=dependency_mode))
    for (kind, region, group), packets in grouped.items():
        route = routes.get(group) if kind == "implicit-layout-conversion" else None
        if kind == "implicit-layout-conversion" and not route:
            raise ValueError("implicit shared phases have no conversion route")
        if route and not 0 < route["scratch_bytes"] <= scratch_bytes:
            raise ValueError("implicit route exceeds the current LDS allocation")
        timing = paired_lds(packets, route, profile, issue_partitions)
        # ModuleMembarAnalysis inserts at most one fence before each
        # local effects operation or scratch operation. A proved explicit
        # write-read release already accounts for one of those sites.
        possible_membar_sites = (len(packets) - min(1, timing["cta_barriers"])
                                 if kind == "explicit-local" else 1)
        stage = dict(kind=kind, operation=group, bounds=(timing, timing))
        if allow_explicit_intervals:
            stage["possible_membar_sites"] = possible_membar_sites
        regions[region].append(stage)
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


def work_estimate(row, profile, issue_partitions, resident_ctas, grid_ctas, *,
                  bound_matrix_replicas=False, per_visit=False):
    closure = row["transport_closure"]
    physical = row["projected"]["physical"]
    scope = closure["scoped_work"]
    modeled_elsewhere = UNRESOLVED
    if bound_matrix_replicas:
        # scoped_transport replaces this structural proxy with native LDS
        # bank/route geometry. It requires every exposed phase to be priced.
        modeled_elsewhere = UNRESOLVED | {"swizzled LDS conversion geometry unresolved"}
    if not closure["available"] or set(physical["unresolved"]) - modeled_elsewhere:
        raise ValueError("unresolved early physical service")
    matrix = scope["matrix"]
    if not matrix["complete"]:
        raise ValueError("unresolved matrix projection")
    current = allocation_for_resources(row["resource_contract"]["resources"])
    if current.get("available") is not True:
        raise ValueError("current LDS allocation unavailable")
    packets = scoped_transport(closure, profile, issue_partitions, current["allocated_bytes"])
    issue_matrix = defaultdict(float)
    wide_matrix = False
    for dot in matrix["dots"]:
        replicas = dot.get("replicated_wave_work")
        services = dot["services_per_cta"]
        if bound_matrix_replicas and replicas:
            # An ownership replica is not proof that all replica templates
            # execute. Use only the logical work as the reference lower bound.
            services = replicas["logical_services_per_cta"]
        issue_matrix[dot["control_region"]] += services * profile["matrix_ns"] / issue_partitions
        wide_matrix |= bool(replicas)
    regions = {}
    trips = {} if per_visit else region_weights(scope)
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
        residual_barriers = work.get("cta_barriers", 0)
        if not row.get("physical_input_sha256"):
            residual_barriers = max(0, residual_barriers - implicit_barriers)
        residual_sync = residual_barriers * params["barrier_latency"]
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
        regions[name] = dict(transport_issue_ns=read_write_issue, transport_dependency_ns=cta_dependency,
                             matrix_ns=issue_matrix[name], global_issue_ns=global_issue, score_ns=score,
                             routes=stages)
        if not per_visit:
            regions[name]["trips"] = weight
    if per_visit:
        return dict(regions=regions, replicated_matrix=wide_matrix)
    return dict(
        score_ns=[sum(r["score_ns"][index] * r["trips"] for r in regions.values()) for index in (0, 1)],
        transport_issue_ns=[sum(r["transport_issue_ns"][index] * r["trips"] for r in regions.values())
                            for index in (0, 1)],
        regions=regions, replicated_matrix=wide_matrix,
    )


def projection(native, row, options, grid, load, *, needs_residency, visits=None):
    ordinary = load(row, False)
    identity = row.get("physical_input_sha256")
    scored = ordinary if identity else load(row, True)
    if visits is not None:
        from ...analysis.source_visits import priced_transport_visits

        record = priced_transport_visits(native, ordinary, options, grid, visits,
                                        arm_id=f"transport-W{row['num_warps']}/t{row['trial']}", row=row)
        if record["width"] != row["num_warps"]:
            raise ValueError("unbound-priced-transport-width")
        resources = None
        if needs_residency:
            resources = (normal_supply_resources(native, ordinary, row, record["transport_closure"]) if identity
                         else json.loads(native.early_wave_supply_resources(scored)))
            resources["num_warps"] = row["num_warps"]
        return record | dict(key=(row["num_warps"], row["trial"]), resources=resources)
    if identity:
        from ...analysis.source_visits import normal_transport_facts
        from ..control.default_source_cost import _normal_service

        context = options.layout_execution_context
        closure, resource_contract = normal_transport_facts(native, ordinary, row, context)
        physical = _normal_service(native, ordinary, context, options.layout_analytic_resource_fallback_profile, grid)
        if not physical.get("physical_wave_work") or physical.get("normal_scan_services"):
            raise ValueError("unbound-normal-transport-physical-work")
        resources = normal_supply_resources(native, ordinary, row, closure) if needs_residency else None
        if digest(ordinary.str_nodebug()) != identity:
            raise ValueError("changed-normal-priced-transport-input")
        return dict(key=(row["num_warps"], row["trial"]), transport_closure=closure,
                    resource_contract={"resources": resource_contract}, resources=resources,
                    projected={"physical": physical["physical_wave_work"]}, physical_input_sha256=identity)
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
    record = dict(key=(row["num_warps"], row["trial"]), transport_closure=closure["shared_transport"],
                  resource_contract={"resources": closure["resources"]}, resources=resources,
                  projected={"physical": physical["physical_wave_work"]})
    return record


def scenario_estimates(row, grid, profile):
    caps = profile["caps"]
    partitions = profile["partitions"]
    per_visit = "visit_mapping" in row
    if 0 < grid <= caps["compute_units"]:
        # Each active CU gets one CTA, so packed/unpacked register pressure
        # cannot change the number of CTA batches of a launchable kernel.
        # The selected layout still goes through the normal backend.
        warps = row["key"][0]
        local = allocation_for_resources(row["resource_contract"]["resources"])
        if (local.get("available") is not True or not 0 < warps <= caps["max_waves_per_cu"]
                or round_up(local["allocated_bytes"], caps["shared_allocation_bytes_per_cta"]) >
                caps["shared_bytes_per_cu"]):
            raise ValueError("unproven single-CTA launch capacity")
        issue = min(warps, partitions)
        record = dict(issue_partitions=issue, ready_waves=warps, resident_ctas=1,
                      **work_estimate(row, profile, issue, 1, 1, per_visit=per_visit))
        scenarios = {"single-cta-per-cu": record}
        return scenarios, scenarios
    groups = sorted({grid // caps["compute_units"], ceil(grid / caps["compute_units"])})
    capacities = supply(row["resources"], caps, groups, partitions, align_shared_modes=True)
    if not capacities or any(min(pair) <= 0 for pair in capacities.values()):
        # Keep diagnostic transport timing with one CTA. Selection still
        # requires both sets of usable capacity scenarios.
        ready = min(row["key"][0], profile["partitions"])
        diagnostic = work_estimate(row, profile, ready, 1, groups[-1], per_visit=per_visit)
        return {}, dict(rejected="unproven register or LDS residency", diagnostic=diagnostic)
    records = {}
    reused = {}
    for scenario, (issue, ready) in capacities.items():
        ctas = ready // row["key"][0]
        parameters = issue, ctas, scenario[2]
        if parameters not in reused:
            reused[parameters] = work_estimate(row, profile, *parameters, per_visit=per_visit)
        records[scenario] = dict(issue_partitions=issue, ready_waves=ready, resident_ctas=ctas,
                                 **reused[parameters])
    return records, {str(key): score for key, score in records.items()}


def _compare_shared_visits(reference, alternative, baseline, candidate, evidence, minimum):
    from ..control.shared_loop_cost import compare_same_control, compare_visit_prices
    from ...analysis.source_visits import pair_visit_mappings, project_complete_visits

    maps = reference["visit_mapping"], alternative["visit_mapping"]
    if any(not mapping.get("proved") or mapping.get("private_attachments") for mapping in maps):
        return None, "unproved common structured control"
    paired = pair_visit_mappings(*maps) | {"operations": []}

    def typed_dots(arm, mapping):
        matrix = arm["transport_closure"]["scoped_work"]["matrix"]
        return [(mapping["region_map"][dot["control_region"]], dot["service"],
                 dot["lhs_shape"], dot["rhs_shape"], dot["result_shape"]) for dot in matrix["dots"]]

    if typed_dots(reference, maps[0]) != typed_dots(alternative, maps[1]):
        return None, "matrix tile definitions differ across common visits"
    if not baseline or baseline.keys() != candidate.keys():
        return None, "incomparable early residency scenarios"
    costs, issue = {}, {}
    for key, lhs in baseline.items():
        rhs = candidate[key]
        if lhs["replicated_matrix"] or rhs["replicated_matrix"]:
            return None, "unproved replicated matrix issue"
        if any(rhs[name] < lhs[name] for name in ("ready_waves", "issue_partitions", "resident_ctas")):
            return None, "layout lowers runnable wave or CTA capacity"

        def quoted(field):
            return tuple(project_complete_visits(mapping, {region: (data[field][endpoint],) * 2
                            for region, data in row["regions"].items()})
                         for endpoint, (mapping, row) in enumerate(zip(maps, (lhs, rhs), strict=True)))

        name = key if isinstance(key, str) else "/".join(map(str, key))
        costs[name] = quoted("score_ns")
        before, after = quoted("transport_issue_ns")
        issue[name] = {token: (before.get(token, (0., 0.))[0] - after.get(token, (0., 0.))[0],) * 2
                       for token in before.keys() | after.keys()}
    service = compare_same_control(paired, issue, require_unknown=False)
    if not service["admitted"]:
        return None, "unproved independent issue reduction under shared visits"
    price, details = compare_visit_prices(paired, costs, minimum)
    if evidence is not None:
        evidence.update(price=price, shared_visit_comparison=details,
                        transport_module_sha256=[reference["transport_module_sha256"],
                                                 alternative["transport_module_sha256"]],
                        symbolic_visit_prices=any(result.get("gain_scope") == "all-active-visits"
                                                  for result in details.get("scenarios", {}).values()))
    return (price.minimum_speedup, None) if price.qualifies else (None, price.reason)


def compare(reference, alternative, baseline, candidate, *, evidence=None, minimum=MINIMUM_SPEEDUP):
    if "visit_mapping" in reference and "visit_mapping" in alternative:
        return _compare_shared_visits(reference, alternative, baseline, candidate, evidence, minimum)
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
    costs = []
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
        costs.append(("/".join(map(str, key)), previous, following))
    from ...core.cost import WaveCost, compare_costs

    price = compare_costs(WaveCost("transport", tuple((name, before) for name, before, _ in costs)),
                          WaveCost("transport", tuple((name, after) for name, _, after in costs)),
                          minimum_speedup=minimum)
    if evidence is not None:
        evidence["price"] = price
    if not price.qualifies:
        return None, "transport advantage overlaps the dependency and issue envelope"
    return price.minimum_speedup, None


_REPLICA_TRANSPORT = "projected-replicated-matrix-transport"


def _matrix_work(dot, allowed_services=("bf16_f32_16x16x16", "f16_f32_16x16x16")):
    """Typed logical and template work for one native TTGIR dot."""
    fields = ("service", "lhs_shape", "rhs_shape", "result_shape")
    shape = (dot["service"], *(tuple(dot[name]) for name in fields[1:]))
    template = dot["services_per_cta"]
    active = dot["warps_per_cta"]
    wave = dot["services_per_wave"]
    depth = dot["services_per_accumulator"]
    groups = dot["independent_accumulators_per_wave"]
    if (dot.get("available") is not True or dot["service"] not in allowed_services
            or any(type(n) is not int or n <= 0 for n in (template, active, wave, depth, groups))
            or template != active * wave or wave != depth * groups):
        raise ValueError("incomplete independently priced matrix template")
    replica = dot.get("replicated_wave_work")
    logical = template
    if replica is not None:
        active_logical = replica["logical_waves"]
        logical = replica["logical_services_per_cta"]
        mask = replica["output_wave_free_bit_mask"]
        if (type(active_logical) is not int or not 0 < active_logical < active
                or logical != active_logical * wave or replica["unpredicated_services_per_cta"] != template
                or type(mask) is not int or not 0 < mask < active
                or (active_logical << mask.bit_count()) != active
                or replica["canonical_output_waves"] != [warp for warp in range(active) if not warp & mask]):
            raise ValueError("inconsistent matrix replica ownership")
    return shape, logical, template, depth


def _replica_transport_work(projected, profile):
    scope = projected["transport_closure"]["scoped_work"]
    matrix = scope["matrix"]
    if scope["cfg"] or scope["structured_control"] or not matrix["complete"] or not matrix["dots"]:
        raise ValueError("expected complete straight-line matrix and transport work")
    if projected["key"][0] < profile["partitions"]:
        raise ValueError("matrix candidate reduces issue-partition supply")
    if any(dot["service"] != "bf16_f32_16x16x16" for dot in matrix["dots"]):
        raise ValueError("missing typed MMAC issue tariff for replica transport")
    work = [_matrix_work(dot) for dot in matrix["dots"]]
    estimate = work_estimate(projected, profile, profile["partitions"], 1, 1, bound_matrix_replicas=True)
    return work, estimate


def _replica_normal_binding(row, work, load_normal, measure_normal_shared, native):
    normal = load_normal(row)
    if normal is None or not normal.verify() or normal.get_int_attr("ttg.num-warps") != row["num_warps"]:
        raise ValueError("missing ordinary TTGIR for replica transport")
    identity = sha256(normal.str_nodebug().encode()).hexdigest()
    if row.get("physical_input_sha256", identity) != identity:
        raise ValueError("unbound-normal-replica-transport")
    facts = json.loads(native.projected_mmac_replica_facts(normal, False))
    if (facts.get("input_sha256") != identity or facts.get("input_unchanged") is not True
            or facts.get("complete") is not True
            or Counter(_matrix_work(dot) for dot in facts["dots"]) != Counter(work)):
        raise ValueError("ordinary suffix has different typed matrix work")
    shared = measure_normal_shared(normal)
    if type(shared) is not int or shared < 0 or sha256(normal.str_nodebug().encode()).hexdigest() != identity:
        raise ValueError("missing or unstable normal LDS allocation")
    return identity, shared


def try_matrix_replica_transport(baseline, rows, options, grid, native, load, load_normal, measure_normal_shared):
    """Price a strictly stronger single-CTA matrix transport contract."""
    from ...core.cost import MINIMUM_SPEEDUP as ADOPTION_MARGIN, WaveCost, compare_costs
    from ...core.evidence import comparison_evidence

    report = dict(policy=_REPLICA_TRANSPORT, admission=[], scores=[])
    try:
        profile = physical_profile(options)
        if not 0 < prod(grid) <= profile["caps"]["compute_units"]:
            raise ValueError("outside single-CTA-per-CU replica transport scope")
        reference = projection(native, baseline, options, grid, load, needs_residency=False)
        old_work, old = _replica_transport_work(reference, profile)
        if not old["replicated_matrix"]:
            raise ValueError("reference has no proved ownership replicas")
        old_identity, old_shared = _replica_normal_binding(baseline, old_work, load_normal, measure_normal_shared, native)
        if old_shared > profile["caps"]["shared_bytes_per_cu"]:
            raise ValueError("reference normal LDS exceeds CU capacity")
        report["reference"] = dict(normal_sha256=old_identity, normal_shared=old_shared,
                                   logical_and_template_work=old_work, transport_issue_ns=old["transport_issue_ns"],
                                   score_ns=old["score_ns"])
    except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        return dict(report, rejected=str(error))
    for row in rows:
        if row is baseline:
            continue
        score = dict(num_warps=row["num_warps"], trial=row["trial"])
        physical_identity = ({"physical_input_sha256": row["physical_input_sha256"]}
                             if row.get("physical_input_sha256") else {})
        score.update(physical_identity)
        report["scores"].append(score)
        try:
            if row["num_warps"] >= baseline["num_warps"]:
                raise ValueError("candidate does not remove wave supply replicas")
            alternative = projection(native, row, options, grid, load, needs_residency=False)
            new_work, new = _replica_transport_work(alternative, profile)
            if (new["replicated_matrix"] or [d[:2] + d[3:] for d in new_work] != [d[:2] + d[3:] for d in old_work]
                    or any(after[2] > before[2] for before, after in zip(old_work, new_work, strict=True))):
                raise ValueError("no matched replica-free matrix task or accumulator depth differs")
            if new["transport_issue_ns"][1] >= old["transport_issue_ns"][0]:
                raise ValueError("no independent transport issue reduction")
            price = compare_costs(WaveCost(_REPLICA_TRANSPORT, (("shared-transport-envelope", old["score_ns"][0]),)),
                                  WaveCost(_REPLICA_TRANSPORT, (("shared-transport-envelope", new["score_ns"][1]),)),
                                  minimum_speedup=1.0 if physical_identity else ADOPTION_MARGIN)
            score.update(logical_and_template_work=new_work, transport_issue_ns=new["transport_issue_ns"],
                         score_ns=new["score_ns"], conservative_speedup=price.minimum_speedup)
            if not price.qualifies:
                raise ValueError(price.reason)
            normal_identity, normal_shared = _replica_normal_binding(
                row, new_work, load_normal, measure_normal_shared, native)
            if normal_shared > old_shared:
                raise ValueError("candidate increases actual normal LDS allocation")
            score.update(normal_sha256=normal_identity, normal_shared=normal_shared)
            report["admission"].append(comparison_evidence(
                row, _REPLICA_TRANSPORT, price, normal_projection_sha256=normal_identity, **physical_identity))
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
            score["rejected"] = str(error)
    return report


def try_frozen_transport_pool(baseline, rows, options, grid, native, load, *, source=None, lineage=None):
    frozen = []
    candidates = []
    admission = []
    try:
        profile = physical_profile(options)
        grid_ctas = prod(grid)
        if grid_ctas <= 0:
            raise ValueError("invalid transport grid")
        needs_residency = grid_ctas > profile["caps"]["compute_units"]
        visits = None
        if source is not None and lineage and lineage.get("layout_only") is True:
            from ...analysis.source_visits import observe_source_visits

            try:
                visits = observe_source_visits(source, native, options.layout_execution_context,
                                               source_sha256=lineage["source_sha256"])
            except (ValueError, RuntimeError, KeyError):
                pass
        reference = projection(native, baseline, options, grid, load, needs_residency=needs_residency, visits=visits)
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
        physical_identity = ({"physical_input_sha256": row["physical_input_sha256"]}
                             if row.get("physical_input_sha256") else {})
        try:
            alternative = projection(native, row, options, grid, load, needs_residency=needs_residency, visits=visits)
            new, detail = scenario_estimates(alternative, grid_ctas, profile)
            comparison = {}
            speedup, reason = compare(reference, alternative, old, new, evidence=comparison,
                                      minimum=1.0 if physical_identity else MINIMUM_SPEEDUP)
            from ...core.evidence import comparison_evidence

            if "price" in comparison:
                admission.append(comparison_evidence(row, "projected-transport-service", comparison["price"],
                    symbolic_visit_prices=comparison.get("symbolic_visit_prices", False), **physical_identity))
                if comparison.get("shared_visit_comparison"):
                    detail["shared_visit_comparison"] = comparison["shared_visit_comparison"]
            elif reason in {"layout lowers runnable wave or CTA capacity",
                            "no transport issue reduction across the modeled endpoints"}:
                from ...core.cost import WaveCost, compare_costs

                missing = compare_costs(WaveCost("transport", ()), WaveCost("transport", ()))
                admission.append(comparison_evidence(row, "projected-transport-service", missing, rejection=reason,
                                                     **physical_identity))
            if speedup is None:
                detail = dict(detail, rejected=reason)
            else:
                candidates.append((-speedup, key, row))
                detail = dict(detail, predicted_speedup=speedup)
        except (KeyError, RuntimeError, ValueError) as error:
            detail = {"rejected": str(error)}
        frozen.append(dict(key=key, **detail, **physical_identity))
    selected = min(candidates, key=lambda candidate: candidate[:2])[2] if candidates else None
    report = dict(baseline=reference_detail, scores=frozen, admission=admission)
    if reference.get("physical_input_sha256"):
        report["reference_physical_input_sha256"] = reference["physical_input_sha256"]
    return selected, report
