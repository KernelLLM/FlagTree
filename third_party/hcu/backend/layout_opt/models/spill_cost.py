"""Compare executable scratch traffic scenarios derived from ordinary TTGIR."""

from collections import defaultdict
from bisect import bisect_right
from math import ceil, prod


SPILL_MODES = ("none", "packed-plan", "unpacked-plan")
SPILL_STRESS = "unpacked-observed-values"
_WORDS = ("packed_words", "unpacked_words")
_PACKETS = "normal-ssa-allocation-sites-v1"


def _groups(pressure, operation_regions, sites):
    groups, alias = {}, {}
    for value in pressure["footprints"]:
        vid, gid = value["value"], value["alias_group"]
        alias[vid] = gid
        loop = value.get("loop_slice_home")
        home = tuple(loop[name] for name in ("entry", "backedge")) if loop else ()
        if not value["materialized_tensor"] and not home:
            continue
        definition = value["definition_operation"]
        if home and any(str(op) not in operation_regions or op not in sites for op in home):
            continue
        if not home and str(definition) not in operation_regions:
            continue
        group = groups.setdefault(gid, dict(definitions=set(), uses=set(), loop_home=(),
                                            packed_words=0, unpacked_words=0))
        if home:
            group["loop_home"] = home
        else:
            group["definitions"].add(definition)
        group["uses"].update(op for op in value["use_operations"] if str(op) in operation_regions)
        for key in _WORDS:
            group[key] = max(group[key], value[key])
    for group in groups.values():
        # Pure view forwarding performs no separate scratch load.
        group["uses"].difference_update(group["definitions"])
        group["uses"] = sorted(group["uses"])
        group["stores"] = group["loop_home"] or tuple(sorted(group["definitions"])[:1])
    return {gid: group for gid, group in groups.items() if group["stores"] and group["uses"]}, alias


def _spill_words(groups, assigned, operation_regions, repeats):
    result = defaultdict(lambda: {"store": 0, "reload": 0})
    for gid, words in sorted(assigned.items()):
        group = groups[gid]
        for site in group["stores"]:
            result[operation_regions[str(site)]]["store"] += words
        for use in group["uses"]:
            result[operation_regions[str(use)]]["reload"] += words * repeats.get((use, gid), 1)
    return dict(result)


def _packet_words(value, count):
    bits = value["element_bits"]
    return ceil(count * bits / 32), count * ceil(bits / 32)


def _packet_requirements(sites, dots, footprints, aliases):
    """Find physically addressable temporary register fragments at typed uses."""
    reserves, reads = {}, {}
    for oid, site in sites.items():
        inputs, outputs = site["reads"], site["writes"]
        repetitions = [1] * len(inputs)
        if site["pointwise_packets"]:
            # A verified same-ownership elementwise op consumes one element
            # of each tensor and can write this result before the next element.
            sizes = [1] * (len(inputs) + len(outputs))
        else:
            dot = dots.get(oid)
            groups = dot.get("operand_register_groups") if dot else None
            if not groups or len(inputs) != 3 or len(outputs) != 1:
                continue
            m, n, k = (groups[key] for key in ("m_repetitions", "n_repetitions", "k_groups"))
            batch, lane_k = (groups[key] for key in ("batch_repetitions", "elements_per_group"))
            tile_m, tile_n, _ = dot["instruction_tile"]
            acc = tile_m * tile_n // 64
            expected = (batch*m*k*lane_k, batch*n*k*lane_k, batch*m*n*acc, batch*m*n*acc)
            slots = [footprints[vid] for vid in inputs + outputs]
            if (tile_m * tile_n % 64 or not acc or
                    any(not row["uniform"] and row["unique_register_elements"] != elements
                        for row, elements in zip(slots, expected, strict=True))):
                continue
            # Match the normal HCU lowering's [batch, M, N, K] loops.
            # Spilled A/B groups can be re-read on another accumulator chain.
            sizes = [lane_k, lane_k, acc, acc]
            repetitions = [n, m, 1]
        reserve = {}
        for vid, elements in zip(inputs + outputs, sizes, strict=True):
            gid, footprint = aliases[vid], footprints[vid]
            words = _packet_words(footprint, min(elements, footprint["unique_register_elements"]))
            reserve[gid] = tuple(map(max, reserve.get(gid, (0, 0)), words))
        reserves[oid] = reserve
        for vid, count in zip(inputs, repetitions, strict=True):
            key = oid, aliases[vid]
            reads[key] = max(reads.get(key, 0), count)
    return reserves, reads


def _frequency_factors(controls, regions):
    ordinals, loops = defaultdict(int), {}
    for row in controls:
        parent, kind = row["region"], row["kind"]
        ordinal = ordinals[parent]
        ordinals[parent] += 1
        if kind in ("scf.for", "scf.while"):
            loops[f"{parent}/{kind}.{ordinal}/0.0"] = row.get("exact_trips")
    weights = {}
    for region in regions:
        known = [count for stem, count in loops.items()
                 if region == stem or region.startswith(stem + "/")]
        weights[region] = (sum(count is None for count in known),
                           prod(count for count in known if count is not None))
    return weights


def _traffic_priority(gid, group, regions, weights, tariff, repeats):
    stages = [(site, "store", 1) for site in group["stores"]]
    stages += [(use, "reload", repeats.get((use, gid), 1)) for use in group["uses"]]
    cost = defaultdict(float)
    for site, phase, packets in stages:
        power, visits = weights[regions[str(site)]]
        if visits:
            cost[power] += visits * packets * tariff["dependent"][phase]
    if not cost:
        return -1, ()
    degree = max(cost)
    return degree, tuple(cost[power] for power in range(degree, -1, -1))


def _same_block_next_use(group, site, sites):
    at = sites.get(site)
    if at is None:
        return 0
    sequence = group["uses"]
    for use in sequence[bisect_right(sequence, site):]:
        if use in sites and sites[use]["block"] == at["block"]:
            return use - site
    return 1 + len(sites)


def _allocate(points, groups, capacity, index, priority, sites):
    key = _WORDS[index]
    assigned = {}
    for point, released in points:
        needed = point[key] - capacity
        if needed <= 0:
            continue
        for gid, maximum in released.items():
            needed -= min(assigned.get(gid, 0), maximum[index])
        if needed <= 0:
            continue
        site = point["operation"]
        order = sorted(released, key=lambda gid: (*priority[gid],
                                                 -_same_block_next_use(groups[gid], site, sites),
                                                 -released[gid][index], gid))
        for gid in order:
            if needed <= 0:
                break
            previous = assigned.get(gid, 0)
            extra = min(needed, max(0, released[gid][index] - previous))
            if extra > 0:
                assigned[gid] = previous + extra
                needed -= extra
    missing = max((point[key] - capacity - sum(min(assigned.get(gid, 0), words[index])
                                              for gid, words in released.items())
                   for point, released in points), default=0)
    return assigned, max(0, missing)


def _pressure_by_region(points, operation_regions, capacity):
    output = defaultdict(lambda: [0, 0, 0, 0])
    for point, released in points:
        values = output[operation_regions[str(point["operation"])]]
        for index, field in enumerate(_WORDS):
            excess = max(0, point[field] - capacity)
            intrinsic_uncovered = max(0, excess - sum(words[index] for words in released.values()))
            values[index] = max(values[index], excess)
            values[index + 2] = max(values[index + 2], intrinsic_uncovered)
    return {key: values for key, values in output.items() if any(values)}


def compare_uncovered_pressure(reference, candidate, maps):
    """Compare per-lane pressure limits by corresponding source visit."""
    arms = []
    for work, mapping in zip((reference, candidate), maps, strict=True):
        mapped = defaultdict(lambda: [0, 0, 0, 0])
        for region, values in work["pressure_by_normal_region"].items():
            visits = mapping["region_map"].get(region)
            if not visits:
                return dict(nonincrease=False, reason="unbound-normal-pressure-region", region=region)
            for visit in visits:
                token = visit["token"]
                mapped[token] = list(map(max, mapped[token], values))
        arms.append(mapped)
    old, new = arms
    changes = {token: [b - a for a, b in zip(old[token], new[token], strict=True)]
               for token in old.keys() | new.keys()}
    return dict(nonincrease=all(max(row) <= 0 for row in changes.values()),
                candidate_minus_reference_words=changes,
                fields=("packed_excess", "unpacked_excess", "packed_intrinsic_uncovered", "unpacked_intrinsic_uncovered"))


def observe_spill_work(pressure, operation_regions, capacity, *, controls=(), tariff=None, dots=()):
    """Allocate observed dwords with typed temporary fragments and scratch homes.

    Always retain the zero-scratch endpoint. The virtual plan assumes no
    backend-only temporaries and never assigns scratch to an unknown effect.
    """
    sites = ({site["operation"]: site for site in pressure["allocation_sites"]}
             if pressure.get("allocation_site_schema") == _PACKETS else {})
    footprints = {row["value"]: row for row in pressure["footprints"]}
    groups, alias = _groups(pressure, operation_regions, sites)
    required_fragments, repeats = _packet_requirements(sites, {row["operation"]: row for row in dots}, footprints, alias)
    points, touched = [], set()
    blocked_sites = {}
    for point in pressure["live_points"]:
        oid = point["operation"]
        if str(oid) not in operation_regions or point["unpacked_words"] <= capacity:
            continue
        active = {}
        for vid in point["live_values"]:
            gid = alias[vid]
            if gid in groups:
                words = tuple(min(footprints[vid][field], groups[gid][field]) for field in _WORDS)
                active[gid] = tuple(map(max, active.get(gid, (0, 0)), words))
        touched.update(active)
        reserve = required_fragments.get(oid)
        releases = {}
        for gid, words in active.items():
            group = groups[gid]
            in_use = oid in group["uses"] or oid in group["stores"] or oid in group["definitions"]
            kept = reserve.get(gid, words) if in_use and reserve is not None else words if in_use else (0, 0)
            free = tuple(max(0, a - b) for a, b in zip(words, kept, strict=True))
            if any(free):
                releases[gid] = free
        if any(point[field] - capacity > sum(words[index] for words in releases.values())
               for index, field in enumerate(_WORDS)):
            name = sites.get(oid, {}).get("name", "untyped")
            blocked_sites[name] = blocked_sites.get(name, 0) + 1
        points.append((point, releases))
    weights = _frequency_factors(controls, set(operation_regions.values()))
    if tariff is None:
        tariff = {"dependent": {"store": 1., "reload": 1.}}
    priority = {gid: _traffic_priority(gid, groups[gid], operation_regions, weights, tariff, repeats)
                for gid in touched}
    packed, low_missing = _allocate(points, groups, capacity, 0, priority, sites)
    unpacked, high_missing = _allocate(points, groups, capacity, 1, priority, sites)
    stress = {gid: groups[gid]["unpacked_words"] for gid in touched}
    return dict(
        scenarios={
            "none": {},
            "packed-plan": _spill_words(groups, packed, operation_regions, repeats),
            "unpacked-plan": _spill_words(groups, unpacked, operation_regions, repeats),
            SPILL_STRESS: _spill_words(groups, stress, operation_regions, repeats),
        },
        packed_tensor_groups=len(packed), unpacked_tensor_groups=len(unpacked),
        observed_stress_tensor_groups=len(stress),
        packed_unaccounted_pressure_words=low_missing, unpacked_unaccounted_pressure_words=high_missing,
        pressure_by_normal_region=_pressure_by_region(points, operation_regions, capacity),
        unresolved_site_kinds=blocked_sites, fragmented_typed_sites=len(required_fragments),
        retained_scalar_or_uniform_constants=sum(row.get("uniform", False) for row in footprints.values()),
        loop_carried_groups=sum(bool(group["loop_home"]) for group in groups.values()),
        dynamic_traffic_per_normal_region=True, includes_hidden_backend_values=False,
        is_hardware_spill_count=False,
    )


def price_spill_words(work, width, partitions, tariff, overlap):
    """Use scalar 4B private instructions per lane, issued as Wave64 groups."""
    if not work:
        return 0., 0.
    saturated, dependent = (_wave_service(work, tariff[endpoint]) for endpoint in ("issue", "dependent"))
    if overlap == "serial-ready":
        return dependent * ceil(width / partitions), dependent
    return saturated * width / partitions, min(saturated, dependent)


def _wave_service(work, tariff):
    return work["store"] * tariff["store"] + work["reload"] * tariff["reload"]
