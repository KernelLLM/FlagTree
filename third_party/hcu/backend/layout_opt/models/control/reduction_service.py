"""CTA-local service projections from the ordinary TTGIR physical ledger.

Endpoints describe conditional service scenarios for one invocation. The
caller must establish that the invocations have common control and separately
account for memory, conversion closure, and other uncovered operations.
"""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import fsum, isfinite


_COMBINES = ("reduce_register_combine_wave_groups", "reduce_intra_wave_combine_wave_groups",
             "reduce_cross_wave_combine_wave_groups")
_WORK = (*_COMBINES, "cross_wave_reduce_invocations", "shuffle_wave_words",
         "cta_barriers", "wave_sync_sites", "valu_wave_groups")
_CONTROL = {"scf.for", "scf.if", "scf.while"}
_REDUCE = {"arith.addf", "arith.addi", "arith.mulf", "arith.muli", "arith.maximumf",
           "arith.minimumf", "arith.maxnumf", "arith.minnumf", "arith.maxsi", "arith.minsi",
           "arith.maxui", "arith.minui", "arith.andi", "arith.ori", "arith.xori"}
_DIRECTIONS = ("read", "write")
_ESSENTIAL = ("valu", "shuffle", "lds", "barrier", "wave_sync")
_ZERO = (0., 0.)


def _number(value):
    if type(value) not in (int, float) or not isfinite(value) or value < 0:
        raise ValueError("invalid service quantity")
    return value


def _integer(value):
    if type(value) is not int or value < 0:
        raise ValueError("invalid integer quantity")
    return value


def _sum(values):
    values = tuple(values)
    return None if None in values else fsum(values)


def _add(rows):
    return [_sum(values) for values in zip(*rows, strict=True)]


def _delta(left, right):
    return [None if a is None or b is None else a - b
            for a, b in zip(left, reversed(right), strict=True)]


@lru_cache(maxsize=8)
def _profile(payload):
    config = json.loads(payload)
    hw = config["hardware_profile"]
    size = _integer(hw["wave_size"])
    partitions = _integer(config["compute_partitioning"]["count"])
    if hw["target"] != "gfx936" or size != 64 or not partitions:
        raise ValueError("unsupported physical profile")

    def param(name, domain, unit):
        row = hw["parameters"][name]
        if (row["domain"], row["unit"]) != (domain, unit) or not _number(row["value"]):
            raise ValueError("invalid service parameter")
        return row["value"]

    def tariff(row):
        issue, done = (_number(row[k]) for k in ("issue_ns", "completion_ns"))
        if not issue or not done:
            raise ValueError("invalid exchange tariff")
        return issue, max(issue, done)

    exchange = config["layout_exchange"]
    lds = {(r["direction"], r["lane_bytes"], r["bank_rounds"]): tariff(r) for r in exchange["lds"]}
    wave = {r["mechanism"]: tariff(r) for r in exchange["wave"]}
    if len(lds) != len(exchange["lds"]) or len(wave) != len(exchange["wave"]):
        raise ValueError("ambiguous exchange tariffs")
    resources = hw["resources"]
    names = ("shared_bytes_per_cu", "shared_allocation_bytes_per_cta", "max_ctas_per_cu",
             "max_waves_per_cu", "max_threads_per_cta")
    caps = {name: _integer(resources[name]["value"]) for name in names}
    if not all(caps.values()):
        raise ValueError("invalid device capacity")
    barrier = param("barrier_latency", "CTA", "ns")
    measured_waves = hw["parameters"]["barrier_latency"].get("conditions", {}).get("measured_waves", ())
    return dict(size=size, partitions=partitions, caps=caps, lds=lds, wave=wave,
                link=param("shared_bandwidth", "CU", "byte/ns"), barrier=barrier,
                measured_waves=measured_waves, identity=sha256(payload.encode()).hexdigest())


def _shared(resources, profile, width):
    caps = profile["caps"]
    quantum, capacity = caps["shared_allocation_bytes_per_cta"], caps["shared_bytes_per_cu"]
    ceiling = min(caps["max_ctas_per_cu"], caps["max_waves_per_cu"] // width)
    thresholds = {str(n): capacity // (n * quantum) * quantum for n in range(1, ceiling + 1)}
    plan = resources.get("shared_plan", {})
    scenarios = {}
    if (plan.get("schema") == "early-shared-scenarios-v1" and plan.get("available") is True
            and plan.get("alternatives_are_additive") is False and plan.get("passes_executed") == 0):
        for row in plan["scenarios"]:
            name = row["name"]
            allocated = _integer(row["allocated_bytes"])
            live = _integer(row["peak_live_bytes"])
            if name in scenarios or live > allocated:
                raise ValueError("invalid shared allocation scenario")
            rounded = (allocated + quantum - 1) // quantum * quantum
            scenarios[name] = dict(bytes=allocated, peak_live_bytes=live, rounded_bytes=rounded,
                                   cta_ceiling=min(ceiling, capacity // rounded) if rounded else ceiling)
    envelope = {key: [min(row[key] for row in scenarios.values()), max(row[key] for row in scenarios.values())]
                if scenarios else [None, None]
                for key in ("bytes", "peak_live_bytes", "rounded_bytes", "cta_ceiling")}
    return dict(scenarios=scenarios, envelope=envelope, thresholds_bytes=thresholds,
                scope="static-allocator-alternatives-and-shared-cta-ceiling")


def _sites(graph, work):
    """Identify local physical shapes independently of native op numbering."""
    nodes = {n["id"]: n for n in graph["nodes"]}
    types = {v["id"]: v["type"] for v in graph["values"]}
    children = defaultdict(list)
    for block in graph["blocks"]:
        children[block["parent_operation"]].append(block)
    entry, = (n["id"] for n in nodes.values() if n["operation"] == "tt.func")
    function, = {region.split("/", 1)[0] for region in work}
    plan = graph["resources"].get("shared_plan", {})
    current = next((r for r in plan.get("scenarios", ()) if r["name"] == "current_attributes"), {})
    scratch = {r["operation"]: [r["offset"], r["bytes"]] for r in current.get("scratch_requests", ())
               if r["exclusive_while_operation_executes"] is True}
    sites = {}

    def types_of(node):
        return [[types[i] for i in node[k]] for k in ("inputs", "outputs")]

    def reduction(node):
        if len(children[node["id"]]) != 1:
            return None
        body = children[node["id"]][0]
        names = [nodes[i]["operation"] for i in body["operations"]]
        if len(names) != 2 or names[0] not in _REDUCE or names[1] != "tt.reduce.return":
            return None
        combine, finish = (nodes[i] for i in body["operations"])
        if (len(body["arguments"]) != 2 or combine["inputs"] != body["arguments"]
                or finish["inputs"] != combine["outputs"] or len(combine["outputs"]) != 1
                or types[combine["outputs"][0]] not in {"f16", "bf16", "f32", "i32", "i64", "f64"}):
            return None
        return [node["integer_attributes"]["axis"], types_of(node), names[0], types_of(combine)]

    def walk(owner, stem):
        block_indices = defaultdict(int)
        for block in children[owner]:
            index = block["region_index"]
            region = f"{stem}/{index}.{block_indices[index]}"
            block_indices[index] += 1
            row = sites[region] = dict(reductions=[], reduction_scratch=[], conversions=[], other_local=False)
            row["requires_work"] = any(nodes[i]["operation"] not in {"scf.yield", "tt.return"}
                                       for i in block["operations"])
            row["conversion_only"] = row["requires_work"] and all(
                nodes[i]["operation"] in {"ttg.convert_layout", "scf.yield", "tt.return"}
                for i in block["operations"])
            control = 0
            for oid in block["operations"]:
                node = nodes[oid]
                name = node["operation"]
                if name in _CONTROL:
                    walk(oid, f"{region}/{name}.{control}")
                    control += 1
                elif name == "tt.reduce":
                    row["reductions"].append(reduction(node))
                    row["reduction_scratch"].append(scratch.get(oid))
                elif name == "ttg.convert_layout":
                    row["conversions"].append([types_of(node), scratch.get(oid)])
                elif (name.startswith(("ttg.local", "tle.", "amdgpu.", "hcug.lds"))
                      or name in {"tt.scan", "tt.gather", "tt.dot", "tt.histogram", "gpu.barrier"}
                      or any(", 3>" in types[i] or "!ttg.memdesc" in types[i] for i in node["inputs"])):
                    row["other_local"] = True

    walk(entry, function)
    if work.keys() - sites.keys():
        raise ValueError("physical region outside graph")
    return sites


def _lds(ledger, direction, profile, ready):
    totals = {k: _number(ledger[k]) for k in ("issued_lane_bytes", "wave_packets",
              "known_bank_rounds", "unknown_bank_wave_packets")}
    classes = {}
    for row in ledger["packet_classes"]:
        size, rounds = (_integer(row[k]) for k in ("lane_bytes", "bank_rounds"))
        key = size, rounds
        if not size or key in classes:
            raise ValueError("invalid LDS packet class")
        classes[key] = _number(row["wave_packets"])
    if ([totals[k] for k in ("wave_packets", "known_bank_rounds", "unknown_bank_wave_packets")]
        != [fsum(classes.values()), fsum(v * b for (_, b), v in classes.items()),
            fsum(v for (_, b), v in classes.items() if not b)]):
        raise ValueError("inconsistent LDS ledger")

    priced = {key: profile["lds"].get((direction, *key)) for key, count in classes.items() if count}
    issue = fsum(classes[key] * rate[0] for key, rate in priced.items() if rate) / ready
    serial = _sum(classes[key] * rate[1] if rate else None for key, rate in priced.items())
    link = totals["issued_lane_bytes"] / profile["link"]
    # Packet issue and link bytes describe one demand. Keep each constraint
    # once, including when combining reads and writes on the common LDS link.
    return totals, [max(link, issue), None if serial is None else max(link, serial)], issue, link, classes


def _region(work, sites, profile, width):
    counts = {k: _number(work[k]) for k in _WORK}
    ready = min(profile["partitions"], width)
    service = dict(valu=[_number(work["valu_ns_cu"])] * 2)
    issue, link = [], []
    packets = {}
    for direction in _DIRECTIONS:
        key = "lds_" + direction
        count, service[key], packet_floor, link_floor, classes = _lds(work[key], direction, profile, ready)
        counts.update({f"{key}_{name}": value for name, value in count.items()})
        packets[direction] = {f"{size}/{rounds}": count for (size, rounds), count in sorted(classes.items())}
        issue.append(packet_floor)
        link.append(link_floor)
    service["lds"] = [max(fsum(issue), fsum(link)), _sum(service["lds_" + d][1] for d in _DIRECTIONS)]
    words = counts["shuffle_wave_words"]
    primitives = [profile["wave"].get(name) for name in ("dpp", "ds_swizzle", "ds_bpermute")]
    alu = profile["wave"].get("lane_alu")
    reduce = sites["reductions"]
    # DPP can fuse the exchange with a counted VALU instruction. The
    # serialized scenario uses the existing primitive and index prices.
    shuffle_max = (words * (max(p[1] for p in primitives) + alu[1])
                   if reduce and all(reduce) and not sites["other_local"] and all(primitives) and alu else None)
    service["shuffle"] = [0., shuffle_max] if words else list(_ZERO)
    barriers = counts["cta_barriers"]
    barrier = barriers * profile["barrier"]
    service["barrier"] = ([barrier, barrier] if not barriers or width in profile["measured_waves"]
                          else [0., None])
    service["wave_sync"] = [0., None] if counts["wave_sync_sites"] else list(_ZERO)
    resources = ("valu", "shuffle", "lds")
    sync = [service["barrier"], service["wave_sync"]]
    upper = [service[k][1] for k in resources]
    service["concurrent"] = _add([[max(service[k][0] for k in resources),
                                   None if None in upper else max(upper)], *sync])
    service["serial"] = _add([*(service[k] for k in resources), *sync])
    return dict(work=counts, service_ns=service, lds_packets=packets, sites=sites)


def observe(graph, work, payload, width):
    """Read projected work and allocator alternatives from one verified arm."""
    if not work or graph.get("available") is not True:
        return None
    try:
        profile = _profile(payload)
        if (graph["num_warps"] != width or graph["wave_size"] != profile["size"]
                or not 0 < _integer(width) * profile["size"] <= profile["caps"]["max_threads_per_cta"]):
            return None
        sites = _sites(graph, work)
        regions = {key: _region(row, sites[key], profile, width) for key, row in work.items()}
        shared = _shared(graph["resources"], profile, width)
    except (ArithmeticError, AttributeError, KeyError, TypeError, ValueError):
        return None
    return dict(regions=regions, width=width, shared=shared, profile_sha256=profile["identity"],
                required=sorted(r for r, v in sites.items() if v["requires_work"]))


def _paired_region(a, b, same_width):
    left, right = a["service_ns"], b["service_ns"]
    work = {key: a["work"][key] - b["work"][key] for key in a["work"]}
    prices = {key: _delta(left[key], right[key]) for key in left}
    sites = a["sites"], b["sites"]
    same_reduction = (same_width and not any(s["other_local"] for s in sites)
                      and sites[0]["reductions"] == sites[1]["reductions"]
                      and bool(sites[0]["reductions"]) and all(sites[0]["reductions"])
                      and all(not work[k] for k in (*_COMBINES, "cross_wave_reduce_invocations")))
    same_scratch = (sites[0]["reduction_scratch"] == sites[1]["reduction_scratch"]
                    and sum(map(bool, sites[0]["reduction_scratch"]))
                    == a["work"]["cross_wave_reduce_invocations"] > 0)
    # A matched simple reduction has a common scratch and shuffle lowering
    # at this width. Equal count alone cannot match an unpriced bank class.
    cancelled = []
    if same_reduction:
        for key in ("shuffle", "lds_read", "lds_write"):
            fields = [k for k in work if k.startswith(key)]
            if (left[key][0] != 0 or left[key][1] != 0) and all(work[k] == 0 for k in fields) and (
                    key == "shuffle" or same_scratch and a["lds_packets"][key[4:]] == b["lds_packets"][key[4:]]):
                prices[key] = list(_ZERO)
                cancelled.append(key)
        if all(prices[k] == list(_ZERO) for k in ("lds_read", "lds_write")):
            prices["lds"] = list(_ZERO)
    prices["serial"] = _add([prices[k] for k in _ESSENTIAL])

    def extreme(values, fn):
        return None if None in values else fn(values)

    # The difference of shared max projections lies between the smallest
    # and largest component differences under the same overlap scenario.
    resource_bounds = [prices[k] for k in ("valu", "shuffle", "lds")]
    bound = [extreme([v[i] for v in resource_bounds], fn) for i, fn in enumerate((min, max))]
    coupled = _add([bound, prices["barrier"], prices["wave_sync"]])
    endpoints = [fn([v for v in ends if v is not None], default=None)
                 for ends, fn in zip(zip(prices["concurrent"], coupled, strict=True), (max, min), strict=True)]
    if None in endpoints or endpoints[0] <= endpoints[1]:
        prices["concurrent"] = endpoints
    packet_delta = {}
    for side in _DIRECTIONS:
        lhs, rhs = a["lds_packets"][side], b["lds_packets"][side]
        packet_delta[side] = {k: lhs.get(k, 0) - rhs.get(k, 0) for k in sorted(lhs.keys() | rhs.keys())}
    return dict(work_delta=work, service_delta_ns=prices, lds_packet_delta=packet_delta,
                common_reduction_components=cancelled,
                conversion_inventory_changed=sites[0]["conversions"] != sites[1]["conversions"])


def pair(left, right):
    """Reference minus candidate for the caller's established common visits."""
    if not left or not right or left["profile_sha256"] != right["profile_sha256"]:
        return None
    same_width = left["width"] == right["width"]
    left_regions, right_regions = left["regions"], right["regions"]
    regions = {r: _paired_region(left_regions[r], right_regions[r], same_width)
               for r in sorted(left_regions.keys() & right_regions.keys())}
    unmatched = dict(reference=sorted(left_regions.keys() - right_regions.keys()),
                     candidate=sorted(right_regions.keys() - left_regions.keys()))
    a, b = left["shared"]["envelope"], right["shared"]["envelope"]
    shared = {k: _delta(a[k], b[k]) for k in a}
    modes = left["shared"]["scenarios"].keys() & right["shared"]["scenarios"].keys()
    shared["matched_scenarios"] = {m: {k: left["shared"]["scenarios"][m][k] -
                                         right["shared"]["scenarios"][m][k] for k in a} for m in sorted(modes)}
    shared["envelopes"] = dict(reference=a, candidate=b)
    shared["thresholds_bytes"] = left["shared"]["thresholds_bytes"] if same_width else {}
    return dict(regions=regions, shared=shared, same_width=same_width, unmatched_regions=unmatched,
                unpriced_conversion_regions=sorted(r for r, row in regions.items()
                                                  if row["conversion_inventory_changed"]))
