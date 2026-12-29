"""Price exposed LDS operand reads including address work and VALU overlap."""
from collections import Counter
import json
from math import prod

from ..control.default_source_cost import _normal_service
from ...policy.nonmatrix_width import _count, _positive, _require, _work
from ...core.identity import ordinary_event_identity
from ...policy.width_cost import inventory


def _verify(proof):
    _require(len(proof) == 16 and all(_count(v) for v in proof), "incomplete LDS geometry")
    k, n, vec, per, phases, descriptors, writers, lane, stores, wa, wb, readers, size, loads, ra, rb = proof
    _require(vec * 2 == lane == 16 and phases > 1 and phases * vec == n and k >= per * phases
             and all(not (x & (x - 1)) for x in (k, n, per)) and wb == wa and rb < ra and size == 2,
             "unsupported packet geometry")


def _observe(module, desc, options, grid, native, measure, profile):
    width = options.num_warps
    key = ordinary_event_identity(module, desc)
    _require(module.get_int_attr("ttg.num-warps") == width and module.get_int_attr("ttg.num-ctas") == 1,
             "changed workgroup")
    ctx = options.layout_execution_context
    closure = json.loads(native.analyze_current_layout_transport_closure(module, ctx))
    service = _normal_service(native, module, ctx, options.layout_analytic_resource_fallback_profile, grid)
    arm = inventory(width, measure(module), service, closure, grid, profile)
    _require(arm["program"] and arm["shared"] and arm["peak"] == arm["resident"] == 1 and not closure["issues"],
             "incomplete or competing MMAC work")
    geometry = json.loads(native.projected_mmac_replica_facts(module, True))
    pressure = geometry["encoded_register_pressure"]
    _require(geometry["available"] and geometry["complete"] and geometry["input_unchanged"]
             and geometry["input_sha256"] == key["normal_sha256"] and pressure["available"]
             and not pressure["unknown_values"] and not geometry["backend_lowering_calls"]
             and ordinary_event_identity(module, desc) == key, "missing bound MMAC pressure")
    requests = service["projected_memory_request_bounds"]["operations"]
    work = service["physical_wave_work"]["per_control_region_invocation"]
    return dict(key, arm=arm, work=work, requests=requests, routes=closure["conversion_routes"],
                pressure=pressure, dots=geometry["dots"])


def _classes(term, lanes):
    result = Counter()
    _require(not _count(term["unknown_bank_wave_packets"]), "unknown LDS conflicts")
    for packet in term["packet_classes"]:
        key = (_count(packet["lane_bytes"]), _count(packet["bank_rounds"]))
        _require(all(key), "missing LDS geometry")
        result[key] += _count(packet["wave_packets"])
    _require(sum(result.values()) == _count(term["wave_packets"])
             and sum(n * k[0] * lanes for k, n in result.items()) == _count(term["issued_lane_bytes"])
             and sum(n * k[1] for k, n in result.items()) == _count(term["known_bank_rounds"]),
             "unbound LDS packet classes")
    return result


def _regional(a, b, profile, grid, width, proof):
    # Hold non-LDS demand and all write traffic fixed, even on the epilogue.
    _require({**a, "lds_read": None} == {**b, "lds_read": None}, "different non-read work")
    lanes = _count(profile["caps"]["wave_size"])
    nw = _classes(a["lds_write"], lanes)
    before, after = (_classes(z["lds_read"], lanes) for z in (a, b))
    size, packets, ra, rb = proof[-4:]
    changed = before[size, ra] - after[size, ra]
    _require(changed >= 0 and changed % (packets * width) == 0
             and before - after == Counter({(size, ra): changed})
             and after - before == Counter({(size, rb): changed}), "not an isolated operand read")
    if not changed:
        _require(not nw.get((proof[7], proof[9])), "unpaired address work")
        return None
    old = profile["lds"]["read", size, ra]
    new = profile["lds"]["read", size, rb]
    _require(all(_positive(new[j]) <= _positive(old[j]) for j in ("issue_ns", "completion_ns")),
             "a measured packet tariff increases")
    p = profile["parameters"]
    slots = min(width, _count(profile["partitions"]))
    active = min(prod(grid), _count(profile["caps"]["compute_units"]))
    valu = _work(a["valu_ns_cu"])
    common = (valu + _count(a["unclassified_scalar_wave_groups"]) * lanes /
              _positive(p["local_compute_rate"]) + _count(a["cta_barriers"]) * _work(p["barrier_latency"]) +
              _count(a["global_wave_packets"]) * _positive(p["global_batch_interval"]) +
              _count(a["global_payload_bytes"]) * active / _positive(p["global_bandwidth"]))
    rate = _positive(p["shared_bandwidth"])
    # Use the larger of measured issue and payload capacity as the base.
    # For scalar reads only, average perfectly hidden conflicts with a
    # serialized bank service. Both sides pay for every logical packet.
    def service(counts, direction):
        total = 0.
        for (lane, rounds), count in counts.items():
            interval = _positive(profile["lds"][direction, lane, rounds]["issue_ns"]) / slots
            payload = lane * lanes / rate
            if direction == "read" and lane == size:
                payload *= (1 + rounds) / 2
            total += count * max(interval, payload)
        return total

    base = common + service(nw, "write")
    # Budget a lane operation for each changed scalar read or aligned
    # store. Count every matching store, including possible aliases.
    stores = nw[proof[7], proof[9]]
    extra = (changed + stores) * _positive(profile["wave"]["lane_alu"]["issue_ns"]) / slots
    # Bound the saving when vector work can issue while the affected
    # reads are in flight. Assign the whole region's existing vector
    # budget to these reads only. This is a conservative overlap scenario,
    # not a claim about instruction scheduling. Keep the serial baseline
    # and charge new address instructions in full. The penalty vanishes
    # when even the faster reads already cover that vector budget.
    prior = service({(size, ra): changed}, "read")
    revised = service({(size, rb): changed}, "read")
    _require(prior >= revised, "increasing scalar service")
    hidden = min(valu, prior) - min(valu, revised)
    return (base + service(before, "read"), base + service(after, "read") + extra + hidden,
            changed, stores, extra)


def _compare(x, y, grid, profile, proof):
    _verify(proof)
    _require(all(x[k] == y[k] for k in ("arm", "requests", "routes", "pressure"))
             and x["work"].keys() == y["work"].keys(), "global, resource or matrix drift")
    width = x["arm"]["width"]
    matrix = sum(_count(row[-1]) for row in x["arm"]["program"]) * _positive(profile["matrix_ns"])
    _require(len(x["dots"]) == len(y["dots"]) == proof[11] == len(x["arm"]["program"]),
             "incomplete dot coverage")
    for lhs, rhs in zip(x["dots"], y["dots"]):
        a, b = (v["observed_operand_supply"] for v in (lhs, rhs))
        _require(a["lhs"] == b["lhs"] and lhs["rhs_shape"] == rhs["rhs_shape"] == proof[:2]
                 and dict(lhs, observed_operand_supply=None) == dict(rhs, observed_operand_supply=None),
                 "changed MMAC mapping")
        for value, count in ((a["rhs"], proof[14]), (b["rhs"], proof[15])):
            read = value["read"]
            _require(read["available"] and [read["lane_bytes"], read["packets_per_wave"],
                                            read["logical_bank_rounds"]] == [*proof[12:14], count],
                     "inconsistent operand packet proof")
    prices = {}
    for region, a in x["work"].items():
        price = _regional(a, y["work"][region], profile, grid, width, proof)
        if price:
            prices[region] = price
    _require(prices and sum(v[2] for v in prices.values()) == width * proof[11] * proof[13]
             and sum(v[3] for v in prices.values()) >= width * proof[6] * proof[8],
             "unaccounted LDS instructions")
    # Dot use can be outside the region that loads its fragment. Charge
    # the complete static matrix body against each affected region.
    minimum = min((a + matrix) / _positive(b + matrix) for a, b, *_ in prices.values())
    return dict(prices=prices, serial_matrix=matrix, minimum=minimum)


def price(pair, desc, options, grid, native, measure, profile, proof):
    args = desc, options, grid, native, measure, profile
    return _compare(_observe(pair[0], *args), _observe(pair[1], *args), grid, profile, proof)
