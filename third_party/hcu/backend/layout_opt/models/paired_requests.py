"""Couple non-matrix request bounds on one unchanged logical TTGIR visit."""

from hashlib import sha256
import json
from math import isfinite
import re

from ..analysis.control_pairing import STAGE
from ..core.cost import DEFAULT_ADMISSION
from .control.addressing import ACCESS_OPS, inventory, pair_accesses
from .control.memory_bounds import _groups, paired_bounds, request_bounds


_WIDTH = "ttg.num-warps"
_WIDTH_TEXT = re.compile(r'(?<!\\)"ttg\.num-warps" = (\d+) : i32')


def _logical_inventory(graph, text, width):
    """Ignore only the verified module width in the logical access signature."""
    header, = re.finditer(r"^module attributes \{[^\n]+\} \{$", text, re.MULTILINE)
    shape, = _WIDTH_TEXT.finditer(header[0])
    root, = [n for n in graph["nodes"] if n["operation"] == "builtin.module"]
    attrs = root["integer_attributes"]
    if int(shape[1]) != width or attrs[_WIDTH] != width:
        raise ValueError("unbound logical module width")
    start, end = shape.span(1)
    start, end = header.start() + start, header.start() + end
    logical_text = text[:start] + "1" + text[end:]
    logical_root = dict(root, integer_attributes=attrs | {_WIDTH: 1})
    logical_graph = dict(graph, nodes=[logical_root if node is root else node for node in graph["nodes"]])
    return inventory(logical_graph, logical_text, normal=True)


def _population_bounds(row, receipt, activity):
    lower, upper = row["active"]
    if "window" in row:
        window = row["window"]
        lower = max(lower, window["must"][1] - window["must"][0])
        upper = min(upper, window["may"][1] - window["may"][0])
    if activity is not None:
        # The native invariant walk visits every owner, canonicalized for
        # stores. Its synthetic density scenarios are unnecessary here.
        slots = receipt["maximum_element_request_slots"]
        copies, remainder = divmod(slots, row["elements"])
        if receipt["kind"] == "store":
            copies = 1
            slots = row["elements"]
        known = activity["known_active_element_slots"]
        possible = activity["potential_active_element_slots"]
        if (activity["kind"] != receipt["kind"] or activity["data_dependent_address"] is not False
                or receipt["has_ssa_mask"] is not True or not copies or remainder
                or any(type(v) is not int for v in (known, possible))
                or not 0 <= known <= possible <= slots):
            raise ValueError("inconsistent invariant native mask bounds")
        lower = max(lower, (known + copies - 1) // copies)
        upper = min(upper, possible // copies)
    if not 0 <= lower <= upper <= row["elements"]:
        raise ValueError("inconsistent logical mask population")
    return lower, upper


def _with_population(row, active):
    low, high = active
    groups = [max(row["active_groups"][0], _groups(row, low)[0]),
              min(row["active_groups"][1], _groups(row, high)[1])]
    segment, unit, copies = row["segment_bytes"], row["element_bytes"], row["copies"]
    touches = 1 + (unit + segment - 2) // segment
    hits = [max(row["projected_segments"][0], groups[0]),
            min(row["projected_segments"][1], high * copies * touches)]
    if groups[0] > groups[1] or hits[0] > hits[1]:
        raise ValueError("inconsistent masked request interval")
    return dict(row, active=active, active_groups=groups, projected_segments=hits,
                projected_bytes=[v * unit * copies for v in active])


def _scalarized_segments(row):
    """Bound scalar lane requests even when the projected vector would merge them."""
    # The native receipt is the full-slot capacity. Request bounds verify
    # uniform owner multiplicity and a per-element maximum segment count.
    owners, rem = divmod(row["payload_capacity"], row["elements"] * row["element_bytes"])
    full = row["segment_capacity"]
    if rem or not owners or full % (row["elements"] * owners):
        raise ValueError("inconsistent scalar request capacity")
    touches = full // (row["elements"] * owners)
    return min(full, row["active"][1] * owners * touches)


def observe(arm, raw, grid):
    module, native, options, service, _ = raw
    context = options.layout_execution_context
    text = module.str_nodebug()
    identity = sha256(text.encode()).hexdigest()
    binding = sha256(context.encode()).hexdigest()
    if (identity != arm["normal_sha256"] or service["execution_context_sha256"] != binding
            or json.loads(context)["grid"] != list(grid)):
        raise ValueError("unbound paired request input")
    graph = json.loads(native.analyze_early_layout(module, context, STAGE, 1))
    if (graph["available"] is not True or graph["read_only"] is not True or graph["input_sha256"] != identity
            or graph["execution_context_sha256"] != binding or graph["passes_executed"] != 0
            or graph["num_warps"] != arm["width"] or module.str_nodebug() != text):
        raise ValueError("unbound paired request graph")
    access = _logical_inventory(graph, text, arm["width"])
    rows = request_bounds(graph, service, access, text=text, context=context)
    missing = [(i, row["unavailable"]) for i, row in enumerate(rows) if "unavailable" in row]
    if not rows or missing:
        raise ValueError(f"incomplete paired request bounds: {missing}")
    if {row["region"] for row in rows} != set(arm["regions"]):
        raise ValueError("unmatched paired request region")
    receipts = {r["operation"]: r for r in service["projected_memory_request_bounds"]["operations"]}
    activity_rows = service.get("dynamic_control", {}).get("memory_operations", ())
    activity = {r["operation"]: r for r in activity_rows}
    nodes = [node["id"] for node in graph["nodes"] if node["operation"] in ACCESS_OPS]
    if (set(nodes) != receipts.keys() or len(nodes) != len(receipts) or len(activity_rows) != len(activity)
            or activity.keys() - receipts.keys()):
        raise ValueError("unmatched native request operation identities")
    populations = [_population_bounds(row, receipts[i], activity.get(i)) for i, row in zip(nodes, rows, strict=True)]
    from .control.packet_partition import observe as cells
    return dict(context=binding, normal=identity, access=access, requests=rows, populations=populations,
                packet_partition=cells(graph, text, rows, receipts), native_activity_sites=len(activity))


def _joint_work(before, after):
    if before["context"] != after["context"]:
        raise ValueError("different paired request launches")
    access = pair_accesses(before["access"], after["access"])
    if not access["proved"]:
        raise ValueError("unproved paired logical requests: " + "|".join(access["reasons"]))
    left, right = before["requests"], after["requests"]
    if len(left) != len(right) or access["sites"] != len(left):
        raise ValueError("incomplete paired request inventory")
    populations, masks = {}, []
    for x, a, b in zip(left, before["populations"], after["populations"], strict=True):
        key = x["region"], x["mask"], x["elements"]
        p = populations.get(key, x["active"])
        bounds = max(p[0], a[0], b[0]), min(p[1], a[1], b[1])
        if bounds[0] > bounds[1]:
            raise ValueError("different logical mask populations")
        masks.append(key)
        populations[key] = bounds
    left, right = ([_with_population(s, populations[key]) for s, key in zip(rows, masks, strict=True)]
                   for rows in (left, right))
    changed = set(access["changed_layout_sites"])
    shared = paired_bounds(left, right, 1., changed=changed)
    if shared["unavailable_sites"] or len(shared["regions"]) != 1:
        raise ValueError("unproved paired mask populations")
    region, work = next(iter(shared["regions"].items()))
    differences = []
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        # Permit the lane-payload and aligned-segment charges at each site.
        # The same charge convention applies to that site in both layouts.
        # Distinct sites may choose different conventions.
        pair = paired_bounds([x], [y], 1., changed={0} if i in changed else set())["regions"][region]
        segment = x["segment_bytes"]
        payload, sectors = pair["projected_bytes"], pair["projected_segments"]
        differences.append([min(payload[0], sectors[0] * segment), max(payload[1], sectors[1] * segment)])

    def ranges(rows):
        # An inactive slot need not issue. The native scalarized capacity
        # retains the possibility of issuing predicated and unvectorized work.
        packets = [sum(s["active_groups"][0] for s in rows), sum(s["issue_capacity"] for s in rows)]
        link = [
            sum(min(s["projected_bytes"][0], s["projected_segments"][0] * s["segment_bytes"]) for s in rows),
            sum(max(s["projected_bytes"][1], s["projected_segments"][1] * s["segment_bytes"]) for s in rows),
        ]
        scalarized = []
        for i, s in enumerate(rows):
            capacity = _scalarized_segments(s)
            scalarized.append(dict(site=i, active_upper=s["active"][1], native_segment_cap=s["segment_capacity"],
                                   bounded_segment_cap=capacity,
                                   upper_charge_bytes=max(s["projected_bytes"][1], capacity * s["segment_bytes"])))
        return dict(issue_slots=packets, link_charge_bytes=link, scalarized_sites=scalarized,
                    scalarized_link_upper_bytes=sum(s["upper_charge_bytes"] for s in scalarized))

    result = dict(logical_sha256=access["logical_sha256"], region=region, sites=access["sites"],
                  changed_layout_sites=sorted(changed), mask_populations=work["populations"],
                  activity_populations=[dict(sites=[i for i, k in enumerate(masks) if k == key], active=list(bound))
                                        for key, bound in populations.items()],
                  native_activity_sites=[before["native_activity_sites"], after["native_activity_sites"]],
                  active_group_difference=work["active_groups"], active_group_methods=work["packet_work"],
                  projected_payload_difference_bytes=work["projected_bytes"],
                  projected_segment_difference=work["projected_segments"],
                  link_charge_difference_bytes=[sum(d[i] for d in differences) for i in (0, 1)],
                  reference=ranges(left), candidate=ranges(right))
    return result


def _ready(recipe, slots, endpoint):
    base = recipe["ready_base_ns"][endpoint]
    return [base + count * recipe["packet_ns"] + (recipe["latency_ns"] if count else 0.) for count in slots]


def _difference(first, second, link_difference, factor):
    """Lower bound for max(ready, link)_ref - factor * max(ready, link)_cand."""
    ready_a, link_a = first
    ready_b, link_b = second
    # Retain both reference bottlenecks against each candidate bottleneck.
    # The link-vs-link term keeps the paired segment/payload cancellation.
    lw = link_b[1] if factor >= 1. else link_b[0]
    joint = max(link_a[0] - factor * link_b[1], link_difference - (factor - 1.) * lw)
    return min(max(ready_a[0] - factor * ready_b[1], link_a[0] - factor * ready_b[1]),
               max(ready_a[0] - factor * link_b[1], joint))


def _minimum_speedup(a, b, delta):
    lo, hi = 0., max(s[1] for s in a) / max(s[0] for s in b)
    for _ in range(48):
        mid = (lo + hi) / 2.
        if _difference(a, b, delta, mid) > 0.:
            lo = mid
        else:
            hi = mid
    return lo


def compare(before, after, old_price, new_price, *, admission=DEFAULT_ADMISSION):
    work = _joint_work(before, after)
    if before.get("packet_partition") and after.get("packet_partition"):
        work["packet_partitions"] = [before["packet_partition"], after["packet_partition"]]
    a, b = old_price["request_recipe"], new_price["request_recipe"]
    scale = a["link_ns_per_byte"]
    if not isfinite(scale) or not scale > 0. or scale != b["link_ns_per_byte"]:
        raise ValueError("different paired request link tariffs")
    link_a, link_b = ([scale * n for n in work[k]["link_charge_bytes"]] for k in ("reference", "candidate"))
    stress_link = max(link_b[1], scale * work["candidate"]["scalarized_link_upper_bytes"])
    dlow, dhigh = [scale * n for n in work["link_charge_difference_bytes"]]
    modes = []
    for index, name in enumerate(("issue", "completion")):
        price_a = _ready(a, work["reference"]["issue_slots"], index), link_a
        price_b = _ready(b, work["candidate"]["issue_slots"], index), link_b
        if min(max(s[0] for s in price_a), max(s[0] for s in price_b)) <= 0.:
            raise ValueError("empty paired request price")
        delta = [_difference(price_a, price_b, dlow, 1.), -_difference(price_b, price_a, -dhigh, 1.)]
        threshold = admission.minimum_speedup
        margin = _difference(price_a, price_b, dlow, threshold)
        # The paired vector projection cannot certify identical lowering or
        # coalescing in the two arms. Also compare against the candidate's
        # independently conservative scalarization with the same logical
        # activity support. Ready work already uses its scalar issue cap.
        ref_floor = max(s[0] for s in price_a)
        stress_ceil = max(price_b[0][1], stress_link)
        stress_margin = ref_floor - threshold * stress_ceil
        if delta[0] > delta[1] or any(not isfinite(t) for t in (*delta, margin, stress_margin)):
            raise ValueError("invalid paired request difference")
        paired_ratio = _minimum_speedup(price_a, price_b, dlow)
        stress_ratio = ref_floor / stress_ceil
        modes.append(dict(mode=name, difference_ns=delta, adoption_margin_ns=min(margin, stress_margin),
                          paired_adoption_margin_ns=margin,
                          reference_ready_ns=price_a[0], candidate_ready_ns=price_b[0],
                          reference_link_ns=link_a, candidate_link_ns=link_b,
                          scalarized_candidate_link_upper_ns=stress_link,
                          scalarized_difference_lower_ns=ref_floor - stress_ceil,
                          scalarized_adoption_margin_ns=stress_margin,
                          minimum_speedup=min(paired_ratio, stress_ratio),
                          paired_minimum_speedup=paired_ratio, scalarized_minimum_speedup=stress_ratio))
    paired_gain = min(s["paired_minimum_speedup"] for s in modes)
    stress_gain = min(s["scalarized_minimum_speedup"] for s in modes)
    gain = min(paired_gain, stress_gain)
    return dict(work, proved=True, reference_normal_sha256=before["normal"], candidate_normal_sha256=after["normal"],
                context_sha256=before["context"], scenarios=modes, minimum_speedup=gain,
                paired_minimum_speedup=paired_gain, scalarized_minimum_speedup=stress_gain,
                improvement_direction=all(s["difference_ns"][0] > 0. for s in modes),
                scalarized_improvement_direction=all(s["scalarized_difference_lower_ns"] > 0. for s in modes),
                qualifies=admission.qualifies_speedup(gain)
                and all(s["adoption_margin_ns"] > 0. for s in modes))
