"""Per-visit TTGIR request envelopes. No mask probabilities or runtime addresses.

P is the nominal number of vector packet groups in the existing projection.
It is not the number of hardware instructions or transactions. Empty groups
have no active payload but may still cost issue time.
"""
from collections import Counter, defaultdict
from math import prod
import re

from .active_groups import mask_uniformity, packet_work, refine_groups
from .addressing import ACCESS_OPS, BUFFER_OPS, READ_OPS, access_operands
from .lane_windows import joint_segments, refine_windows
from .segment_geometry import refine_site, residues, segment_delta

_SCHEMA = "hcu-early-region-memory-request-bounds-v1"
_INVALID = (KeyError, IndexError, TypeError, ValueError, OverflowError, AttributeError)


def _positive(x):
    if type(x) is not int or not 0 < x < 2**53:
        raise ValueError("invalid-request-count")
    return x


def _request_operands(node, values):
    """Allow payload-only receipts for plain accesses, never for buffer offsets."""
    name = node["operation"]
    inputs, outputs = node["inputs"], node["outputs"]
    if (name in BUFFER_OPS or "memory_effect" in node or "region_count" in node
            or (inputs and inputs[0] in values)):
        return access_operands(node, values)
    # An abbreviated request graph can omit both the pointer and effect
    # records. Use only fixed operand positions, with no new alias evidence.
    load = name in READ_OPS
    mask_index = 1 if load else 2
    if name not in ACCESS_OPS or len(outputs) != int(load) or not mask_index <= len(inputs) <= 3:
        raise ValueError("unsupported-request-operands")
    return (inputs[0], None, inputs[mask_index] if len(inputs) > mask_index else None,
            outputs[0] if load else inputs[1])


def logical_bounds(graph, access):
    """Retain operand-level facts even when unrelated operations lack prices."""
    values = {v["id"]: v for v in graph["values"]}
    nodes = (n for n in graph["nodes"] if n["operation"] in ACCESS_OPS)
    rows = []
    for node, site in zip(nodes, access["sites"], strict=True):
        try:
            _, _, _, payload_id = _request_operands(node, values)
            payload = values[payload_id]
            tensor = payload["type"].startswith("tensor<")
            dtype = payload["element_type"] if tensor else payload["type"]
            match = re.fullmatch(r"(?:i|f|bf)([1-9][0-9]{0,2})", dtype)
            if dtype.startswith("!tt.ptr<"):
                unit = 8
            else:
                # Use native widths for extended floating types, including FP8.
                bits = payload.get("element_bits", int(match[1]) if match else None)
                unit = (_positive(bits) + 7) // 8
            shape = payload["shape"] if tensor else []
            n = _positive(prod(_positive(dim) for dim in shape))
            lo, hi = {"none": (0, 0), "all": (n, n), "symbolic": (0, n)}[site["mask_domain"]]
            rows.append(dict(elements=n, element_bytes=unit, active=[lo, hi],
                             logical_bytes=[lo * unit, hi * unit], unavailable="missing-physical-receipt"))
        except _INVALID as exc:
            rows.append(dict(unavailable=str(exc)))
    return rows


def _site(node, payload, site, receipt, region, waves):
    """Bind by native operation id, never by a filtered list index."""
    load = node["operation"] in READ_OPS
    if (receipt["bound_available"] is not True or receipt["operation"] != node["id"]
            or not region or receipt["control_region"] != region
            or receipt["kind"] != ("load" if load else "store")
            or receipt["has_ssa_mask"] is not site["masked"] or site["op"] != node["operation"]
            or site["block"] != node["block"] or node["integer_attributes"].get("isVolatile")):
        raise ValueError("unbound-or-unsupported-request")
    tensor = payload["type"].startswith("tensor<")
    if tensor and ("#ttg.blocked<" not in payload["type"] and "#ttg.linear<" not in payload["type"]):
        raise ValueError("unsupported-ownership")
    shape = payload["shape"] if tensor else []
    if any(_positive(dim) & (dim - 1) for dim in shape):
        raise ValueError("nonuniform-ownership")
    n = _positive(prod(shape))
    segment = _positive(receipt["segment_bytes"])
    max_slots = _positive(receipt["maximum_element_request_slots"])
    max_groups = _positive(receipt["maximum_wave_issue_slots"])
    maximum = _positive(receipt["maximum_payload_bytes"])
    unit, remainder = divmod(maximum, max_slots)
    if (remainder or not 1 <= unit <= 16 or max_slots != max_groups * (64 if tensor else 1)
            or max_groups % waves or max_slots % n):
        raise ValueError("inconsistent-request-capacity")
    # With no base residue even one element may straddle a segment boundary.
    touch = 1 + (unit + segment - 2) // segment
    if _positive(receipt["maximum_aligned_segment_requests"]) != touch * max_slots:
        raise ValueError("inconsistent-segment-capacity")
    packets = _positive(receipt["charged_wave_packets"])
    traffic = _positive(receipt["charged_payload_bytes"])
    # The native projection removes free lane bases, and free wave bases
    # for stores. Surjective binary ownership has equal-size preimages.
    copies, rem = divmod(traffic, n * unit)
    if (not copies or rem or copies & (copies - 1) or traffic > maximum or max_slots % (n * copies)
            or packets > min(max_groups, copies * n)):
        raise ValueError("inconsistent-projected-ownership")
    domain = site["mask_domain"]
    low, high = {"none": (0, 0), "all": (n, n), "symbolic": (0, n)}[domain]
    return dict(region=region, elements=n, element_bytes=unit, segment_bytes=segment,
                mask=site["mask_key"], active=[low, high], copies=copies, packets=packets,
                logical_bytes=[low * unit, high * unit],
                distinct_segments=[int(low > 0), high * touch],
                projected_bytes=[low * unit * copies, high * unit * copies],
                active_groups=[packets if low else 0, packets if high else 0],
                # Per packet, merge repeated addresses only within that packet.
                projected_segments=[packets if low else 0, high * copies * touch],
                # The unvectorized native capacity is kept separate. Predicated
                # instructions may issue even if there are no active elements.
                issue_capacity=max_groups, payload_capacity=maximum, segment_capacity=max_slots * touch)


def request_bounds(graph, service, access, *, text=None, context=None):
    envelope = service["projected_memory_request_bounds"]
    if (envelope["schema"] != _SCHEMA or graph["wave_size"] != 64
            or graph["target"] != "hip:gfx936" or graph["num_warps"] <= 0):
        raise ValueError("unsupported-request-domain")
    nodes = [n for n in graph["nodes"] if n["operation"] in ACCESS_OPS]
    values = {v["id"]: v for v in graph["values"]}
    try:
        uniform = mask_uniformity(graph, values)
    except _INVALID:
        uniform = {}
    rows = envelope["operations"]
    frequency = Counter(x["operation"] for x in rows)
    receipts = {x["operation"]: x for x in rows if frequency[x["operation"]] == 1}
    try:
        facts = residues(graph, text) if text else {}
    except _INVALID:
        facts = {}
    result = []
    fallback = logical_bounds(graph, access)
    for node, site, logical in zip(nodes, access["sites"], fallback, strict=True):
        oid = node["id"]
        try:
            if oid not in receipts:
                raise ValueError("missing-or-duplicate-request")
            base, _, mask, payload = _request_operands(node, values)
            region = service["normal_operation_regions"][str(oid)]
            if region not in service["physical_wave_work"]["per_control_region_invocation"]:
                raise ValueError("unbound-request-region")
            row = _site(node, values[payload], site, receipts[oid], region, graph["num_warps"])
            if "element_bytes" in logical and row["element_bytes"] != logical["element_bytes"]:
                raise ValueError("storage-width-mismatch")
            if node["operation"] not in BUFFER_OPS:
                # The plain-pointer refinement does not prove buffer offset geometry.
                try:
                    refine_site(row, values[payload], graph["num_warps"], node["operation"] in READ_OPS,
                                facts.get(base, (0, 1)))
                except _INVALID:
                    pass
            if mask is not None and "geometry" in row and uniform.get(mask):
                row["uniform_mask_bits"] = uniform[mask]
            result.append(row)
        except _INVALID as exc:
            result.append(dict(logical, unavailable=str(exc)))
    if text:
        plain = [i for i, node in enumerate(nodes) if node["operation"] not in BUFFER_OPS]
        if plain:
            refined = refine_windows(graph, text, context, facts, [result[i] for i in plain])
            for index, row in zip(plain, refined, strict=True):
                result[index] = row
    return result


def _groups(site, active):
    """One active slot can activate at most one group, and conversely for
    inactive slots. No assumption on where active elements fall in a wave.
    """
    if not active:
        return 0, 0
    p, r = site["packets"], site["copies"]
    return max(1, p - (site["elements"] - active) * r), min(p, active * r)


def _group_delta(rows):
    """Exact extrema of the relaxed active-group bounds at a common population.

    Each term is piecewise affine away from zero. Include both integer
    neighbors of every breakpoint, without enumerating elements or masks.
    """
    x = rows[0][0]
    lo, hi = x["active"]
    points = {lo, hi, 1}
    n = x["elements"]
    for pair in rows:
        for s in pair:
            p, r = s["packets"], s["copies"]
            for k in (p // r, n - (p - 1) // r):
                points.update((k - 1, k, k + 1))
    bounds = []
    for a in points:
        if lo <= a <= hi:
            left, right = 0, 0
            for x, y in rows:
                l, u = _groups(x, a)
                v, w = _groups(y, a)
                left += l - w
                right += u - v
            bounds.append((left, right))
    return [min(t[0] for t in bounds), max(t[1] for t in bounds)]


def _segment_excess(x, y):
    # Both layouts cover the same set of D segments. For packet-local
    # coalescing, D <= hits(x) <= P(x)*D, even for arbitrary gathers.
    # Consequently hits(x) - hits(y) <= hits(x) - ceil(hits(x)/P(x)).
    upper = x["projected_segments"][1]
    return upper - max(y["projected_segments"][0], (upper + x["packets"] - 1) // x["packets"])


def paired_bounds(left, right, tariff, *, changed=None):
    """Conditional reference minus alternative for a common logical visit.

    Shared SSA masks in a region share *one* population. Unrelated predicates
    are relaxed independently. No summation across regions or trip counts.
    """
    groups, unavailable = defaultdict(list), []
    for i, (x, y) in enumerate(zip(left, right, strict=True)):
        if ("unavailable" in x or "unavailable" in y or any(
                x[k] != y[k] for k in ("region", "mask", "elements", "element_bytes", "segment_bytes", "active"))):
            unavailable.append(i)
            continue
        key = (x["region"], x["mask"], x["elements"], tuple(x["active"]))
        groups[key].append((i, x, y))
    regions = {}
    contributions = defaultdict(list)
    for (region, _, _, active), items in groups.items():
        row = regions.setdefault(region, dict(sites=[], populations=0, packet_work=[], projected_bytes=[0, 0],
                                             active_groups=[0, 0], projected_segments=[0, 0]))
        row["sites"].extend(i for i, _, _ in items)
        row["populations"] += 1
        slope = sum((x["copies"] - y["copies"]) * x["element_bytes"] for _, x, y in items)
        traffic = sorted(a * slope for a in active)
        # Only cancel a common projected partition with the same typed
        # operand layouts, replication and packet grouping. Do not infer
        # that matching byte totals alone imply the same active packets.
        variable = [(x, y) for i, x, y in items if changed is None or i in changed or
                    x["copies"] != y["copies"] or x["packets"] != y["packets"]]
        previous = _group_delta(variable) if variable else [0, 0]
        packets, method = refine_groups(variable, previous)
        row["packet_work"].append(packet_work(items, packets, method))
        for side in (0, 1):
            row["projected_bytes"][side] += traffic[side]
            row["active_groups"][side] += packets[side]
        for x, y in variable:
            lower, upper = segment_delta(x, y, -_segment_excess(y, x), _segment_excess(x, y))
            contributions[region].append((x, y, lower, upper))
    for region, row in regions.items():
        row["projected_segments"] = joint_segments(contributions[region])
        row["active_group_service_ns"] = [x * tariff for x in row["active_groups"]]
    return dict(regions=regions, unavailable_sites=unavailable, whole_kernel_time=False)
