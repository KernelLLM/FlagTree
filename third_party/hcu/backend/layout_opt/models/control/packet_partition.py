"""Logical packet cells for matched Normal buffer operations (Wave64).

A cell is a set of logical elements served by one wave packet. For the same
addresses and masks, putting two cells into one cannot increase the number
of touched segments. No inference about cache hits or emitted ISA. All
common power-of-two vector caps, including scalar, must pass independently.
"""
from math import prod
import re

from .addressing import ACCESS_OPS, BUFFER_OPS, READ_OPS, access_operands
from .segment_geometry import _basis, _bits, _arguments


def _packet_basis(encoding, shape):
    # A sliced blocked layout discards an axis. Only support slices with
    # no warp split on that axis and no physical register folding elsewhere.
    sliced = re.fullmatch(r"#ttg\.slice<\{dim = (\d+), parent = (#ttg\.blocked<.*>)\}>", encoding)
    if not sliced:
        return _basis(encoding, shape)
    dim = int(sliced[1])
    if dim > len(shape):
        raise ValueError("slice-rank")
    spec = sliced[2]
    arrays = re.findall(r'\[([\d, ]+)\]', spec)
    size, lanes, waves, order = ([int(x) for x in a.split(",")] for a in arrays)
    if waves[dim] != 1 or len(order) != len(shape) + 1:
        raise ValueError("unbound-sliced-wave")
    # Give the dropped axis its minimal full tile in the parent. Its lane
    # bits broadcast, its register bits disappear, other axes keep order.
    size0 = size[dim] * lanes[dim]
    tile = shape[:dim] + [size0] + shape[dim:]
    regs, lanes, waves = _basis(spec, tile)
    start = sum(_bits(x) for x in shape[:dim])
    width = _bits(size0)
    def project(x):
        if x is None or start <= x < start + width:
            return None
        return x if x < start else x - width
    return ([project(x) for x in regs if project(x) is not None],
            list(map(project, lanes)), list(map(project, waves)))


def _cells(node, row, receipt, facts, values, producer, waves):
    base, offset, mask, value = access_operands(node, values)
    shape = list(values[value]['shape'])
    spec = values[value]['type'].split(', ', 1)[1][:-1]
    regs, lanes, warps = _packet_basis(spec, shape)
    n = row["elements"]
    unit, seg = row["element_bytes"], row["segment_bytes"]
    vec = receipt["vector_elements"]
    vbits = _bits(vec)
    copies = (1 << warps.count(None)) if node["operation"] in READ_OPS else 1
    logical = [x for x in regs + lanes + warps if x is not None]
    if (node["operation"] not in BUFFER_OPS or node.get("region_count")
            or receipt["data_dependent_address"] is not False
            or receipt["logical_register_slots"] != receipt["effective_register_slots"]
            or receipt["effective_register_slots"] != 1 << len(regs)
            or sorted(logical) != list(range(_bits(n))) or len(lanes) != 6
            or prod(shape) != n or (1 << len(warps)) != waves
            or copies != row["copies"] or vbits > len(regs) or unit * vec > 16
            or row["issue_capacity"] != waves << len(regs)
            or unit not in (1, 2, 4, 8, 16) or seg < unit or seg % unit):
        raise ValueError("unmatched-wave-cells")
    # Nonnegative direct range with aligned pointer, no optional scalar
    # index or other displacement, no mask. Segment number is a coordinate
    # prefix, independent of the value of the high pointer bits.
    op = producer.get(offset) or {}
    start = op.get("integer_attributes", {}).get("start")
    end = op.get("integer_attributes", {}).get("end")
    dense = (mask is None and node["operation"] in READ_OPS and len(node["inputs"]) == 2
             and len(shape) == 1 and op.get("operation") == "tt.make_range"
             and type(start) is int and type(end) is int and 0 <= start < end <= 2**31
             and end - start == n and (start * unit) % seg == 0
             and facts.get(base, (0, 1))[1] % seg == 0 and not seg & (seg - 1))
    cells = []
    for bits in range(_bits(16 // unit) + 1):
        fixed = sum(1 << bit for bit in warps + regs[min(bits, vbits):] if bit is not None)
        hits = None
        if dense:
            segment_bits = (n - 1) & ~(seg // unit - 1)
            hits = copies << (fixed | segment_bits).bit_count()
        cells.append(dict(fixed=fixed, segments=hits))
    if ((copies << cells[-1]["fixed"].bit_count()) != row["packets"]
            or (copies << cells[0]["fixed"].bit_count()) > row["issue_capacity"]):
        raise ValueError("unmatched-packet-count")
    return dict(shape=shape, bytes=unit, copies=copies, segment_bytes=seg, cells=cells)


def observe(graph, text, rows, receipts):
    """Optional exact proof. Unsupported layouts retain the independent prices."""
    try:
        nodes = [n for n in graph["nodes"] if n["operation"] in ACCESS_OPS]
        values = {v["id"]: v for v in graph["values"]}
        producer = {v: n for n in graph["nodes"] for v in n["outputs"]}
        facts = _arguments(graph, text)
        return [_cells(n, r, receipts[n["id"]], facts, values, producer, graph["num_warps"])
                for n, r in zip(nodes, rows, strict=True)]
    except (KeyError, ValueError, TypeError, IndexError, ArithmeticError, AttributeError):
        return None


def covers(left, right):
    """Require coupled traffic to be non-increasing at every common cap."""
    if not left or not right or len(left) != len(right):
        return False
    for x, y in zip(left, right):
        if any(x[k] != y[k] for k in ("shape", "bytes", "copies", "segment_bytes")):
            return False
        unit = x["bytes"]
        if (type(unit) is not int or unit not in (1, 2, 4, 8, 16)
                or not x["shape"] or any(type(n) is not int or n <= 0 or n & (n - 1) for n in x["shape"])
                or len(x["cells"]) != len(y["cells"]) or len(x["cells"]) != _bits(16 // unit) + 1):
            return False
        for a, b in zip(x["cells"], y["cells"]):
            for row in (a, b):
                hits = row["segments"]
                if (type(row["fixed"]) is not int or not 0 <= row["fixed"] < prod(x["shape"])
                        or hits is not None and (type(hits) is not int or hits <= 0)):
                    return False
            if b["fixed"] & ~a["fixed"]:
                if a["segments"] is None or b["segments"] is None or b["segments"] > a["segments"]:
                    return False
    return True
