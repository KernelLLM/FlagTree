"""Packet partitions for single-CTA, power-of-two blocked TTGIR layouts.

Represent a logical coordinate by concatenating its dimension bits. A packet
fixes the warp bits and the non-vector register bits. Lane bits and the low
vector bits vary inside a packet. No coordinate arrays are needed at runtime.
"""
from math import gcd, prod
import re


_BLOCKED = re.compile(
    r"#ttg\.blocked<\{sizePerThread = \[([\d, ]+)\], threadsPerWarp = \[([\d, ]+)\], "
    r"warpsPerCTA = \[([\d, ]+)\], order = \[([\d, ]+)\]\}>")
_ARG = re.compile(r"%arg(\d+): (!tt\.ptr<[^<>]+>|i\d+) \{([^{}]*)\}")
_UNIT = re.compile(r"!tt\.ptr<(?:bf|i|f)([1-9][0-9]*)>")
_UNKNOWN = (0, 1)


def _bits(n):
    if type(n) is not int or n <= 0 or n & (n - 1):
        raise ValueError("expected-power-of-two")
    return n.bit_length() - 1


def _basis(encoding, shape):
    """Return logical bit positions in native register/lane/warp order.

    Empty lane/warp bases replicate coordinates. Registers for tiles beyond
    one CTA's basic tile follow the per-thread registers in layout order.
    """
    match = _BLOCKED.fullmatch(encoding)
    if not match:
        raise ValueError("not-plain-blocked")
    size, lanes, waves, order = ([int(x) for x in s.split(",")] for s in match.groups())
    if (not shape or sorted(order) != list(range(len(shape))) or prod(lanes) != 64
            or not all(len(a) == len(shape) for a in (size, lanes, waves))):
        raise ValueError("invalid-blocked-shape")
    offsets, extent = [], 0
    for n in shape:
        offsets.append(extent)
        extent += _bits(n)
    basis = [[], [], [], []]
    for axis in order:
        offset = offsets[axis]
        stop = offset + _bits(shape[axis])
        for k, dims in enumerate((size, lanes, waves)):
            length = _bits(dims[axis])
            if k == 0 and offset + length > stop:
                raise ValueError("replicated-register")
            basis[k].extend(b if b < stop else None for b in range(offset, offset + length))
            offset += length
        basis[3].extend(range(offset, stop))
    return basis[0] + basis[3], basis[1], basis[2]


def _arguments(graph, text):
    # Read only typed, explicitly annotated arguments of this verified
    # single-function module. Unknown pointer alignment means one byte.
    header, = [line for line in text.splitlines() if line.lstrip().startswith("tt.func ")]
    func, = [n["id"] for n in graph["nodes"] if n["operation"] == "tt.func"]
    entry = next((b for b in graph["blocks"] if b["parent_operation"] == func), None)
    if not entry or '"' in header:
        return {}
    types = {v["id"]: v["type"] for v in graph["values"]}
    known = {}
    for index, ty, attrs in _ARG.findall(header):
        value = entry["arguments"][int(index)]
        div = re.search(r"(?:^|, )tt\.divisibility = (\d+) : i32(?:,|$)", attrs)
        if div and types[value] == ty and int(div[1]) > 0:
            known[value] = (0, gcd(int(div[1]), 4096))
    return known


def residues(graph, text):
    """Prove a common residue for every element, with moduli dividing 4096."""
    facts = _arguments(graph, text)
    types = {v["id"]: v["type"] for v in graph["values"]}
    for node in graph["nodes"]:
        if len(node["outputs"]) != 1:
            continue
        dst, = node["outputs"]
        name, args = node["operation"], node["inputs"]
        value = node["integer_attributes"].get("value")
        if name == "arith.constant" and type(value) is int and types[dst] in ("i32", "i64"):
            facts[dst] = (value % 4096, 4096)
        elif name in ("tt.splat", "tt.broadcast", "tt.expand_dims", "tt.trans", "tt.reshape",
                      "ttg.convert_layout", "tt.bitcast"):
            facts[dst] = facts.get(args[0], _UNKNOWN)
        elif name == "arith.select":
            (a, d), (b, e) = (facts.get(v, _UNKNOWN) for v in args[1:])
            mod = gcd(d, e, a - b)
            facts[dst] = (a % mod, mod)
        elif name in ("tt.addptr", "arith.addi", "arith.subi", "arith.muli"):
            (a, d), (b, e) = (facts.get(v, _UNKNOWN) for v in args)
            if name == "tt.addptr":
                match = _UNIT.search(types[args[0]])
                if not match or int(match[1]) not in (8, 16, 32, 64):
                    continue
                unit = int(match[1]) // 8
                b, e = b * unit, e * unit
            elif not re.search(r"(?:^|x)i(?:32|64)(?:,|$)", types[dst]):
                continue
            if name == "arith.muli":
                val, mod = a * b, gcd(a * e, b * d, d * e, 4096)
            else:
                val, mod = (a - b if name == "arith.subi" else a + b), gcd(d, e)
            facts[dst] = (val % mod, mod)
    return facts


def refine_site(row, payload, waves, load, residue):
    """Intersect with P1.3, preserving the independent native capacities."""
    if not payload["type"].startswith("tensor<"):
        return
    shape = payload["shape"]
    encoding = payload["type"].split(", ", 1)[1][:-1]
    regs, lanes, warps = _basis(encoding, shape)
    if (1 << len(warps)) != waves or (waves << len(regs)) != row["issue_capacity"]:
        raise ValueError("inconsistent-register-count")
    copies = 1 << warps.count(None) if load else 1
    # The plain tt.load/store axis cap is a power of two. A vector groups
    # consecutive registers. A cap larger than the register count is clipped.
    width, rem = divmod((waves if load else waves // (1 << warps.count(None))) << len(regs),
                        row["packets"])
    bits = _bits(width)
    unit, segment = row["element_bytes"], row["segment_bytes"]
    if rem or copies != row["copies"] or bits > len(regs) or width * unit > 16:
        raise ValueError("inconsistent-vector-geometry")
    fixed = sum(1 << b for b in warps + regs[bits:] if b is not None)
    if ((copies << fixed.bit_count()) != row["packets"]
            or (row["packets"] * width << (6 - lanes.count(None))) != prod(shape) * copies):
        raise ValueError("inconsistent-packet-count")

    # AxisInfo bounds a multi-element memory vector by both pointer
    # contiguity and alignment. For scalar lanes rely only on explicit
    # pointer/offset evidence. Retain all phases in the congruence class.
    value, modulus = residue
    if width > 1:
        if value % gcd(modulus, width * unit):
            raise ValueError("conflicting-vector-alignment")
        if width * unit > modulus:
            value, modulus = 0, width * unit
    step = gcd(modulus, segment)
    phase = value % step
    touches = (segment - step + phase + width * unit + segment - 1) // segment
    upper = row["active"][1] // width * touches
    if row["active"][1] not in (0, prod(shape)):
        raise ValueError("unsupported-partial-activity")
    row["geometry"] = dict(shape=shape, packet_bits=fixed, vector_elements=width,
                           phase=phase, phase_step=step, vector_segment_limit=touches)
    row["distinct_segments"][1] = min(row["distinct_segments"][1], upper)
    row["projected_segments"][1] = min(row["projected_segments"][1], upper * copies)


def _excess(x, y, previous):
    """Upper bound on Hx-Hy over every common address set and mask.

    Each y cell meets at most K x cells. Count touched packets separately
    for each segment, including explicit replication. Thus Hx*Ry <= Hy*K*Rx.
    """
    k = 1 << (x["geometry"]["packet_bits"] & ~y["geometry"]["packet_bits"]).bit_count()
    q, r = k * x["copies"], y["copies"]
    if q <= r:
        return min(previous, -((r - q) * x["projected_segments"][0] // q))
    return min(previous, (q - r) * x["projected_segments"][1] // q)


def segment_delta(x, y, old_low, old_high):
    a, b = x.get("geometry"), y.get("geometry")
    if not a or not b or a["shape"] != b["shape"]:
        return old_low, old_high
    low, high = -_excess(y, x, -old_low), _excess(x, y, old_high)
    return (low, high) if low <= high else (old_low, old_high)
