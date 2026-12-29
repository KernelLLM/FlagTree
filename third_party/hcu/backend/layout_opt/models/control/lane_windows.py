"""Local proofs for contiguous TTGIR accesses. No runtime mask sampling.

A window has a mandatory and a possible half-open range of logical indices.
Only an integer ramp plus a uniform translation may imply lane order.
"""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import gcd, prod
import re

from .segment_geometry import _UNIT

_UNKNOWN = (0, 1)
_ERRORS = (KeyError, ValueError, IndexError, TypeError, OverflowError, AttributeError)


def _clip(lo, hi, n):
    lo = min(n, max(0, lo))
    return lo, max(lo, min(n, hi))


def _intersection(a, b):
    lo = max(a[0], b[0])
    return lo, max(lo, min(a[1], b[1]))


def _compare(pred, ramp, limit, n):
    """MLIR signed lt/le/gt/ge. The bound may vary across visits."""
    low = limit[0] - ramp[1]
    high = limit[1] - ramp[0]
    if pred in (2, 3):
        return _clip(0, low + (pred == 3), n), _clip(0, high + (pred == 3), n)
    if pred in (4, 5):
        return _clip(high + (pred == 4), n, n), _clip(low + (pred == 4), n, n)
    return (0, 0), (0, n)


def _constants(graph, text):
    # The native integer attribute map omits dense splats. Accept only a
    # complete correspondence with printed constants in the entry block.
    nodes = [n for n in graph["nodes"] if n["operation"] == "arith.constant"]
    lines = re.findall(r"^\s*%[\w.$-]+ = arith\.constant (.+)$", text, re.M)
    if len(lines) != len(nodes) or len({n["block"] for n in nodes}) != 1:
        return {}
    result = {}
    for line, node in zip(lines, nodes):
        match = re.fullmatch(r"dense<(-?\d+)> : tensor<(?:\d+x){1,2}i(?:32|64), .+>", line)
        if match:
            result[node["outputs"][0]] = int(match[1])
    return result


def _integer_inputs(graph, context, values):
    if not context or sha256(context.encode()).hexdigest() != graph.get("execution_context_sha256"):
        return {}, ()
    launch = json.loads(context)
    grid = launch.get("grid", ())
    func, = [n["id"] for n in graph["nodes"] if n["operation"] == "tt.func"]
    args = next((b["arguments"] for b in graph["blocks"] if b["parent_operation"] == func), [])
    bindings = launch.get("arguments", [])
    if len(args) != len(bindings) or any(r.get("index") != i for i, r in enumerate(bindings)):
        return {}, grid
    bound = {}
    for arg, row in zip(args, bindings):
        if (row.get("kind") == "integer" and row.get("unsigned") is False
                and values[arg]["type"] == "i" + str(row["bits"]) and type(row["value"]) is int):
            bound[arg] = row["value"]
    return bound, grid


def _analyze(graph, text, context, residues, *, packet_masks=None):
    """Infer scalar bounds, unit-stride ramps and shared scalar pointer origins."""
    values = {v["id"]: v for v in graph["values"]}
    known, grid = _integer_inputs(graph, context, values)
    known.update(_constants(graph, text))
    ranges, ramps, masks, uniform, pointers = {}, {}, {}, {}, {}
    facts = dict(residues)
    prefix = set()
    domains = {} if packet_masks is None else packet_masks
    expanded = {}
    blocks = {b["parent_operation"]: b for b in graph["blocks"]}
    for arg, val in known.items():
        if values[arg]["type"] in ("i32", "i64"):
            bits = int(values[arg]["type"][1:])
            if -(1 << (bits-1)) <= val < 1 << (bits-1):
                ranges[arg] = (val, val)
                facts[arg] = val % 4096, 4096

    for op in graph["nodes"]:
        name, args = op["operation"], op["inputs"]
        attrs = op["integer_attributes"]
        if name == "scf.for" and all(a in ranges for a in args[:3]):
            start, stop, step = (ranges[a] for a in args[:3])
            iv = blocks[op["id"]]["arguments"][0]
            if (start[0] == start[1] and step[0] == step[1] > 0 and start[0] < stop[1]
                    and values[iv]["type"] in ("i32", "i64")):
                last = start[0] + (stop[1] - 1 - start[0]) // step[0] * step[0]
                if last + step[0] < 1 << (int(values[iv]["type"][1:]) - 1):
                    ranges[iv] = start[0], last
                    mod = gcd(step[0], 4096)
                    facts[iv] = start[0] % mod, mod
        if len(op["outputs"]) != 1:
            continue
        dst, = op["outputs"]
        ty = values[dst]
        shape = ty.get("shape", [])
        dtype = ty.get("element_type", ty["type"])
        n = shape[0] if len(shape) == 1 else 0
        if name in ("ttg.convert_layout", "tt.expand_dims", "tt.broadcast"):
            source = args[0]
            if source in domains and (name == "ttg.convert_layout" or domains[source][0] != "suffix"):
                domains[dst] = domains[source]
            # Inserting a singleton preserves the entire ramp, broadcasting
            # to more elements does not. Only use this fact for packet masks.
            if name == "tt.expand_dims" and source in ramps:
                expanded[dst] = ramps[source]
            if name == "ttg.convert_layout" and source in expanded:
                expanded[dst] = expanded[source]
        if name == "ttg.convert_layout":
            if args[0] in prefix:
                prefix.add(dst)
            for table in (ramps, uniform, masks, ranges, pointers, facts):
                if args[0] in table:
                    table[dst] = table[args[0]]
            continue
        if name == "tt.splat" and n:
            uniform[dst] = args[0]
            if args[0] in ranges:
                ranges[dst] = ranges[args[0]]
            if args[0] in facts:
                facts[dst] = facts[args[0]]
            if dtype.startswith("!tt.ptr<"):
                pointers[dst] = pointers.get(args[0], (args[0], 0))
            continue
        if name == "tt.bitcast" and dtype.startswith("!tt.ptr<") and args[0] in pointers:
            pointers[dst] = pointers[args[0]]
        if name == "tt.addptr" and n and args[0] in pointers and args[1] in ramps:
            match = _UNIT.fullmatch(dtype)
            origin = pointers[args[0]]
            if len(origin) == 2 and match and int(match[1]) in (8, 16, 32, 64):
                unit = int(match[1]) // 8
                _, _, translation, shift = ramps[args[1]]
                pointers[dst] = origin[0], origin[1]+shift*unit, translation, unit
        if name in ("arith.muli", "arith.addi", "arith.subi") and not shape and dtype in ("i32", "i64"):
            (a, d), (b, e) = (facts.get(v, _UNKNOWN) for v in args)
            if name == "arith.muli":
                mod = gcd(a*e, b*d, d*e, 4096)
                facts[dst] = (a*b) % mod, mod
            else:
                mod = gcd(d, e)
                facts[dst] = (a+b if name == "arith.addi" else a-b) % mod, mod
        if name == "tt.addptr" and not shape:
            src, offset = args
            match = _UNIT.fullmatch(ty["type"])
            if match and int(match[1]) in (8, 16, 32, 64):
                unit = int(match[1]) // 8
                a, d = facts.get(src, _UNKNOWN)
                b, e = facts.get(offset, _UNKNOWN)
                mod = gcd(d, e * unit)
                facts[dst] = (a + b * unit) % mod, mod
                if offset not in ranges:
                    continue
                lo, hi = ranges[offset]
                if lo == hi:
                    base, delta = pointers.get(src, (src, 0))
                    pointers[dst] = base, delta + lo * (int(match[1]) // 8)
            continue
        if name == "arith.andi" and n and dtype == "i1":
            a, b = (masks.get(v, ((0, 0), (0, n))) for v in args)
            if all(v in prefix for v in args):
                prefix.add(dst)
            masks[dst] = _intersection(a[0], b[0]), _intersection(a[1], b[1])
            # Intersecting a suffix with a known [0,K) yields [start,K)
            # or the empty mask. An arbitrary second mask is not a suffix.
            for tail, bound in (args, reversed(args)):
                domain = domains.get(tail)
                if domain and domain[0] == "suffix" and bound in masks:
                    lower, upper = masks[bound]
                    if lower == upper and lower[0] == 0:
                        domains[dst] = ("suffix", min(domain[1], lower[1]))
        if name == "arith.andi" and dtype == "i1" and shape:
            if all(domains.get(a) == ("all",) for a in args):
                domains[dst] = ("all",)
            elif any(domains.get(a) == ("none",) for a in args):
                domains[dst] = ("none",)
        if name == "arith.cmpi" and shape:
            pred = attrs["predicate"]
            x, y = args
            if y in ramps or y in expanded:
                x, y = y, x
                pred = {2: 4, 3: 5, 4: 2, 5: 3}.get(pred)
            if x in ramps and pred in (2, 3) and (y in uniform or y in known):
                prefix.add(dst)
            if n and x in ramps and pred in (4, 5) and (y in uniform or y in known):
                domains[dst] = ("suffix", n)
            if n and x in ramps and y in ranges:
                masks[dst] = _compare(pred, ramps[x][:2], ranges[y], n)
            if x in expanded and y in known:
                size = prod(shape)
                must, may = _compare(pred, expanded[x][:2], (known[y], known[y]), size)
                if must == (0, size):
                    domains[dst] = ("all",)
                elif may[0] == may[1]:
                    domains[dst] = ("none",)
        if dst in masks:
            must, may = masks[dst]
            if must == (0, n):
                domains[dst] = ("all",)
            elif may[0] == may[1]:
                domains[dst] = ("none",)
        if dtype not in ("i32", "i64") or (shape and not n):
            continue
        hi = 1 << (int(dtype[1:]) - 1)
        lo = -hi
        if name == "tt.make_range" and n and attrs["end"] - attrs["start"] == n:
            start = attrs["start"]
            if lo <= start and start + n <= hi:
                ramps[dst] = start, start, (), start
        elif name == "arith.addi" and n:
            x, y = args
            if y in ramps:
                x, y = y, x
            if x in ramps and y in uniform and y in ranges:
                a, b, terms, shift = ramps[x]
                l, u = ranges[y]
                if lo <= a + l and b + u + n <= hi:
                    ramps[dst] = a+l, b+u, terms + (uniform[y],), shift
        elif name == "arith.constant":
            v = known.get(dst, attrs.get("value"))
            if type(v) is int and lo <= v < hi:
                ranges[dst] = v, v
        elif name == "tt.get_program_id" and grid:
            size = grid[attrs["axis"]]
            if type(size) is int and 0 < size <= hi:
                ranges[dst] = 0, size - 1
        elif name == "arith.extsi":
            if args[0] in ramps:
                ramps[dst] = ramps[args[0]]
            if args[0] in ranges:
                ranges[dst] = ranges[args[0]]
            if args[0] in facts:
                facts[dst] = facts[args[0]]
        elif (not shape and name in ("arith.addi", "arith.subi", "arith.muli", "arith.remsi")
              and all(v in ranges for v in args)):
            (a, b), (c, d) = (ranges[v] for v in args)
            if name == "arith.muli":
                terms = a*c, a*d, b*c, b*d
                l, u = min(terms), max(terms)
            elif name == "arith.remsi":
                if c != d or c <= 0:
                    continue
                l, u = (0 if a >= 0 else 1-c), (0 if b <= 0 else c-1)
            elif name == "arith.addi":
                l, u = a+c, b+d
            else:
                l, u = a-d, b-c
            if lo <= l <= u < hi:
                ranges[dst] = l, u
        elif name == "arith.minsi":
            a, b = (ranges.get(v, (lo, hi-1)) for v in args)
            ranges[dst] = min(a[0], b[0]), min(a[1], b[1])
    try:
        forms = _strides(graph, values, known, facts)
    except _ERRORS:
        forms = {}
    return ramps, masks, pointers, facts, prefix, forms


def _strides(graph, values, known, facts):
    """Affine tensor displacements, in elements for integers, bytes for pointers.

    All arithmetic preserves at least the low 32 bits. A stride does not
    establish validity of a pointer or independence of different arguments.
    """
    forms = {}
    for op in graph["nodes"]:
        if len(op["outputs"]) != 1:
            continue
        dst, = op["outputs"]
        value = values[dst]
        shape = value.get("shape")
        ty = value.get("element_type", "")
        if not shape or len(shape) > 2 or (ty not in ("i32", "i64") and not _UNIT.fullmatch(ty)):
            continue
        name, args = op["operation"], op["inputs"]
        if name == "tt.splat":
            forms[dst] = (0,)*len(shape), facts.get(args[0], _UNKNOWN)
        elif name == "arith.constant" and dst in known:
            forms[dst] = (0,)*len(shape), (known[dst] % 4096, 4096)
        elif name == "tt.make_range":
            forms[dst] = (1,), (op["integer_attributes"]["start"] % 4096, 4096)
        elif not args or not all(v in forms for v in args):
            continue
        elif name in ("ttg.convert_layout", "arith.extsi", "tt.bitcast"):
            forms[dst] = forms[args[0]]
        elif name == "tt.expand_dims":
            strides, phase = forms[args[0]]
            axis = op["integer_attributes"]["axis"]
            forms[dst] = strides[:axis] + (0,) + strides[axis:], phase
        elif name == "tt.broadcast":
            strides, phase = forms[args[0]]
            dims = values[args[0]]["shape"]
            forms[dst] = tuple(0 if n == 1 else s for n, s in zip(dims, strides, strict=True)), phase
        elif name in ("arith.addi", "tt.addptr", "arith.muli"):
            (left, (a, d)), (right, (b, e)) = (forms[v] for v in args)
            if name == "arith.muli":
                x, y = args
                if x in known:
                    x, y = y, x
                if y not in known:
                    continue
                k = known[y]
                steps, (r, m) = forms[x]
                steps = tuple(s*k for s in steps)
                origin, mod = r*k, gcd(m*k, 4096)
            else:
                k = 1
                if name == "tt.addptr":
                    width = int(_UNIT.fullmatch(ty)[1])
                    if width not in (8, 16, 32, 64):
                        continue
                    k = width // 8
                steps = tuple(x+y*k for x, y in zip(left, right, strict=True))
                origin, mod = a+b*k, gcd(d, e*k)
            forms[dst] = tuple(s % (1 << 32) for s in steps), (origin % mod, mod)
    return forms


def _separate_rows(row, form):
    """Only discard row bits if no segment can be touched by two rows."""
    if form is None:
        return row
    (stride, col), (residue, modulus) = form
    rows, cols = row["geometry"]["shape"]
    segment = row["segment_bytes"]
    if segment & (segment-1) or stride % segment or not col:
        return row
    width = (cols-1)*col + row["element_bytes"]
    step = gcd(modulus, segment)
    extent = width + segment - step + residue % step
    if extent > stride or rows * stride > 1 << 32:
        return row
    return dict(row, row_separation=dict(row_step=stride, column_step=col, span=width,
                                         phase=residue % step, phase_step=step))


def _meet(old, low, high):
    low, high = max(old[0], low), min(old[1], high)
    if low > high:
        raise ValueError("inconsistent-relative-bounds")
    return [low, high]


@lru_cache(maxsize=2048)
def _count(bits, lo, hi):
    return len({i & bits for i in range(lo, hi)})


@lru_cache(maxsize=2048)
def _segments(segment, unit, phase, must, may, xbits, rx, ybits, ry):
    """Intersect each segment with the lane windows, keeping the same active
    subset on both layouts. One unaligned element may touch two segments.
    """
    left = right = hits_lo = hits_hi = 0
    first = (phase + may[0]*unit) // segment
    end = (phase + may[1]*unit + segment - 1) // segment
    for k in range(first, end):
        span = ((k*segment - phase) // unit, ((k+1)*segment - phase + unit-1) // unit)
        l, h = _intersection(may, span)
        if l == h:
            continue
        a, b = _intersection(must, span)
        xmax, ymax = _count(xbits, l, h)*rx, _count(ybits, l, h)*ry
        xmin, ymin = _count(xbits, a, b)*rx, _count(ybits, a, b)*ry
        hits_lo += xmin
        hits_hi += xmax
        # On this segment only coordinate bits that can change inside
        # [l,h) matter. A refinement on this subrange holds for ANY mask.
        varying = (1 << (l ^ (h-1)).bit_length()) - 1
        low = xmin - ymax if a < b else min(0, rx - ymax)
        high = xmax - ymin if a < b else max(0, xmax - ry)
        if rx >= ry and not (ybits & ~xbits & varying):
            low = max(low, 0)
        if ry >= rx and not (xbits & ~ybits & varying):
            high = min(high, 0)
        left += low
        right += high
    return left, right, hits_lo, hits_hi


@lru_cache(maxsize=1024)
def _prefix_delta(segment, unit, phase, first, last, xbits, rx, ybits, ry):
    """Incrementally sweep possible prefix ends. Drop closed segments."""
    low = high = 0 if first == 0 else None
    total, current = 0, -1
    seen_x, seen_y = set(), set()
    for i in range(last):
        begin = phase + i*unit
        for s in range(begin // segment, (begin+unit-1) // segment + 1):
            if current != s:
                current = s
                seen_x.clear()
                seen_y.clear()
            if i & xbits not in seen_x:
                seen_x.add(i & xbits)
                total += rx
            if i & ybits not in seen_y:
                seen_y.add(i & ybits)
                total -= ry
        if i+1 >= first:
            low = total if low is None else min(low, total)
            high = total if high is None else max(high, total)
    return low, high


def _refine(node, row, analysis):
    geom = row.get("geometry")
    n = row.get("elements")
    if geom and len(geom["shape"]) == 2:
        return _separate_rows(row, analysis[-1].get(node["inputs"][0]))
    if not geom or geom["shape"] != [n] or n > 65536:
        return row
    ramps, masks, pointers, facts, prefix, _ = analysis
    args = node["inputs"]
    load = node["operation"] == "tt.load"
    mask = args[1 if load else 2] if row["mask"] is not None else None
    full, empty = (0, n), (0, 0)
    must, may = masks.get(mask, (empty, full))
    if row["active"][0] == n:
        must = may = full
    if row["active"][1] == 0:
        must = may = empty
    info = dict(must=must, may=may, prefix=mask in prefix)
    r = dict(row, window=info)
    rx, bits = row["copies"], geom["packet_bits"]
    if (must, may) != (empty, full):
        r["active_groups"] = _meet(row["active_groups"], _count(bits, *must)*rx, _count(bits, *may)*rx)
    pointer = pointers.get(args[0])
    if pointer is None or len(pointer) != 4:
        return r
    root, delta, translation, unit = pointer
    segment = row["segment_bytes"]
    if unit != row["element_bytes"] or segment > 64:
        return r
    base, d = facts.get(root, _UNKNOWN)
    off, e = 0, 4096
    for term in translation:
        residue, modulus = facts.get(term, _UNKNOWN)
        off, e = off + residue, gcd(e, modulus)
    step = gcd(d, unit*e, segment)
    phases = tuple(range((base + off*unit) % step, segment, step))
    if n * len(phases) > 65536:
        return r
    # The base is an SSA pointer, optionally translated by the same SSA
    # scalar. Different arguments are not presumed disjoint.
    info.update(base=(root, translation), displacement=delta, phases=phases)
    bounds = [_segments(segment, unit, (p+delta) % segment, must, may, bits, rx, bits, rx)
              for p in phases]
    r["projected_segments"] = _meet(row["projected_segments"], min(x[2] for x in bounds),
                                     max(x[3] for x in bounds))
    return r


def refine_windows(graph, text, context, facts, rows):
    try:
        domains = {}
        analysis = _analyze(graph, text, context, facts, packet_masks=domains)
        nodes = [op for op in graph["nodes"] if op["operation"] in ("tt.load", "tt.store")]
        if len(rows) != len(nodes):
            return rows
    except _ERRORS:
        return rows
    result = []
    for node, row in zip(nodes, rows):
        try:
            refined = _refine(node, row, analysis)
            if row.get("mask") is not None and "geometry" in row:
                mask = node["inputs"][1 if node["operation"] == "tt.load" else 2]
                if mask in domains:
                    domain = domains[mask]
                    refined = dict(refined, packet_mask=domain)
                    if domain[0] in ("none", "all"):
                        count = row["packets"] if domain[0] == "all" else 0
                        refined["active_groups"] = _meet(refined["active_groups"], count, count)
            result.append(refined)
        except _ERRORS:
            result.append(row)
    return result


def joint_segments(items):
    """Sum per-site costs at a common base phase *before* taking extrema.
    Distinct instructions are never merged into one memory request.
    """
    shared = defaultdict(list)
    low = high = 0
    for x, y, lower, upper in items:
        if (x.get("row_separation") and x["row_separation"] == y.get("row_separation")
                and x["geometry"]["shape"] == y["geometry"]["shape"]):
            # A single segment sees at most one row. Ignore the row bits
            # when comparing packet membership within that segment.
            xb, yb = (s["geometry"]["packet_bits"] for s in (x, y))
            rows = x["geometry"]["shape"][0]
            if not (xb & ~yb & ~(rows-1)) and x["copies"] <= y["copies"]:
                upper = min(upper, 0)
            if not (yb & ~xb & ~(rows-1)) and y["copies"] <= x["copies"]:
                lower = max(lower, 0)
        a, b = x.get("window", {}), y.get("window", {})
        if ("base" not in a or "base" not in b or
                any(a[k] != b[k] for k in ("must", "may", "displacement", "phases"))):
            low += lower
            high += upper
            continue
        # A bitcast can make the same SSA offset denote different byte
        # translations. Constant displacements are already in bytes.
        scale = x["element_bytes"] if a["base"][1] or b["base"][1] else 1
        shared[a["base"], b["base"], scale, x["segment_bytes"], a["phases"]].append((x, y, lower, upper))
    for (_, _, _, segment, phases), group in shared.items():
        extrema = []
        for p in phases:
            l = h = 0
            for x, y, lower, upper in group:
                window = x["window"]
                phase = (p + window["displacement"]) % segment
                params = (x["geometry"]["packet_bits"], x["copies"], y["geometry"]["packet_bits"], y["copies"])
                if window["prefix"] and y["window"]["prefix"]:
                    lo, hi = _prefix_delta(segment, x["element_bytes"], phase,
                                           window["must"][1], window["may"][1], *params)
                else:
                    lo, hi, _, _ = _segments(segment, x["element_bytes"], phase,
                                             window["must"], window["may"], *params)
                l += lo
                h += hi
            extrema.append((l, h))
        original = [sum(t[2] for t in group), sum(t[3] for t in group)]
        try:
            l, h = _meet(original, min(a for a, _ in extrema), max(b for _, b in extrema))
        except ValueError:
            l, h = original
        low += l
        high += h
    return [low, high]
