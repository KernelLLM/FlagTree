"""Paired active vector packets for one logical mask at one region visit.

A packet label is the projection of logical coordinates onto packet_bits.
Copies repeat a label. Neither active packets nor nominal packet capacity
is an observation of issued hardware instructions or of elapsed time.
"""
from collections import Counter
from math import prod


def mask_uniformity(graph, values):
    """Coordinate bits along which a mask is invariant, in TTGIR shape order."""
    invariant = {}
    for op in graph["nodes"]:
        if len(op["outputs"]) != 1:
            continue
        dst, = op["outputs"]
        value = values[dst]
        shape = value.get("shape")
        if not shape or value.get("element_type") != "i1":
            continue
        name, args = op["operation"], op["inputs"]
        if name == "tt.splat":
            invariant[dst] = prod(shape) - 1
        elif name in ("ttg.convert_layout", "tt.expand_dims"):
            # An inserted extent of one contributes no coordinate bits.
            invariant[dst] = invariant.get(args[0], 0)
        elif name == "tt.broadcast":
            source = values[args[0]]["shape"]
            free, stride = 0, 1
            for size, old in zip(shape, source, strict=True):
                if size <= 0 or size & (size - 1) or old not in (1, size):
                    raise ValueError("invalid-mask-broadcast")
                if old == 1:
                    free |= stride * (size - 1)
                stride *= size
            invariant[dst] = free
        elif name in ("arith.andi", "arith.ori", "arith.xori"):
            invariant[dst] = invariant.get(args[0], 0) & invariant.get(args[1], 0)
    return invariant


def _prefix(terms, first, last):
    """Sweep packet changes, not lanes. A label b first occurs at index b."""
    steps = Counter()
    total = 0
    for bits, weight in terms.items():
        label = 0
        while label < last:
            if label < first:
                total += weight
            else:
                steps[label] += weight
            if label == bits:
                break
            # Next larger submask, with no enumeration of the free bits.
            label = (label - bits) & bits
    low = high = total
    for index in sorted(steps):
        total += steps[index]
        low, high = min(low, total), max(high, total)
    return low, high


def _suffix(terms, end, first, last):
    """Walk a fixed high end backwards. The clip need not be a power of two."""
    seen = {bits: set() for bits in terms}
    total = 0
    low = high = 0 if end == last else None
    for i in range(end - 1, first - 1, -1):
        for bits, weight in terms.items():
            label = i & bits
            if label not in seen[bits]:
                seen[bits].add(label)
                total += weight
        if i <= last:
            low = total if low is None else min(low, total)
            high = total if high is None else max(high, total)
    return low, high


def _excess(x, rx, y, ry):
    """Largest rx*|X| - ry*|Y| for an arbitrary common subset of coordinates.

    For each shared label the remaining bits form a complete bipartite
    graph. To maximize the excess, select all X labels against one Y, or
    select nothing. A restricted window can only shrink this domain.
    """
    shared = 1 << (x & y).bit_count()
    fanout = 1 << (x & ~y).bit_count()
    return shared * max(0, rx * fanout - ry)


def _sparse(terms):
    positive = [(bits, w) for bits, w in terms.items() if w > 0]
    negative = [(bits, -w) for bits, w in terms.items() if w < 0]
    if len(positive) == len(negative) == 1:
        x, rx = positive[0]
        y, ry = negative[0]
        return -_excess(y, ry, x, rx), _excess(x, rx, y, ry)
    # More than two partitions may share the same mask. Cancel identical
    # projections first. The residual marginal bounds are conservative.
    return (-sum(r << b.bit_count() for b, r in negative),
            sum(r << b.bit_count() for b, r in positive))


def _project(rows):
    sites = [site for pair in rows for site in pair]
    shape = tuple(sites[0]["geometry"]["shape"])
    n = prod(shape)
    if not shape or any(type(s) is not int or s < 1 or s & (s - 1) for s in shape):
        raise ValueError("invalid-packet-shape")
    invariant = n - 1
    for site in sites:
        geom = site["geometry"]
        bits = geom["packet_bits"]
        if (tuple(geom["shape"]) != shape or n != site["elements"]
                or type(bits) is not int or not 0 <= bits < n
                or site["packets"] != site["copies"] << bits.bit_count()):
            raise ValueError("invalid-packet-projection")
        invariant &= site.get("uniform_mask_bits", 0)
    terms = Counter()
    for x, y in rows:
        for site, sign in ((x, 1), (y, -1)):
            bits = site["geometry"]["packet_bits"]
            # A broadcast predicate activates every value of each invariant
            # packet bit at once. Factor these labels into the multiplicity.
            terms[bits & ~invariant] += sign * (site["copies"] << (bits & invariant).bit_count())
    terms = {b: w for b, w in terms.items() if w}
    if not terms:
        return (0, 0), "equal-projection"
    if all(s["active_groups"][0] == s["active_groups"][1] for s in sites):
        value = sum(x["active_groups"][0] - y["active_groups"][0] for x, y in rows)
        return (value, value), "fixed-mask"

    windows = [s.get("window", {}) for s in sites]
    if (len(shape) == 1 and not invariant and all(w.get("prefix") is True for w in windows)
            and sum(1 << b.bit_count() for b in terms) <= 65536):
        first, last = sites[0]["active"]
        for w in windows:
            a, b = w["must"]
            c, d = w["may"]
            if a != 0 or c != 0 or not 0 <= b <= d <= n:
                raise ValueError("invalid-prefix-window")
            first, last = max(first, b), min(last, d)
        if first > last:
            raise ValueError("inconsistent-prefix")
        return _prefix(terms, first, last), "shared-prefix"

    domain = sites[0].get("packet_mask")
    if (len(shape) == 1 and not invariant and domain and domain[0] == "suffix"
            and all(s.get("packet_mask") == domain for s in sites)
            and n * len(terms) <= 65536):
        end = domain[1]
        first, last = 0, end
        for w in windows:
            a, b = w["must"]
            c, d = w["may"]
            if not 0 <= c <= d <= end <= n or (a < b and b != end):
                raise ValueError("invalid-suffix-window")
            first = max(first, c)
            if a < b:
                last = min(last, a)
        if first > last:
            raise ValueError("inconsistent-suffix")
        return _suffix(terms, end, first, last), "shared-suffix"

    low, high = _sparse(terms)
    # Also bound each instruction separately. This keeps sparse windows
    # and two-partition constraints useful for multi-instruction masks.
    lower = upper = 0
    for x, y in rows:
        a, b = (s["geometry"]["packet_bits"] for s in (x, y))
        rx, ry = x["copies"], y["copies"]
        lower += max(x["active_groups"][0] - y["active_groups"][1], -_excess(b, ry, a, rx))
        upper += min(x["active_groups"][1] - y["active_groups"][0], _excess(a, rx, b, ry))
    return (max(low, lower), min(high, upper)), "broadcast" if invariant else "shared-mask"


def refine_groups(rows, previous):
    """Intersect a shared-mask proof with the population-only envelope."""
    if not rows:
        return previous, "unchanged"
    if previous[0] == previous[1]:
        return previous, "fixed"
    try:
        (low, high), method = _project(rows)
        low, high = max(previous[0], low), min(previous[1], high)
        if low <= high:
            return [low, high], method
    except (KeyError, ValueError, IndexError, TypeError, OverflowError, AttributeError):
        pass
    return previous, "population"


def packet_work(items, delta, method):
    """Per-mask inputs for later resource pricing. Keep both sides because
    overlap and bottleneck selection cannot be computed on differences alone.
    Marginal intervals share the mask. Do not subtract their independent ends.
    """
    def side(index):
        sites = [item[index] for item in items]

        def bounds(key):
            return [sum(s[key][i] for s in sites) for i in (0, 1)]
        return dict(nominal_packets=sum(s["packets"] for s in sites),
                    active_groups=bounds("active_groups"), projected_bytes=bounds("projected_bytes"),
                    projected_segments=bounds("projected_segments"))

    return dict(sites=[i for i, _, _ in items], method=method,
                reference=side(1), candidate=side(2), active_group_delta=delta)
