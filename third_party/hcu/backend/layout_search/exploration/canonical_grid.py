"""Directed hardware-grid generation for performance-critical ports (R1).

The anchor domain supplies representative Blocked/MFMA factorizations over
sizePerThread, threadsPerWarp, warpsPerCTA and order. Production constructs
only the points consumed by its finite budget; the exhaustive iterator below
is reserved for explicit domain audits.
Anchors only seed the propagation engine (E); every derived layout is still
spread by propagation and legality remains exclusively with the native
inference engine — this module only composes textual encodings and never
interprets layout semantics.

The W dimension (num_warps) remains an orthogonal topology axis, supplied by
the existing topology sweep. Native inference validates every new request.
"""
from __future__ import annotations

from dataclasses import replace
from heapq import merge
from itertools import permutations, product

from ..layout_encodings import (BlockedSpec, MfmaSpec, DotOperandSpec, axis_bits,
                        blocked_encoding, dot_operand_encoding, log2_exact,
                        mfma_encoding, parse_blocked, parse_dot_operand,
                        parse_mfma)

GRID_ROLES = ('load-value', 'store-value', 'reduce-input', 'mma-result', 'mma-lhs', 'mma-rhs', 'atomic-value')
GRID_KINDS = frozenset({'soft-memory', 'reduction-input', 'coupled-compute', 'hard-atomic'})


def _compositions(total, parts):
    """Deterministic ordered compositions of ``total`` into ``parts`` slots."""
    if parts == 1:
        yield (total,)
        return
    for head in range(total + 1):
        for tail in _compositions(total - head, parts - 1):
            yield (head,) + tail


def axis_orders(rank, *, limit=None):
    """Full permutations for narrow ranks, a bounded set for wide ranks."""
    if limit is None or rank <= limit:
        return tuple(permutations(range(rank)))
    identity = tuple(range(rank))
    orders = {identity, identity[::-1]}
    for position in range(rank - 1):
        swapped = list(identity)
        swapped[position], swapped[position + 1] = swapped[position + 1], swapped[position]
        orders.add(tuple(swapped))
    return tuple(sorted(orders))


def enumerate_blocked_grid(shape, *, num_warps, wave_size=64, max_spt_axis_bits=4,
                           max_total_spt_bits=4, orders=None, order_limit=3):
    """All canonical Blocked factorizations of ``shape`` for one topology.

    Lane bits always sum to the wave size, warp bits to ``num_warps``; the
    per-thread vector width is bounded by ``max_spt_axis_bits`` per axis and
    ``max_total_spt_bits`` overall.  Masked lanes (more lane bits than axis
    bits) are retained: an idle-lane mapping is a legal exploration point.
    """
    rank = len(shape)
    if rank < 1:
        return
    bits = tuple(axis_bits(extent) for extent in shape)
    lane_bits = log2_exact(wave_size)
    warp_bits = log2_exact(num_warps)
    if orders is None:
        orders = axis_orders(rank, limit=order_limit)
    spt_choices = []
    for axis_bits_i in bits:
        spt_choices.append(tuple(1 << n for n in range(0, min(max_spt_axis_bits, axis_bits_i) + 1)))
    for lane_split in _compositions(lane_bits, rank):
        tpw = tuple(1 << n for n in lane_split)
        for warp_split in _compositions(warp_bits, rank):
            wpc = tuple(1 << n for n in warp_split)
            for spt in product(*spt_choices):
                if sum(n.bit_length() - 1 for n in spt) > max_total_spt_bits:
                    continue
                for order in orders:
                    yield BlockedSpec(spt, tpw, wpc, order)


def _bounded_factors(total, lower, upper):
    """Yield feasible power-of-two vectors in the old repr ordering.

    Prefix bounds prune impossible suffixes before constructing a vector.
    Only the few vectors requested by a bucket are visited.
    """
    rank = len(lower)
    low_suffix, high_suffix = [0] * (rank + 1), [0] * (rank + 1)
    for axis in range(rank - 1, -1, -1):
        low_suffix[axis] = low_suffix[axis + 1] + lower[axis]
        high_suffix[axis] = high_suffix[axis + 1] + upper[axis]
    if any(lo > hi for lo, hi in zip(lower, upper)) or not low_suffix[0] <= total <= high_suffix[0]:
        return

    def visit(axis, remaining, prefix):
        if axis == rank:
            yield prefix
            return
        lo = max(lower[axis], remaining - high_suffix[axis + 1])
        hi = min(upper[axis], remaining - low_suffix[axis + 1])
        for exponent in sorted(range(lo, hi + 1), key=lambda n: str(1 << n) + ','):
            yield from visit(axis + 1, remaining - exponent, (*prefix, 1 << exponent))

    yield from visit(0, total, ())


def _major_factors(total, rank, major):
    """Generate a resource split with the same first-maximum axis as before."""
    streams = []
    for peak in range(total + 1):
        lower = tuple(peak if axis == major else 0 for axis in range(rank))
        upper = tuple(peak - (axis < major) for axis in range(rank))
        streams.append(_bounded_factors(total, lower, upper))
    yield from merge(*streams, key=repr)


def iter_canonical_bucket_grid(shape, *, num_warps, wave_size=64, max_points=24,
                               max_spt_axis_bits=4, max_total_spt_bits=4,
                               orders=None, order_limit=3):
    """Construct bounded representatives directly from the feature buckets.

    Coarse and balanced anchors, bucket ordering, and ordering within each
    bucket match the former exhaustive selector.  Buckets contain lazy
    constrained factor generators, so reaching the requested count never
    constructs the unused Layout Cartesian product.  The explicit
    ``enumerate_blocked_grid`` iterator remains available for domain audits.
    """
    if type(max_points) is not int or max_points < 0:
        raise ValueError('max_points must be a finite non-negative integer')
    rank = len(shape)
    if not rank or not max_points:
        return
    bits = tuple(axis_bits(extent) for extent in shape)
    caps = tuple(min(max_spt_axis_bits, n) for n in bits)
    lane_bits, warp_bits = log2_exact(wave_size), log2_exact(num_warps)
    orders = tuple(dict.fromkeys(axis_orders(rank, limit=order_limit) if orders is None else orders))
    if not orders or min(caps) < 0 or max_total_spt_bits < 0:
        return
    selected, seen = [], set()

    def take(spec):
        if spec not in seen:
            selected.append(spec)
            seen.add(spec)
            return True
        return False

    last_lane = (1,) * (rank - 1) + (wave_size,)
    last_warp = (1,) * (rank - 1) + (num_warps,)
    # Preserve the original coarse anchor when it lies inside the requested
    # domain; custom caps must not acquire an out-of-domain forced point.
    coarse, remaining = [], min(4, sum(min(4, n) for n in bits))
    for n in bits:
        exponent = min(remaining, min(4, n))
        coarse.append(1 << exponent)
        remaining -= exponent
    if all(n.bit_length() - 1 <= cap for n, cap in zip(coarse, caps)) and \
            sum(n.bit_length() - 1 for n in coarse) <= max_total_spt_bits:
        spec = BlockedSpec(tuple(coarse), last_lane, last_warp, orders[0])
        if take(spec):
            yield spec
    # An equal lane split exists only when rank divides the wave's bit count.
    if len(selected) < max_points and lane_bits % rank == 0:
        balanced = (1 << (lane_bits // rank),) * rank
        spec = BlockedSpec((1,) * rank, balanced, last_warp, orders[0])
        if take(spec):
            yield spec
    if len(selected) >= max_points:
        return

    def bucket(total, lane_major, warp_major, order):
        for spt in _bounded_factors(total, (0,) * rank, caps):
            for lanes in _major_factors(lane_bits, rank, lane_major):
                for warps in _major_factors(warp_bits, rank, warp_major):
                    yield BlockedSpec(spt, lanes, warps, order)

    def take_next(stream):
        for spec in stream:
            if spec not in seen:
                take(spec)
                return spec
        return None

    active = []
    # Order is the last feature, retaining axis-order diversity before
    # deepening any one granularity/resource family.
    for total in range(min(max_total_spt_bits, sum(caps)) + 1):
        for lane_major in range(rank):
            for warp_major in range(rank):
                for order in sorted(orders):
                    stream = bucket(total, lane_major, warp_major, order)
                    spec = take_next(stream)
                    if spec is not None:
                        active.append(stream)
                        yield spec
                    if len(selected) >= max_points:
                        return
    while active and len(selected) < max_points:
        remaining = []
        for stream in active:
            spec = take_next(stream)
            if spec is not None:
                remaining.append(stream)
                yield spec
            if len(selected) >= max_points:
                return
        active = remaining


def canonical_bucket_grid(shape, *, num_warps, wave_size=64, max_points=24, **limits):
    return tuple(iter_canonical_bucket_grid(shape, num_warps=num_warps,
        wave_size=wave_size, max_points=max_points, **limits))


def enumerate_mfma_factorizations(spec: MfmaSpec, *, num_warps):
    """Vary only the warp factorization; instruction shape is not a search axis."""
    warp_bits = log2_exact(num_warps)
    for head in range(warp_bits + 1):
        yield replace(spec, warps_per_cta=(1 << head, 1 << (warp_bits - head)))


def iter_grid_port_encodings(port, *, num_warps, wave_size=64, max_points=24):
    """Generate one port's encodings only as the request scheduler needs them."""
    kind = port.get('encoding_kind')
    shape = tuple(port.get('shape', ()))
    if kind == 'blocked' or (kind is None and parse_blocked(port.get('encoding', ''))):
        natural = parse_blocked(port.get('encoding', ''))
        if natural is not None and len(natural.size_per_thread) != len(shape):
            return
        for spec in iter_canonical_bucket_grid(shape, num_warps=num_warps,
                wave_size=wave_size, max_points=max_points):
            yield blocked_encoding(spec)
    elif kind == 'mma':
        base = parse_mfma(port.get('encoding', ''))
        if base is None:
            base = next((value for seed in port.get('candidates', ())
                         if (value := parse_mfma(seed.get('encoding', ''))) is not None), None)
        if base is not None:
            for spec in enumerate_mfma_factorizations(base, num_warps=num_warps):
                yield mfma_encoding(spec)
    elif kind in ('dot_operand', 'dot_op'):
        base = parse_dot_operand(port.get('encoding', ''))
        if base is None:
            base = next((value for seed in port.get('candidates', ())
                         if (value := parse_dot_operand(seed.get('encoding', ''))) is not None), None)
        if base is not None:
            for parent in enumerate_mfma_factorizations(base.parent, num_warps=num_warps):
                yield dot_operand_encoding(DotOperandSpec(base.op_idx, parent, base.k_width))


def grid_port_encodings(port, **limits):
    return tuple(iter_grid_port_encodings(port, **limits))


def grid_request_streams(catalog, *, num_warps=None, max_points=24):
    """Return lazy per-port streams; creating streams creates no Layouts."""
    wave_size = catalog.get('wave_size', 64) or 64
    if num_warps is None:
        num_warps = catalog.get('candidate_stage', {}).get('topology') or catalog.get('num_warps', 1)
    seen = set()
    for op in catalog['operations']:
        if op['kind'] not in GRID_KINDS and not op.get('layout_mutable'):
            continue
        for role in GRID_ROLES:
            for ref in op.get('semantic_roles', {}).get(role, ()):
                side, index = ref['side'], ref['index']
                ports = op.get('operands' if side == 'operand' else 'results', ())
                if index >= len(ports):
                    continue
                port = ports[index]
                key = op['id'], side, index
                if key in seen or not port.get('tensor') or port.get('index_source'):
                    continue
                seen.add(key)
                def requests(key=key, port=port, role=role):
                    for encoding in iter_grid_port_encodings(port, num_warps=num_warps,
                            wave_size=wave_size, max_points=max_points):
                        yield ((*key, encoding), 'canonical-grid',
                               {'role': role, 'shape': tuple(port.get('shape', ()))})
                yield key, requests()


def grid_requests(catalog, *, num_warps=None, max_points=24, request_cap=4096):
    """Bounded compatibility collector; production schedules the port streams."""
    requests = []
    if request_cap < 1:
        return requests
    for _key, stream in grid_request_streams(catalog, num_warps=num_warps, max_points=max_points):
        for request in stream:
            requests.append(request)
            if len(requests) >= request_cap:
                return requests
    return requests
