"""Scoped service bounds for repeated loads and multi-output reductions."""
from collections import defaultdict
from dataclasses import replace
from math import prod, log2

from . import prices
from .prices import REF_GRID

# Empirical extra cost above the scalar instruction for each additional
# merged result group, expressed at the reference grid.
EXTRA_US = 33.0
PRICE_DELTA = 12.0


def ancestors(ops, defs, name):
    seen = set()
    stack = [name]
    while stack:
        idx = defs.get(stack.pop())
        if idx is not None and idx not in seen:
            seen.add(idx)
            stack.extend(ops[idx].args)
    return seen


def fork_features(graph):
    if (graph.program.warps != 4 or not graph.reductions or any(p.dtype != 'f32' for p in graph.packets.values())):
        return None
    ops = graph.program.ops
    stores = [ops[i] for i in graph.accesses if ops[i].name == 'tt.store']
    if len(stores) < 2:
        return None
    width = max(len(a.offsets) for a in graph.accesses.values())
    full = [s for s in stores if len(graph.accesses[s.index].offsets) == width]
    stats = [s for s in stores if len(graph.accesses[s.index].offsets) < width]
    if not full or not stats:
        return None
    defs = {o.result: o.index for o in ops if o.result}

    def upstream(arg):
        return ancestors(ops, defs, arg)

    main = set().union(*(upstream(s.args[1]) for s in full))
    side = {s.index: upstream(s.args[1]) for s in stats}
    common = main.intersection(set().union(*side.values()))
    merged = {graph.origin[i] for i, e in enumerate(graph.events) if e.kind == 'partial_st'}
    roots = {i for i in common if ops[i].name == 'math.rsqrt' and upstream(ops[i].args[0]) & merged}
    if not roots:
        return None
    # Only count shuffles on paths that also emit a statistic from the main computation.
    active = {graph.origin[i] for i, e in enumerate(graph.events) if e.port == 'exchange'}
    converts = {
        i
        for path in side.values() if path & merged for i in path - main
        if i in active and ops[i].name == 'ttg.convert_layout'
    }
    h = sum(e.kind == 'rsqrt' and graph.origin[i] in roots for i, e in enumerate(graph.events)) / graph.program.warps
    words = sum(prod(ops[i].type.shape) for i in converts)
    return h, len(roots), words


def coalesced(graph):
    # Deduplicate payload budget per load, preserving packet latency and all
    # request counts. Only applies to auxiliary broadcasts on a forked path.
    width = max(len(a.offsets) for a in graph.accesses.values())
    broadcast = {op.args[0] for op in graph.program.ops if op.name == 'tt.broadcast'}
    groups = defaultdict(list)
    for eid, p in graph.packets.items():
        i = graph.origin[eid]
        if (p.direction == 'load' and len(graph.accesses[i].offsets) < width
                and graph.program.ops[i].result in broadcast):
            groups[i].append(eid)
    events = list(graph.events)
    saved = 0.
    for ids in groups.values():
        covered = defaultdict(int)
        total = 0
        for e in ids:
            for window, mask in graph.packets[e].masks128:
                covered[window] |= mask
                total += mask.bit_count()
        if len(covered) > 2 or not total:
            continue
        share = sum(mask.bit_count() for mask in covered.values()) / total
        for e in ids:
            saved += events[e].issue * (1 - share)
            events[e] = replace(events[e], issue=events[e].issue * share)
    return replace(graph, events=tuple(events)) if saved else graph


def penalty(graph, features):
    h, n, words = features
    scale = graph.grid / prices.REF_GRID
    # First group overlaps. Three quarters of the statistic exchange
    # is exposed in the four-warp domain. Both are empirical approximations.
    extra = max(0, h - n)
    exchange = words * prices.SCRATCH[1] * prices.REF_SCALE * scale
    return dict(groups=h, roots=n, converted=words, exchange=exchange, calc=(40 + EXTRA_US) * extra * scale,
                move=.75 * exchange)


def _loads(graph):
    """Counts at the launch grid, normalized against the reference grid."""
    if not graph.reductions or any(p.dtype != 'f32' for p in graph.packets.values()):
        return dict(units=0., ordinary=0., short128=0)
    groups = defaultdict(list)
    for i, p in graph.packets.items():
        groups[graph.origin[i]].append(p)
    ordinary = extra = short = 0
    for packets in groups.values():
        q64 = sum(len(p.masks64) for p in packets)
        q128 = sum(len(p.masks128) for p in packets)
        ordinary += q64 + q128
        if packets[0].direction != 'load':
            continue
        u = len({k for p in packets for k, _ in p.masks128})
        if u <= 2:
            delta = max(0., graph.program.lanes * q128 / max(2, u) - q64 - q128)
            extra += delta
            if delta:
                short += q128
    factor = graph.grid / prices.REF_GRID
    return dict(units=(ordinary + extra) * factor if extra else 0., ordinary=ordinary * factor, short128=short)


def group_units(graph):
    raw = _loads(graph)
    if not raw['short128']:
        return 0., 0
    ops = graph.program.ops
    width = max(len(a.offsets) for i, a in graph.accesses.items() if ops[i].name == 'tt.load')
    broadcast = {o.args[0] for o in ops if o.name == 'tt.broadcast'}
    by_op = defaultdict(list)
    for eid, p in graph.packets.items():
        i = graph.origin[eid]
        if (p.direction == 'load' and len(graph.accesses[i].offsets) < width and ops[i].result in broadcast):
            by_op[i].append(p)
    groups = defaultdict(list)
    for packets in by_op.values():
        unique = {j for p in packets for j, _ in p.masks128}
        if len(unique) > 2:
            continue
        key = tuple(sorted((p.warp, p.vector, p.masks128) for p in packets))
        count = sum(len(p.masks128) for p in packets)
        groups[key].append(count)
    adjustment = sum(2 * max(group) - sum(group) for group in groups.values())
    return raw['units'] + graph.program.lanes / 2 * adjustment * graph.grid / REF_GRID, len(groups)


def replicated_windows(graph):
    """Return (unique, total) in 128-B windows, or (0, 0) outside calibration."""
    if not graph.reductions or sum(o.name == 'tt.load' for o in graph.program.ops) != 1:
        return 0, 0
    if any(p.dtype != 'f32' for p in graph.packets.values()):
        return 0, 0
    loads = [p for p in graph.packets.values() if p.direction == 'load']
    if (not loads or len(loads) != graph.program.warps or len({p.warp for p in loads}) != len(loads)):
        return 0, 0
    masks = loads[0].masks128
    if (not 0 < len(masks) <= 2 or any(mask != (1 << 128) - 1 for _, mask in masks)
            or any(p.masks128 != masks for p in loads)):
        return 0, 0
    return len(masks), len(masks) * len(loads)


def pressure(graph):
    """Scaled short-load count, with a price adjustment for full replication."""
    units, groups = group_units(graph)
    demand = 1.5 * units
    if not demand:
        return demand, groups
    windows, total = replicated_windows(graph)
    if windows:
        demand += PRICE_DELTA * (2 * windows - total) * graph.grid / REF_GRID
        warps = graph.program.warps
        if warps in (1, 2, 4) and sum(p.direction == "store" for p in graph.packets.values()) == 1:
            original = PRICE_DELTA * (2 / warps - 1)
            interpolated = PRICE_DELTA * (1 - 0.75 * log2(warps))
            demand += graph.grid / REF_GRID * total * (interpolated - original)
    return demand, groups
