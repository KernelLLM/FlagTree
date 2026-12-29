"""One free endpoint per sweep. Coordinated calls retain their own ABI."""
from collections import defaultdict
from itertools import combinations, product
from math import prod

from .operator_dependencies import storage_dependencies
from .operator_trials import Axis


def _is_control(call, edit):
    g = edit.geometry
    return (prod(call.grid) == 1 and not g.matrices and g.memory and
            all(b.site.size <= edit.wave_size for b in (*g.memory, *g.reductions)))


def _stream(edit):
    g = edit.geometry
    return not (g.matrices or g.reductions or g.protocols)


def _endpoints(keys, edits):
    """Internal variants remain independent where a collective uses them."""
    for key in keys:
        e = edits[key]
        if e.frontier:
            yield key


def _fixed_choices(keys, edits):
    """Use minimum-movement transfers, retaining distinct tied owners."""
    def priority(k):
        return edits[k].interface_priority

    def category(e):
        g = e.geometry
        if g.protocols:
            return e.direction if e.reordered else e.direct
        if g.reductions and not g.matrices:
            return e.waves, e.baseline
        if g.matrices:
            # Different K packets are distinct hardware choices. On small
            # fragments compare joint owner transfers before distributing
            # the operands to LDS in the scheduled graph.
            if e.mode.startswith('shared-'):
                return None
            if all(prod(b.site.tiles) <= e.original_waves for b in g.matrices):
                if e.scheduled and g.cuts:
                    return None
                return e.waves, e.mode, e.rule == 'handoff'
            return e.mode
        # A warp cannot load a longer contiguous packet than the
        # coordinates it actually owns. Keep the adjacent shorter grain.
        if any(b.grain * 2 < min(128 // (b.site.bits or 32), max(1, b.site.size // (e.waves * e.wave_size)))
               for b in e.payload if len(b.site.shape) == 1):
            return None
        return 'stream'

    groups = defaultdict(list)
    for key in keys:
        cell = category(edits[key])
        if cell is not None:
            groups[cell].append(key)
    if not groups and keys:
        return (min(keys, key=priority),)
    winners = []
    for values in groups.values():
        best = min(map(priority, values))
        owners = {}
        for k in sorted(values, key=priority):
            e = edits[k]
            if e.geometry.reductions or e.geometry.protocols:
                winners.append(k)
                break
            if priority(k)[:-1] == best[:-1]:
                owners.setdefault((e.waves, tuple(b.encoding for b in e.payload), e.scheduled), k)
        winners.extend(owners.values())
    return tuple(sorted(winners, key=priority))


def interface_sweeps(domain, graph, available, catalogs, source_ids):
    """Offer free-endpoint sweeps and return their sites for joint refinement."""
    edits = domain.edits
    stores = {(a, b) for a, b, _, _ in storage_dependencies(graph, catalogs, domain.check)}
    pairs, triples = set(), set()
    tensors = {t.name: (t.storage, t.offset, t.shape, t.strides, t.dtype, t.address_space)
               for t in graph.tensors}
    keys = {c: tuple(_endpoints(values, edits)) for c, values in available.items()}
    calls = [c for c in graph.calls if keys.get(c.id)]
    views = {c.id: {tensors[n] for n in c.buffers} for c in calls}
    anchors = {c.id: _fixed_choices(keys[c.id], edits) for c in calls}
    domain.references.update((c, k) for c, ks in anchors.items() for k in ks)

    def stable(k):
        e = edits[k]
        return e.interface_priority[:-1], not e.scheduled, e.order

    domain.stable.update((c, min(values, key=stable)) for c, values in anchors.items())
    schedule = {c: i for i, c in enumerate(graph.schedule)}
    neighbors = defaultdict(set)
    controls = {c.id for c in calls if _is_control(c, edits[keys[c.id][0]])}
    for a, b in combinations(calls, 2):
        domain.check()
        if a.stream != b.stream:
            continue
        if source_ids[a.id] == source_ids[b.id] and a.arguments == b.arguments and a.buffers == b.buffers:
            continue
        storage = (a.id, b.id) in stores or (b.id, a.id) in stores
        if storage or views[a.id].intersection(views[b.id]):
            neighbors[a.id].add(b.id)
            neighbors[b.id].add(a.id)
        elif abs(schedule[a.id] - schedule[b.id]) != 1 or (
                _stream(edits[keys[a.id][0]]) and _stream(edits[keys[b.id][0]])):
            # Unrelated copies already have independent packet sweeps.
            continue
        # Serial neighbors can both reduce elapsed time. This is not a
        # memory edge, and must never extend a connected component.
        relation = 'storage' if storage else 'corridor'
        for active, fixed in ((a.id, b.id), (b.id, a.id)):
            if fixed in controls:
                continue
            pairs.add(tuple(sorted((active, fixed))))
            for key in anchors[fixed]:
                domain.add(Axis(active, ((fixed, key),), relation), keys[active])
    # Extend a path only at an unambiguous joint or a scalar bridge.
    for center, adjacent in neighbors.items():
        if len(adjacent) != 2 and center not in controls:
            continue
        for left, right in combinations(sorted(adjacent), 2):
            domain.check()
            trio = {left, center, right}
            a, b, c = sorted(trio, key=schedule.get)
            if trio & controls:
                if center not in controls:
                    continue
                active = center
            elif neighbors[left] != {center} or neighbors[right] != {center}:
                continue
            else:
                active = c if b == center else center
            peers = sorted(trio - {active})
            chain = b == center
            fixed = [anchors[p] for p in peers]
            if not chain and center not in controls:
                # Two independent inputs supply a common reference.
                fixed = [(min(opts, key=lambda k: edits[k].interface_priority),) for opts in fixed]
            triples.add(tuple(sorted(trio)))
            for pair in product(*fixed):
                domain.add(Axis(active, tuple(zip(peers, pair)), 'chain' if chain else 'fork'), keys[active])
    return stores, pairs, triples
