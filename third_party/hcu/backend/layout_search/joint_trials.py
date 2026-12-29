"""Bound and cover sparse substitutions before assembling a serial operator."""
from collections import Counter, defaultdict
from math import prod

from .operator_trials import DOMAIN_SIZE
from .cta_partition import COMPUTE_UNITS
from .trial_frontier import OBJECTIVES


def _chains(edges):
    readers = defaultdict(set)
    for writer, reader in edges:
        readers[writer].add(reader)
    return {(a, b, c) for a, b in edges for c in readers[b]}


def _small_stage(call, edits):
    """The original CTA can visit every observed main tile in one pass."""
    if prod(call.grid) != 1:
        return False
    for edit in edits:
        if edit.geometry.matrices or not edit.payload:
            return False
        if any(b.site.size > edit.wave_size * edit.original_waves for b in edit.payload):
            return False
    return True


def _preserve_control(edits):
    if all(e.direct for e in edits):
        return any(e.mode != 'identity' for e in edits)
    return (len({e.waves for e in edits}) == 1 and all(e.mode == 'identity' for e in edits)
            and any(e.goal == 'control' and not e.direct for e in edits))


class JointTrials:
    """All keys name native-verified local variants. B0 occupies one implicit slot."""

    def __init__(self, domain, graph, available, order, origins, sites):
        self.edits = domain.edits
        self.references = domain.references
        self.check = domain.check
        self.keys = {c: tuple(keys) for c, keys in available.items() if keys}
        self.calls = {c.id: c for c in graph.calls}
        self.order = order
        self.position = {c: i for i, c in enumerate(graph.schedule)}
        self.origins = origins
        edges, pairs, triples = sites
        self.edges = {(a, b) for a, b in edges if a in self.keys and b in self.keys}
        self.strong = {tuple(sorted(pair)) for pair in self.edges}
        self.pairs = pairs | self.strong
        self.chains = _chains(self.edges)
        self.triples = triples | {tuple(sorted(t)) for t in self.chains}
        self.stats = Counter()
        self.best = {}
        for c, keys in self.keys.items():
            self.check()
            self.best[c] = tuple(min(keys, key=lambda k: self.edits[k].preference(i))
                                 for i in range(len(OBJECTIVES)))

    def _pins(self, *items):
        return tuple(sorted(items, key=lambda item: self.order[item[0]]))

    def _family(self, selected, proposals, label):
        """Commit a complete physical family or none of it, including on timeout."""
        extra = set()
        for pins in proposals:
            self.check()
            if pins in selected:
                continue
            extra.add(pins)
            if len(selected) + len(extra) >= DOMAIN_SIZE:
                self.stats[label + ':over_budget'] += 1
                return False
        self.stats[label] += len(extra)
        selected.update(extra)
        return True

    def _paths(self, consecutive):
        # The first two stages optimize the same quantity. The last stage
        # can use an independent objective and a different wave count.
        for a, b, c in sorted(self.chains):
            self.check()
            adjacent = self.position[a] + 2 == self.position[b] + 1 == self.position[c]
            if adjacent != consecutive:
                continue
            for x, y in zip(self.best[a], self.best[b]):
                yield self._pins((a, x), (b, y))
                for z in self.best[c]:
                    yield self._pins((a, x), (b, y), (c, z))

    def _distance(self, site, other):
        return abs(self.position[site] - self.position[other])

    def _reserve_paths(self, seed, paths):
        selected = seed | paths
        if len(selected) < DOMAIN_SIZE:
            return selected
        # Only ordinary sweeps may give up repeated contexts. A typed origin
        # takes precedence even when the same pair is also an interface sweep.
        contexts = defaultdict(list)
        for pair in seed - paths:
            self.check()
            if len(pair) != 2 or pair in self.origins:
                continue
            left, right = pair
            if (left in self.references) == (right in self.references):
                continue
            active, fixed = (right, left) if left in self.references else (left, right)
            site, peer = active[0], fixed[0]
            weak = tuple(sorted((site, peer))) not in self.strong
            rank = (weak, self._distance(site, peer), self.edits[fixed[1]].interface_priority,
                    self.position[peer])
            contexts[active].append((rank, pair))
        groups = defaultdict(set)
        for (site, key), rows in contexts.items():
            self.check()
            witness = min(rows)[1]
            edit = self.edits[key]
            for rank, pair in rows:
                if pair != witness:
                    selected.remove(pair)
                    groups[rank[:2], site, edit.waves, edit.scheduled, edit.goal, edit.direction].add(pair)
        if len(selected) >= DOMAIN_SIZE:
            return None

        def refinement_order(item):
            cell, group = item
            return cell[0], len(group), cell[1:]

        for _, group in sorted(groups.items(), key=refinement_order):
            self.check()
            if len(selected) + len(group) < DOMAIN_SIZE:
                selected.update(group)
        return selected

    def _short_roles(self, selected):
        small, plain = set(), set()
        for site, keys in self.keys.items():
            self.check()
            rows = [self.edits[k] for k in keys]
            if _small_stage(self.calls[site], rows):
                small.add(site)
            if not any(e.geometry.matrices or e.geometry.reductions or e.geometry.protocols for e in rows):
                plain.add(site)
        for sites in sorted(self.triples):
            for site in sites:
                self.check()
                if site not in small:
                    continue
                a, b = sorted(set(sites) - {site})
                if a in plain or b in plain:
                    continue
                for x, y in dict.fromkeys(zip(self.best[a], self.best[b])):
                    proposals = (self._pins((a, x), (b, y), (site, k)) for k in self.keys[site])
                    self._family(selected, proposals, 'short_stage')

    def _wave_controls(self, selected):
        # Index each role separately. Equal launch sizes do not justify a
        # product of unrelated ownership choices at the two endpoints.
        original = []
        groups = defaultdict(lambda: defaultdict(list))
        for site, keys in self.keys.items():
            for key in keys:
                self.check()
                e = self.edits[key]
                if e.mode == 'identity':
                    if e.direct:
                        groups[site, 'direct'][e.waves].append(key)
                        if e.waves == e.original_waves:
                            original.append(((site, key),))
                    if e.baseline:
                        groups[site, 'baseline'][e.waves].append(key)
                    if e.rule == 'natural':
                        groups[site, 'natural'][e.waves].append(key)
                    if e.goal == 'collective' and e.payload:
                        shapes = tuple(b.site.shape for b in e.payload)
                        groups[site, 'collective'][e.waves, shapes].append(key)
                elif e.direct and e.mode.startswith('shared-'):
                    groups[site, 'descriptor'][e.waves].append(key)

        def reference(key):
            edit = self.edits[key]
            return edit.interface_priority[:-1], edit.preference(2), key

        def aligned(pairs, left, right):
            for pair in sorted(pairs):
                self.check()
                directions = (pair,) if left == right else (pair, pair[::-1])
                for a, b in directions:
                    first, second = groups[a, left], groups[b, right]
                    for bucket in sorted(first.keys() & second.keys()):
                        xs, ys = first[bucket], second[bucket]
                        x0, y0 = min(xs, key=reference), min(ys, key=reference)
                        for x in xs:
                            yield self._pins((a, x), (b, y0))
                        for y in ys:
                            if y != y0:
                                yield self._pins((a, x0), (b, y))

        self._family(selected, original, 'original')
        self._family(selected, aligned(self.strong, 'collective', 'collective'), 'reduction')
        self._family(selected, aligned(self.pairs, 'descriptor', 'natural'), 'descriptor')
        self._family(selected, aligned(self.strong, 'baseline', 'direct'), 'storage_control')
        self._family(selected, aligned(self.pairs - self.strong, 'baseline', 'direct'), 'peer_control')

    def _packet_peers(self):
        """Match useful work per lane when adjacent streams share an input.

        Equal wave counts need not give equal packet depth for different tile
        shapes. Each sweep fixes just one efficient peer, so the number of
        trials grows with the sum of the two domains, never their product.
        """
        def packets(site):
            groups = defaultdict(list)
            for key in self.keys[site]:
                self.check()
                edit = self.edits[key]
                g = edit.geometry
                if (edit.scheduled or edit.mode != 'identity' or g.reductions or g.matrices or
                        g.protocols or not edit.payload or not (edit.packet_local or edit.baseline)):
                    continue
                if any(b.replicas != 1 or not b.site.bits or not b.packet_span for b in edit.payload):
                    continue
                size = max(b.site.size * b.site.bits for b in edit.payload)
                lanes = edit.waves * edit.wave_size
                if size % lanes == 0 and size // lanes <= 128:
                    groups[size // lanes].append(key)
            return groups

        for a, b in sorted(self.pairs - self.strong):
            if (self._distance(a, b) != 1 or self.calls[a].grid != self.calls[b].grid or
                    prod(self.calls[a].grid) >= COMPUTE_UNITS):
                continue
            left, right = packets(a), packets(b)
            for depth in sorted(left.keys() & right.keys()):
                xs, ys = left[depth], right[depth]
                x0 = min(xs, key=lambda k: self.edits[k].preference(2))
                y0 = min(ys, key=lambda k: self.edits[k].preference(2))
                if self.edits[x0].waves == self.edits[y0].waves:
                    continue
                for x in xs:
                    yield self._pins((a, x), (b, y0))
                for y in ys:
                    if y != y0:
                        yield self._pins((a, x0), (b, y))

    def _cover(self, rows):
        """Vary each endpoint in turn. Keep witnesses from all directions."""
        selected = set()
        witnesses = {}

        def nominate(cell, rank, pins):
            current = witnesses.get(cell)
            if current is None or (rank, pins) < current:
                witnesses[cell] = rank, pins

        for pins in rows:
            self.check()
            if len(pins) == 1:
                selected.add(pins)
                continue
            edits = [self.edits[k] for _, k in pins]
            if pins in self.origins or _preserve_control(edits):
                selected.add(pins)
            pair = len(pins) == 2
            strong = pair and tuple(sorted(c for c, _ in pins)) in self.strong
            for i, (site, key) in enumerate(pins):
                fixed = pins[:i] + pins[i+1:]
                # Only weak pairs may share a witness across different sites.
                position = site if strong or not pair else None
                distance = min(self._distance(site, c) for c, _ in fixed)
                edit = edits[i]
                rank = (distance, edit.interface_priority, edit.rank, self.position[site], key)
                nominate(('fixed', fixed, position, edit.waves), rank, pins)
            if pair:
                launches = tuple((c, self.edits[k].waves) for c, k in pins)
                nominate(('pair', launches), tuple(e.interface_priority for e in edits), pins)
        selected.update(p for _, p in witnesses.values())
        return selected

    def solve(self, seed, analysis):
        """Return bindings in call order, preserving the existing seed order."""
        paths = set()
        original = set(seed)
        if not self._family(paths, self._paths(True), 'consecutive'):
            analysis['joint_trials'] = dict(self.stats)
            return seed
        expanded = self._reserve_paths(original, paths)
        if expanded is None:
            analysis['joint_trials'] = dict(self.stats, insufficient_context_space=True)
            return seed
        # Repeated contexts already covered by the seed must not crowd out
        # independent assignments. The final cover also sees the new controls.
        covered = self._cover(expanded)
        self._family(covered, self._paths(False), 'nonconsecutive')
        self._short_roles(covered)
        self._wave_controls(covered)
        selected = self._cover(covered)
        self._family(selected, self._packet_peers(), 'packet_peers')
        offered = expanded | covered | selected
        self.stats.update(seed=len(seed), added=len(offered - original), displaced=len(original - offered),
                          covered=len(offered - selected), eligible=len(selected))
        counts = Counter(min(3, len(p)) for p in selected)
        analysis.update(joint_trials=dict(self.stats), unique_substitutions=len(selected),
                        structural_bound=len(selected) + 1,
                        resolved_by_arity={a: counts[a] for a in (1, 2, 3)})

        def physical_order(pins):
            return tuple((self.order[c], self.edits[k].order, k) for c, k in pins)

        retained = {p: None for p in seed if p in selected}
        retained.update(dict.fromkeys(sorted(selected - original, key=physical_order)))
        return retained
