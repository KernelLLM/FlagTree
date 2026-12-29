"""Plan a finite physical search domain before assembling operator mappings."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json

from .contracts import ContractError
from .loop_variants import CONTROLS
from .trial_frontier import Edit, GOALS, OBJECTIVES

SCORE_BATCH_SIZE = 800
# This constrains the *grammar* of a whole refinement, never a list of plans.
DOMAIN_SIZE = 1000
# Per W, goal and snapshot there are at most four distinct physical extrema.
# An ordered edge has three possible relations. A connected triple is a
# chain or a fork. Longer synchronized substitutions use a single cohort.
COARSE_BOUND = 1 + 5 * len(GOALS) * 2 * len(OBJECTIVES) + 5**2 * 3 * len(OBJECTIVES) + 5**3 * 2


def assignment_order(record):
    """Use the same canonical assignment tie break as the indexed v8 records."""
    if 'assignments' not in record:
        return ''
    data = [record['assignments'], record['arguments'], record['encodings']]
    return hashlib.sha256(json.dumps(data, separators=(',', ':')).encode()).hexdigest()


@dataclass(frozen=True)
class Axis:
    """A variable call and an optional set of already coordinated peers.

    Alternatives contain local kernel identities only. A sweep has one free
    endpoint. No launch product or full operator vector exists at this point.
    """
    call: str
    peers: tuple = ()
    relation: str = 'local'


@dataclass(frozen=True)
class Intent:
    axis: Axis
    key: str
    edit: Edit
    peers: tuple

    @cached_property
    def base(self):
        if not self.peers:
            return self.edit.waves, self.edit.goal, self.edit.scheduled
        waves = (self.edit.waves, *(e.waves for e in self.peers))
        if len(waves) == 2:
            return self.axis.relation, waves
        # Longer repeated/typed cohorts make one joint ownership decision.
        return self.axis.relation, (waves[0], waves[1], waves[-1])

    @cached_property
    def facets(self):
        edits = (self.edit, *self.peers)
        return (
            (self.axis.call, tuple(c for c, _ in self.axis.peers)),
            tuple((e.direct, e.baseline) for e in edits),
            tuple((e.goal, e.direction, e.scheduled) for e in edits),
            tuple(e.regions for e in edits),
            tuple(e.mode for e in edits),
            tuple(e.packets for e in edits),
            tuple(e.owners for e in edits),
            tuple(e.geometry.boundaries for e in edits),
            tuple(e.order for e in edits),
        )

    @cached_property
    def sparse(self):
        return tuple(sorted((*self.axis.peers, (self.axis.call, self.key))))

    @cached_property
    def boundary(self):
        """One exposed producer/consumer change at the original launch."""
        e = self.edit
        if e.scheduled or e.waves != e.original_waves or e.geometry.reductions:
            return False
        moved = [b for b in e.geometry.memory if b.changed]
        return len(moved) == 1 and (moved[0] in e.payload or moved[0].site.role == 'store-value')

    def preference(self, objective):
        # The free endpoint leads a sweep. The locked endpoints are compared
        # on the same objective only when two corridors compete.
        return (self.edit.preference(objective), tuple(e.preference(objective) for e in self.peers),
                self.axis.call, tuple(c for c, _ in self.axis.peers))


def _extrema(rows, exchange_only):
    if len(rows) == 1:
        return rows
    if exchange_only:
        # A connected triple or a secondary launch in a multi-call graph
        # serves as a minimum-exchange control.
        return [min(rows, key=lambda row: row.preference(2))]
    unique = {}
    for i in range(len(OBJECTIVES)):
        best = min(rows, key=lambda row: row.preference(i))
        unique[best.axis, best.key] = best
    return list(unique.values())


def _partition(groups, facet, check):
    split = defaultdict(list)
    for key, rows in groups.items():
        check()
        for row in rows:
            split[key, facet(row)].append(row)
    return split


class SearchDomain:
    """Whole-axis refinement of disjoint local, edge and connected domains."""

    def __init__(self, edits, check):
        self.edits = edits
        self.check = check
        self.groups = {a: defaultdict(list) for a in (1, 2, 3)}
        self.counts = Counter()
        self.references = set()
        self.stable = set()

    def add(self, axis, keys):
        peers = tuple(self.edits[key] for _, key in axis.peers)
        arity = min(3, 1 + len(peers))
        if arity == 2 and axis.relation not in ('binding', 'storage', 'corridor'):
            raise ContractError('Unclassified layout interface')
        if arity == 3 and axis.relation not in ('chain', 'fork'):
            raise ContractError('Unclassified layout cohort')
        for key in keys:
            self.check()
            row = Intent(axis, key, self.edits[key], peers)
            self.groups[arity][row.base].append(row)
            self.counts[axis.relation] += 1

    def solve(self, order):
        """Choose resolutions in physical units. A split is indivisible."""
        def solve_groups(groups, arity):
            result = {}
            for rows in groups.values():
                self.check()
                control = arity == 3 or len(order) > 1 and all(compress(row) for row in rows)
                for row in _extrema(rows, control):
                    result[row.sparse] = row
            return result

        def compress(row):
            edit = row.edit
            # A different buffer rotation or strip length changes the schedule
            # even when all visible operand encodings are identical.
            if edit.baseline and edit.mode in CONTROLS:
                return False
            if not (edit.geometry.memory or edit.geometry.matrices or edit.geometry.reductions):
                return False
            if not row.peers and edit.packet_local:
                return False
            if len(order) > 1:
                return not edit.frontier or any(not peer.frontier for peer in row.peers)
            if edit.geometry.matrices:
                return edit.waves not in edit.issue_waves or (
                    edit.mode.startswith('shared-') and edit.row_tiles and not edit.frontier)
            # Even at maximum occupancy, more than four 128-bit packets
            # of reduction state per lane make the launch choice critical.
            if edit.geometry.reductions and max(b.site.size * b.site.bits for b in edit.geometry.reductions) > (
                    edit.wave_size * 16 * 4 * 128):
                return edit.waves not in edit.issue_waves
            if not edit.geometry.reductions and edit.payload:
                return edit.waves not in edit.issue_waves
            return False

        chosen = {a: solve_groups(g, a) for a, g in self.groups.items()}
        bound = 1 + sum(map(len, chosen.values()))
        if bound > COARSE_BOUND or COARSE_BOUND > DOMAIN_SIZE:
            raise ContractError('Search axes violate the physical domain bound')
        report = dict(base_bound=bound, grammar_bound=COARSE_BOUND, directions=dict(self.counts),
                      refinements=[], objectives=list(OBJECTIVES))

        def marginal(row):
            # Measure a single ownership change at a fixed launch before
            # extending it to a different wave count or a second stage.
            if not row.peers and len(order) > 1 and row.boundary and not compress(row):
                return row.sparse
            if len(row.peers) == 1 and row.peers[0].baseline and not row.peers[0].geometry.matrices:
                if not compress(row):
                    return row.sparse
            return None

        def settled(row):
            if len(row.peers) != 1 or row.axis.peers[0] not in self.stable or compress(row):
                return None
            peer, = row.peers
            # A second full payload exchange makes a poor fixed reference.
            if peer.scheduled and peer.payload and sum(peer.geometry.cuts) < 2 * peer.payload[0].site.size and (
                    row.edit.baseline or row.boundary):
                return row.sparse
            return None

        def publication(row):
            if not row.peers and row.edit.direction == 'consumer':
                return marginal(row)
            return None

        def references(row):
            return row.sparse if all(x in self.references for x in row.sparse) else None

        def packet(row):
            if not row.peers and row.edit.packet_local:
                return row.axis.call, row.edit.regions, row.edit.packets, row.edit.owners
            return None

        def handoff(row):
            if row.edit.packet_handoff:
                return row.edit.regions, row.edit.packets, row.edit.owners
            return None

        axes = ('occurrence', 'control', 'direction', 'region', 'address', 'packet', 'owner', 'cut', 'assignment')
        facets = [('coordinated-packet', packet), ('settled', settled), ('marginal', marginal),
                  ('publication', publication), ('reference', references)]
        # Explore packet handoffs at secondary launches without multiplying
        # the fixed peers of a multi-call sweep.
        if len(order) == 1:
            facets.append(('packet-handoff', handoff))
        facets.extend((name, lambda row, i=i: None if compress(row) else row.facets[i])
                      for i, name in enumerate(axes))
        for facet, classify in facets:
            for arity in (2, 3, 1):
                groups = self.groups[arity]
                if not groups or all(len(rows) == 1 for rows in groups.values()):
                    continue
                split = _partition(groups, classify, self.check)
                if len(split) == len(groups):
                    continue
                solutions = solve_groups(split, arity)
                projected = bound - len(chosen[arity]) + len(solutions)
                allowed = projected <= DOMAIN_SIZE
                report['refinements'].append(dict(arity=arity, facet=facet, partitions=len(split),
                                                  projected=projected, enabled=allowed))
                if allowed:
                    self.groups[arity] = split
                    chosen[arity] = solutions
                    bound = projected

        # Only resolved substitutions are put into call order for assembly.
        bindings = {tuple(sorted(sparse, key=lambda row: order[row[0]])): None
                    for group in chosen.values() for sparse in group}
        report.update(structural_bound=bound, unique_substitutions=len(bindings),
                      resolved_by_arity={a: len(g) for a, g in chosen.items()})
        return bindings, report


def scoring_order(composed, edits):
    """Dispatch the entire domain in rounds of distinct launches and goals."""
    if len(composed) <= SCORE_BATCH_SIZE:
        return tuple(composed.values())
    groups = defaultdict(list)
    for sparse, plan in composed.items():
        if sparse:
            groups[tuple((c, edits[k].waves, edits[k].goal) for c, k in sparse)].append(plan)
    return (composed[()], *(plan for _, plan in sorted(
        ((i, plan) for group in groups.values() for i, plan in enumerate(group)), key=lambda row: row[0])))
