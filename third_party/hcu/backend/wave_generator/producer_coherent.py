"""Build coordinated assignments from the native normalized use-def graph."""

from collections import defaultdict
from dataclasses import dataclass


FOLDABLE_SOURCES = {"arith.constant", "tt.splat", "tt.make_range"}


class FoldOnlyVariations:
    """Identify candidates differing only in the layouts of structural leaves.

    The key retains the concrete result and operand types of real operations,
    including the demand at each consumer of a foldable source. Source-side
    relayouts of scalar splats, constants, and ranges get one representative
    per real port configuration. This is a static finalist diversity rule.
    """

    def __init__(self, model):
        native = model.native
        operands, results = defaultdict(list), defaultdict(list)
        for group in native["groups"]:
            results[group["producer"]].append(group["result"])
            for use in group["uses"]:
                operands[use["op"]].append(use["port"])
        self.foldable = {
            node for node, item in native["ops"].items()
            if item["op"] in FOLDABLE_SOURCES and item["status"] == "structural"
            and node in results and node not in operands
        }
        types = native["types"]
        self.profiles = {}
        for node, labels in model.domains.items():
            if len(labels) < 2 or node in self.foldable:
                continue
            ports = operands[node] + results[node]
            if ports:
                profile = {label: tuple(types[port[label]] for port in ports) for label in labels}
            else:
                profile = {label: (label,) for label in labels}
            if len(set(profile.values())) > 1:
                self.profiles[node] = profile
        self.scope = tuple(self.profiles)

    def signature(self, assignment):
        return tuple(profile[assignment[node]] for node, profile in self.profiles.items())

    def exclude(self, assignment):
        matching = {}
        for node, profile in self.profiles.items():
            selected = profile[assignment[node]]
            matching[node] = frozenset(label for label, value in profile.items() if value == selected)
        return _ExcludePortConfiguration(self.scope, matching)


@dataclass(frozen=True)
class _ExcludePortConfiguration:
    scope: tuple
    matching: dict
    limit = 0

    def lower(self, partial):
        return int(all(partial.get(node) in self.matching[node] for node in self.scope))


@dataclass(frozen=True)
class _Move:
    requested_by: str
    peer: str
    matches: dict
    upstream: bool

    def choices(self, label, current):
        ports = self.matches[label]
        already_matched = ports.get(current, frozenset())
        return (choice for choice, matched in ports.items() if matched - already_matched)


def _moves(model, foldable):
    """Index concrete port matches in both directions for each SSA edge."""
    domains, native = model.domains, model.native
    ops, types = native["ops"], native["types"]
    edges = defaultdict(list)
    for group in native["groups"]:
        producer = group["producer"]
        # Block arguments have no writable producer. Keep conversions at
        # region boundaries, which can still contribute to the full score.
        if producer not in ops or ops[producer]["block"] != group["block"]:
            continue
        if len(domains[producer]) < 2:
            continue
        for use in group["uses"]:
            consumer = use["op"]
            if consumer != producer and ops[consumer]["block"] == group["block"]:
                edges[producer, consumer].append((group["result"], use["port"]))
    incoming, outgoing = defaultdict(list), defaultdict(list)
    for (producer, consumer), ports in edges.items():
        supplied = {label: tuple(types[result[label]] for result, _ in ports)
                    for label in domains[producer]}
        requested = {label: tuple(types[operand[label]] for _, operand in ports)
                     for label in domains[consumer]}
        upstream = {label: {} for label in requested}
        downstream = {label: {} for label in supplied}
        for source, result_types in supplied.items():
            for target, operand_types in requested.items():
                equal = frozenset(index for index, (left, right) in
                                  enumerate(zip(result_types, operand_types)) if left == right)
                if equal:
                    upstream[target][source] = equal
                    downstream[source][target] = equal
        incoming[consumer].append(_Move(consumer, producer, upstream, True))
        if len(domains[consumer]) > 1:
            outgoing[producer].append(_Move(producer, consumer, downstream, False))
    moves = {}
    for node in ops:
        parents = sorted(incoming[node], key=lambda move: (move.peer in foldable, move.peer))
        peers = sorted(outgoing[node], key=lambda move: move.peer)
        moves[node] = tuple(parents + peers)
    return moves


@dataclass(frozen=True)
class _State:
    chosen: dict
    pending: tuple
    upstream: int = 0
    real_upstream: int = 0


def _seed_states(model, moves, foldable, node, label, score, visit, beam_width, max_steps):
    beam = [_State({node: label}, moves[node])]
    for _ in range(max_steps):
        options = []
        for state in beam:
            if not state.pending:
                continue
            move, *tail = state.pending
            tail = tuple(tail)
            options.append(_State(state.chosen, tail, state.upstream, state.real_upstream))
            if move.peer in state.chosen:
                continue
            current = model.ordinary[move.peer]
            for choice in move.choices(state.chosen[move.requested_by], current):
                chosen = state.chosen | {move.peer: choice}
                upstream = state.upstream + move.upstream
                real_upstream = state.real_upstream + (move.upstream and move.peer not in foldable)
                next_state = _State(chosen, moves[move.peer] + tail, upstream, real_upstream)
                options.append(next_state)
                if real_upstream:
                    visit(chosen)
        active = [state for state in options if state.pending]
        if not active:
            break
        by_price = sorted(active, key=lambda state: (score(state.chosen), -state.real_upstream))
        by_path = sorted(active, key=lambda state: (-state.real_upstream, -state.upstream,
                                                     score(state.chosen)))
        # Retain a path that can resolve upstream dependencies even when its
        # intermediate assignment is expensive or has an unpriced mismatch.
        beam = [by_path[0]]
        for state in by_price:
            if state not in beam:
                beam.append(state)
            if len(beam) == beam_width:
                break


def coordinated_assignments(model, seeds, *, max_candidates=64, beam_width=4, max_steps=96,
                            variations=None):
    """Return complete, price-ranked warm assignments from consumer seeds.

    A backward step selects an actual producer label for at least one exact
    typed operand of the requesting consumer. Each selected operation can
    request layouts from its own inputs and offer compatible layouts to other
    consumers. Leaving an existing conversion is always an available branch.
    Every returned assignment traverses at least one non-foldable producer.
    """
    if min(max_candidates, beam_width - 1, max_steps) < 1:
        raise ValueError("Coherent search needs positive limits and at least two beam paths")
    variations = variations if variations is not None else FoldOnlyVariations(model)
    ordinary = model.ordinary
    original = variations.signature(ordinary)
    moves = _moves(model, variations.foldable)
    scored, winners = {}, {}

    def evaluate(chosen):
        key = tuple(sorted((node, label) for node, label in chosen.items() if label != ordinary[node]))
        if key not in scored:
            scored[key] = model.score(ordinary | dict(key))
        return scored[key], key

    def score(chosen):
        return evaluate(chosen)[0]

    def visit(chosen):
        value, key = evaluate(chosen)
        if not value.is_finite():
            return
        assignment = ordinary | dict(key)
        signature = variations.signature(assignment)
        old = winners.get(signature)
        if (signature != original and (old is None or (value, key) < old)
                and all(bound.lower(assignment) <= bound.limit for bound in model.constraints)):
            winners[signature] = value, key

    for node, labels in seeds.items():
        if node in variations.foldable:
            continue
        for label in dict.fromkeys(labels):
            if label not in model.domains[node]:
                raise ValueError(f"Seed {node} has layout outside its native domain: {label}")
            if any(move.upstream and move.peer not in variations.foldable
                   and any(move.choices(label, ordinary[move.peer]))
                   for move in moves.get(node, ())):
                _seed_states(model, moves, variations.foldable, node, label, score, visit,
                             beam_width, max_steps)
    return [ordinary | dict(key) for _, key in sorted(winners.values())[:max_candidates]]
