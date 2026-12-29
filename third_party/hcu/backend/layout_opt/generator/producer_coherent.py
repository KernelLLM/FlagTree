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


class _SharedGroup:
    """Prepare compatible consumer changes for one SSA conversion group."""

    def __init__(self, work, domains, ordinary, ops, block):
        self.producer = work.producer
        self.result = work.result
        self.ordinary_source = work.result[ordinary[self.producer]]
        self.sources = defaultdict(list)
        for label in domains[self.producer]:
            if label != ordinary[self.producer]:
                self.sources[work.result[label]].append(label)
        self.ports = defaultdict(list)
        for node, port in work.uses:
            if node != self.producer and ops[node]["block"] == block:
                self.ports[node].append(port)
        self.domains = domains
        self.ordinary = ordinary
        self.projections = {}

    def projection(self, source):
        if source not in self.projections:
            changes = []
            for node, ports in self.ports.items():
                baseline = tuple(port[self.ordinary[node]] for port in ports)
                choices = []
                for label in self.domains[node]:
                    targets = tuple(port[label] for port in ports)
                    if any(target == source and before != source
                           for target, before in zip(targets, baseline)):
                        remaining = len(set(targets) - {source})
                        choices.append((remaining, -targets.count(source), label))
                if choices:
                    _, _, label = min(choices, key=lambda choice: choice[:2])
                    changes.append((node, label))
            self.projections[source] = tuple(changes)
        return self.projections[source]

    def source_choices(self, chosen, anchors):
        if self.producer in chosen:
            return (chosen[self.producer],)
        targets = dict.fromkeys(port[chosen[node]] for node in anchors for port in self.ports[node]
                                if port[chosen[node]] != self.ordinary_source)
        return dict.fromkeys(label for target in targets for label in self.sources[target])


def _joint_scheduler(model, foldable, score):
    from .mixed_layout import ConversionWork

    ops = model.native["ops"]
    incident = defaultdict(list)
    for block, _, term in model.terms:
        if type(term) is not ConversionWork or term.producer not in ops:
            continue
        if ops[term.producer]["block"] != block or len(model.domains[term.producer]) < 2:
            continue
        group = _SharedGroup(term, model.domains, model.ordinary, ops, block)
        if len(group.ports) > 1 and any(len(model.domains[node]) > 1 for node in group.ports):
            for node in (group.producer, *group.ports):
                incident[node].append(group)

    def best(chosen, fresh):
        anchors = defaultdict(list)
        for node in fresh:
            for group in incident[node]:
                # A consumer cannot create another projection after the
                # producer's physical layout has already been selected.
                if group.producer == node or group.producer not in chosen:
                    anchors[group].append(node)
        winner = rank = None
        for group, members in anchors.items():
            upstream = group.producer not in chosen
            real_upstream = upstream and group.producer not in foldable
            for label in group.source_choices(chosen, members):
                updates = {group.producer: label} if upstream else {}
                updates.update((node, choice) for node, choice in group.projection(group.result[label])
                               if node not in chosen)
                if len(updates) < 2:
                    continue
                # Compare complete local changes with one sparse score per
                # projection. ConversionWork charges a shared typed target
                # once, and the score also includes each affected peer's work.
                priority = (score(chosen | updates), -real_upstream)
                if rank is None or priority < rank:
                    winner = updates, upstream, real_upstream
                    rank = priority
        return winner

    return best


@dataclass(frozen=True)
class _State:
    chosen: dict
    pending: tuple
    upstream: int = 0
    real_upstream: int = 0
    fresh: tuple = ()


def _seed_states(model, moves, foldable, node, label, score, visit, beam_width, max_steps,
                 joint=None):
    beam = [_State({node: label}, moves[node], fresh=(node,) if joint is not None else ())]
    for _ in range(max_steps):
        options = []
        for state in beam:
            if not state.pending:
                continue
            if state.fresh:
                proposal = joint(state.chosen, state.fresh)
                if proposal is not None:
                    updates, upstream, real_upstream = proposal
                    chosen = state.chosen | updates
                    pending = tuple(move for peer in updates for move in moves[peer]
                                    if move.peer not in chosen)
                    pending += tuple(move for move in state.pending if move.peer not in chosen)
                    next_state = _State(chosen, pending, state.upstream + upstream,
                                        state.real_upstream + real_upstream, tuple(updates))
                    options.append(next_state)
                    if next_state.real_upstream:
                        visit(chosen)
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
                fresh = (move.peer,) if joint is not None else ()
                next_state = _State(chosen, moves[move.peer] + tail, upstream, real_upstream, fresh)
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


def _exact_warm_total(weighted):
    from collections import Counter
    from decimal import Decimal, getcontext

    context = getcontext()
    if context.clamp or not weighted or any(not v.is_finite() or v.is_signed() for v in weighted):
        return None
    exponents = [v.as_tuple().exponent for v in weighted]
    base = min(0, min(exponents))
    max_adjusted = max(v.adjusted() for v in weighted)
    growth = len(str(len(weighted) - 1)) if len(weighted) > 1 else 0
    precision = min(context.prec, 64)

    def fits(adjusted):
        high = adjusted + growth
        return high <= context.Emax and high - base + 1 <= precision

    if base < max(-64, context.Emin) or not fits(max_adjusted):
        return None
    scale = 10**(-base)

    def scaled(value):
        numerator, denominator = value.as_integer_ratio()
        return numerator * (scale // denominator)

    baseline = [scaled(v) for v in weighted]
    total = sum(baseline)
    counts = Counter(exponents)
    counts[0] += 1  # the initial Decimal zero in Problem.score

    def aggregate(replacements):
        difference = 0
        used_exponents = counts.copy()
        for i, value in replacements:
            if not value.is_finite() or value.is_signed():
                return None
            exponent = value.as_tuple().exponent
            if exponent < base or not fits(value.adjusted()):
                return None
            difference += scaled(value) - baseline[i]
            used_exponents[exponents[i]] -= 1
            used_exponents[exponent] += 1
        exponent = min(e for e, count in used_exponents.items() if count)
        integer = (total + difference) // 10**(exponent - base)
        # The bound proves every original ordered partial sum is exactly
        # representable. Retain its final Decimal exponent as well as value.
        return Decimal((0, Decimal(integer).as_tuple().digits, exponent))

    return aggregate


def _warm_score(model, *, ordered=False):
    """Reuse ordinary contributions within one immutable warm search.

    The ordered path replaces evaluations of the original Problem.score.
    Retain every unchanged term at its original index, the visit-aware
    products, the Decimal summation order and any precision retry. Keep
    the separate sparse scorer's arithmetic unchanged.
    """
    from collections import ChainMap
    from decimal import DecimalException, getcontext
    from .mixed_layout import INFINITY, ZERO, ConversionWork, LocalWork, Problem

    from .memo_search import _product, _sum

    ordinary = model.ordinary

    def complete(key):
        return model.score(ordinary | dict(key))

    if type(model) is not Problem:
        return complete

    visit = ordered and model.visit_coefficients is not None
    dependents = defaultdict(list)
    terms = []
    baseline = []
    try:
        for index, (block, _, term) in enumerate(model.terms):
            if type(term) is LocalWork:
                scope = term.scope
            elif type(term) is ConversionWork:
                scope = term.producer, *(node for node, _ in term.uses)
            else:
                return complete
            value = term.value(ordinary)
            if not value.is_finite():
                return complete
            count = model.execution[block][1]
            terms.append((count, term))
            baseline.append(_product(count, value) if visit else count * value)
            for node in dict.fromkeys(scope):
                dependents[node].append(index)
    except DecimalException:
        return complete

    aggregate = None if ordered else _exact_warm_total(baseline)

    def context_settings():
        ctx = getcontext()
        return ctx.prec, ctx.rounding, ctx.Emin, ctx.Emax, ctx.clamp, tuple(ctx.traps.values())

    original_context = context_settings()

    def sparse(key):
        if context_settings() != original_context:
            return complete(key)
        affected = sorted({i for node, _ in key for i in dependents.get(node, ())})
        assignment = ordinary | dict(key) if ordered else ChainMap(dict(key), ordinary)
        values = [(i, terms[i][1].value(assignment)) for i in affected]
        if any(not value.is_finite() for _, value in values):
            return INFINITY
        if visit:
            weighted = baseline.copy()
            for i, value in values:
                weighted[i] = _product(terms[i][0], value)
            return _sum(weighted)
        replacements = [(i, terms[i][0] * value) for i, value in values]
        if aggregate is not None:
            total = aggregate(replacements)
            if total is not None:
                return total
        weighted = baseline.copy()
        for i, value in replacements:
            weighted[i] = value
        # Keep the same Decimal additions and order as Problem.score.
        return sum(weighted, ZERO)

    return sparse


def coordinated_assignments(model, seeds, *, max_candidates=64, beam_width=4, max_steps=96,
                            variations=None, sparse=False, joint_priority=False):
    """Return complete, price-ranked warm assignments from consumer seeds.

    A backward step selects an actual producer label for at least one exact
    typed operand of the requesting consumer. Each selected operation can
    request layouts from its own inputs and offer compatible layouts to other
    consumers. Leaving an existing conversion is always an available branch.
    Every returned assignment traverses at least one non-foldable producer.
    Joint priority lets the best shared-group projection compete with the
    single-edge branches each round, using the same sparse objective and
    retaining the beam path ranked by upstream progress.
    """
    if min(max_candidates, beam_width - 1, max_steps) < 1:
        raise ValueError("Coherent search needs positive limits and at least two beam paths")
    variations = variations if variations is not None else FoldOnlyVariations(model)
    ordinary = model.ordinary
    sparse = sparse or joint_priority
    sparse_signatures = sparse and type(variations) is FoldOnlyVariations
    if sparse_signatures:
        profiles = variations.profiles
        ordinary_classes = {node: labels[ordinary[node]] for node, labels in profiles.items()}
    original = () if sparse_signatures else variations.signature(ordinary)
    moves = _moves(model, variations.foldable)
    from .settings import register_reduction_pool_enabled
    if sparse or register_reduction_pool_enabled():
        evaluate_score = _warm_score(model, ordered=not sparse)
    else:
        evaluate_score = lambda key: model.score(ordinary | dict(key))
    scored, winners = {}, {}

    def evaluate(chosen):
        key = tuple(sorted((node, label) for node, label in chosen.items() if label != ordinary[node]))
        if key not in scored:
            scored[key] = evaluate_score(key)
        return scored[key], key

    def score(chosen):
        return evaluate(chosen)[0]

    def visit(chosen):
        value, key = evaluate(chosen)
        if not value.is_finite():
            return
        if sparse_signatures:
            # Omit only ports whose physical class agrees with the fixed
            # ordinary signature. This preserves the full signature's equality.
            signature = tuple((node, profiles[node][label]) for node, label in key
                              if node in profiles and profiles[node][label] != ordinary_classes[node])
        else:
            signature = variations.signature(ordinary | dict(key))
        old = winners.get(signature)
        if signature != original and (old is None or (value, key) < old):
            if model.constraints:
                assignment = ordinary | dict(key)
                if not all(bound.lower(assignment) <= bound.limit for bound in model.constraints):
                    return
            winners[signature] = value, key

    joint = _joint_scheduler(model, variations.foldable, score) if joint_priority else None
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
                             beam_width, max_steps, joint)
    return [ordinary | dict(key) for _, key in sorted(winners.values())[:max_candidates]]
