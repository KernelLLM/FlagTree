"""Fixed-W static search over discrete domains and scoped lower bounds."""

from decimal import Decimal, Inexact, localcontext
from functools import lru_cache
from itertools import chain
from math import fsum, log2, prod
from time import monotonic


ZERO = Decimal(0)
INF = Decimal("Infinity")
MISSING = object()
INDEXED_RANK_MIN_VARIABLES = 64


def _decimal(value):
    value = value if isinstance(value, Decimal) else Decimal(str(value))
    if value.is_nan() or value == -INF:
        raise ValueError("Scores must be finite or positive infinity")
    return value


def _sum(values):
    terms = tuple(values)
    try:
        return sum(terms, ZERO)
    except Inexact:
        if INF in terms:
            return INF
        nonzero = tuple(value for value in terms if value)
        if not nonzero:
            return ZERO
        lowest = min(value.as_tuple().exponent for value in nonzero)
        highest = max(value.adjusted() for value in nonzero)
        with localcontext() as ctx:
            ctx.prec = max(ctx.prec, highest - lowest + len(str(len(terms))) + 1)
            return sum(terms, ZERO)


def _product(left, right):
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, len(left.as_tuple().digits) + len(right.as_tuple().digits))
        return left * right


class TableFactor:
    """An explicit score table. Missing rows are infeasible."""

    def __init__(self, scope, table):
        self.scope = tuple(scope)
        self.table = {tuple(key): _decimal(value) for key, value in table.items()}
        if any(len(key) != len(self.scope) for key in self.table):
            raise ValueError("Table keys must use the full scope in order")

    def lower(self, partial):
        fixed = [(i, partial[node]) for i, node in enumerate(self.scope) if node in partial]
        if len(fixed) == len(self.scope):
            return self.table.get(tuple(value for _, value in fixed), INF)
        return min(
            (score for row, score in self.table.items() if all(row[i] == value for i, value in fixed)),
            default=INF,
        )


class SharedConversionFactor:
    """Charge each distinct nonidentity physical target of a producer once."""

    def __init__(self, producer, result, uses, prices, count=1):
        self.producer = producer
        self.result = dict(result)
        self.uses = [(node, dict(projections)) for node, projections in uses]
        self.scope = tuple(dict.fromkeys([producer, *(node for node, _ in self.uses)]))
        self.sources = frozenset(self.result.values())
        self.targets = tuple(frozenset(projections.values()) for _, projections in self.uses)
        self.prices = {key: _decimal(value) for key, value in prices.items()}
        self.count = _decimal(count)
        if not self.count.is_finite() or self.count < ZERO or any(v < ZERO for v in self.prices.values()):
            raise ValueError("Conversion prices and count must be nonnegative, and count finite")

    def _price(self, source, target):
        if source == target:
            return ZERO
        return self.prices.get((source, target), INF)

    def lower(self, partial):
        sources = self.sources
        if self.producer in partial:
            sources = (self.result[partial[self.producer]],)
        mandatory = set()
        unresolved = []
        for (node, projections), targets in zip(self.uses, self.targets):
            if node in partial:
                mandatory.add(projections[partial[node]])
            elif len(targets) == 1:
                mandatory.update(targets)
            else:
                unresolved.append(targets)
        best = INF
        with localcontext() as ctx:
            ctx.traps[Inexact] = True
            for source in sources:
                fixed = _sum(self._price(source, target) for target in mandatory)
                # Each remaining use needs a target. Its cheapest extra target
                # bounds all new charges, but different uses can share it.
                extra = max(
                    (
                        min((ZERO if target in mandatory else self._price(source, target)
                             for target in targets), default=INF)
                        for targets in unresolved
                    ),
                    default=ZERO,
                )
                best = min(best, _sum((fixed, extra)))
        return INF if best == INF else _product(best, self.count)


def _variable_order(domains, scopes):
    neighbors = {node: set() for node in domains}
    for scope in scopes:
        for node in scope:
            neighbors[node].update(other for other in scope if other != node)
    indices = {node: index for index, node in enumerate(domains)}
    weights = {node: log2(len(labels)) for node, labels in domains.items()}
    unseen = set(domains)
    order = []
    components = 0
    for seed in domains:
        if seed not in unseen:
            continue
        components += 1
        remaining = {seed}
        unseen.remove(seed)
        pending = [seed]
        while pending:
            discovered = neighbors[pending.pop()] & unseen
            pending.extend(discovered)
            remaining.update(discovered)
            unseen.difference_update(discovered)

        live = set()
        right_degree = {node: len(neighbors[node]) for node in remaining}
        while remaining:
            released_weights = {}
            for node in live:
                if right_degree[node] == 1:
                    sole_neighbor, = neighbors[node] & remaining
                    released_weights.setdefault(sole_neighbor, []).append(weights[node])
            released = {node: fsum(group) for node, group in released_weights.items()}

            def priority(node):
                following = right_degree[node]
                added = weights[node] if following else 0.0
                return (added - released.get(node, 0.0),
                        -len(neighbors[node] & live), following, indices[node])

            selected = min(remaining, key=priority)
            remaining.remove(selected)
            live.add(selected)
            for node in neighbors[selected]:
                right_degree[node] -= 1
            live = {node for node in live if right_degree[node]}
            order.append(selected)
    return order, components


def _cached_lower(factor, scope, stats):
    @lru_cache(maxsize=4096)
    def evaluate(values):
        stats["factor_evaluations"] += 1
        partial = {node: value for node, value in zip(scope, values) if value is not MISSING}
        return _decimal(factor.lower(partial))

    def evaluate_assignment(current):
        return evaluate(tuple(current.get(node, MISSING) for node in scope))

    return evaluate_assignment


def _indexed_factor_prices(terms, scopes, order, domains, fixed, stats):
    """Encode each factor's partial assignment as a mixed-radix integer."""
    positions = {node: depth for depth, node in enumerate(order)}
    strides = [[] for _ in order]
    prices = []

    def cache(term, variables, constant):
        @lru_cache(maxsize=4096)
        def price(key):
            stats["factor_evaluations"] += 1
            partial = constant.copy()
            for node, labels in variables:
                key, digit = divmod(key, len(labels) + 1)
                if digit:
                    partial[node] = labels[digit - 1]
            return _decimal(term.lower(partial))

        return price

    for i, (term, scope) in enumerate(zip(terms, scopes, strict=True)):
        variable_scope = tuple((node, domains[node]) for node in scope if node in positions)
        constant = {node: fixed[node] for node in scope if node in fixed}
        stride = 1
        for node, labels in variable_scope:
            strides[positions[node]].append((i, stride))
            stride *= len(labels) + 1
        prices.append(cache(term, variable_scope, constant))
    offsets = [
        {label: tuple((i, digit * stride) for i, stride in changes)
         for digit, label in enumerate(domains[node], 1)}
        for node, changes in zip(order, strides, strict=True)
    ]
    return prices, offsets


def _scope_schedule(variables, scopes, *, schedule=None):
    variable_scopes = [tuple(node for node in scope if node in variables) for scope in scopes]
    order, components = _variable_order(variables, variable_scopes) if schedule is None else schedule
    positions = {node: i for i, node in enumerate(order)}
    touched = [[] for _ in order]
    closes, last_use = [], [-1] * len(order)
    for index, scope in enumerate(variable_scopes):
        scope_positions = [positions[node] for node in scope]
        closing_position = max(scope_positions, default=-1)
        closes.append(closing_position)
        for pos in scope_positions:
            touched[pos].append(index)
            last_use[pos] = max(last_use[pos], closing_position)
    frontiers = [()]
    live = []
    for depth in range(1, len(order) + 1):
        live.append(depth - 1)
        live = [pos for pos in live if last_use[pos] >= depth]
        frontiers.append(tuple(order[pos] for pos in live))
    return order, touched, closes, frontiers, components


def solve(domains, factors, ordinary, preferred, *, warm_starts=(), constraints=(),
          max_states=100000, time_limit=None):
    """Minimize additive factors over preferred, then all omitted combinations.

    A factor supplies ``scope`` and an admissible ``lower(partial)`` that is
    exact on its fully assigned scope. Positive infinity denotes infeasibility.
    Each constraint additionally supplies an independent upper ``limit``.
    Assignment witnesses include every variable. An infeasibility proof returns
    no witness, an infinite lower bound and ``exact=True``. State limits count
    expanded internal states across both phases. ``time_limit`` is in seconds.
    """
    start = monotonic()
    if max_states is not None and max_states < 0:
        raise ValueError("max_states must be nonnegative or None")
    if time_limit is not None and time_limit < 0:
        raise ValueError("time_limit must be nonnegative or None")
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 64)
        ctx.traps[Inexact] = True
        return _solve(domains, factors, ordinary, preferred, warm_starts, constraints,
                      max_states, start, None if time_limit is None else start + time_limit)


def _solve(domains, factors, ordinary, preferred, warm_starts, constraints, max_states, start, deadline):
    domains = {node: tuple(dict.fromkeys(labels)) for node, labels in domains.items()}
    preferred = {node: tuple(dict.fromkeys(preferred.get(node, labels))) for node, labels in domains.items()}
    for node, labels in domains.items():
        if not set(preferred[node]).issubset(labels):
            raise ValueError(f"Preferred labels outside the full domain of {node!r}")
    factors = tuple(factors)
    constraints = tuple(constraints)
    scopes = [tuple(factor.scope) for factor in (*factors, *constraints)]
    for scope in scopes:
        if len(set(scope)) != len(scope) or not set(scope).issubset(domains):
            raise ValueError(f"Invalid factor scope {scope!r}")

    stats = dict(states=0, preferred_states=0, omitted_states=0, memo_hits=0, memo_entries=0,
                 pruned_bound=0, pruned_infeasible=0, factor_evaluations=0, cutoff=None,
                 warm_starts_evaluated=0, max_frontier=0, fixed_variables=0, search_variables=0,
                 components=0)
    stats["cartesian_size"] = prod(map(len, domains.values()))
    stats["preferred_cartesian_size"] = prod(map(len, preferred.values()))

    def report(score, assignment, preferred_bound, omitted_bound):
        lower_bound = min(preferred_bound, omitted_bound)
        stats["preferred_lower_bound"] = preferred_bound
        stats["omitted_lower_bound"] = omitted_bound
        stats["elapsed_seconds"] = monotonic() - start
        return dict(score=None if score == INF else score, assignment=assignment,
                    lower_bound=lower_bound, exact=lower_bound == score, stats=stats)

    if any(not labels for labels in domains.values()):
        return report(INF, None, INF, INF)

    fixed = {node: labels[0] for node, labels in domains.items() if len(labels) == 1}
    variables = {node: labels for node, labels in domains.items() if node not in fixed}
    stats["fixed_variables"] = len(fixed)
    stats["search_variables"] = len(variables)
    fixed_is_omitted = any(label not in preferred[node] for node, label in fixed.items())
    order, touched, closes, frontiers, stats["components"] = _scope_schedule(variables, scopes)
    assignment = dict(fixed)
    evaluators = [_cached_lower(term, scope, stats)
                  for term, scope in zip((*factors, *constraints), scopes)]
    limits = [INF] * len(factors) + [_decimal(constraint.limit) for constraint in constraints]
    stats["max_frontier"] = max(map(len, frontiers))
    positions = {node: i for i, node in enumerate(order)}

    def evaluate_start(candidate):
        if candidate is None or set(candidate) != set(domains):
            return INF
        if any(candidate[node] not in labels for node, labels in domains.items()):
            return INF
        stats["warm_starts_evaluated"] += 1
        for index in range(len(factors), len(evaluators)):
            value = evaluators[index](candidate)
            if value == INF or value > limits[index]:
                return INF
        return _sum(evaluate(candidate) for evaluate in evaluators[:len(factors)])

    score = evaluate_start(ordinary)
    witness = None if score == INF else dict(ordinary)
    for candidate in warm_starts:
        if deadline is not None and monotonic() >= deadline:
            break
        candidate_score = evaluate_start(candidate)
        if candidate_score < score:
            score, witness = candidate_score, dict(candidate)

    values = [evaluate(assignment) for evaluate in evaluators]
    if any(value == INF or value > limit for value, limit in zip(values, limits)):
        return report(INF, None, INF, INF)
    constant = _sum(value for index, value in enumerate(values[:len(factors)]) if closes[index] == -1)
    root_floor = _sum(value for index, value in enumerate(values[:len(factors)]) if closes[index] >= 0)

    outside = {node: frozenset(domains[node]) - set(preferred[node]) for node in order}
    last_outside = max((positions[node] for node in order if outside[node]), default=-1)
    labels_by_node = {node: (*preferred[node], *(label for label in domains[node] if label in outside[node]))
                      for node in order}
    memo = {}

    def time_exhausted():
        if deadline is not None and monotonic() >= deadline:
            stats["cutoff"] = stats["cutoff"] or "time_limit"
            return True
        return False

    def search(depth, mode, floor, upper, phase):
        if mode == "omitted" and depth > last_outside:
            return INF, (), INF
        if mode == "preferred" and depth > last_outside:
            mode = "full"
        if depth == len(order):
            return ZERO, (), ZERO
        cache_key = (depth, mode, tuple(assignment[node] for node in frontiers[depth]))
        cached = memo.get(cache_key)
        if cached is not None:
            stats["memo_hits"] += 1
            return cached
        if floor >= upper:
            stats["pruned_bound"] += 1
            return INF, (), floor
        if max_states is not None and stats["states"] >= max_states:
            stats["cutoff"] = stats["cutoff"] or "max_states"
            return INF, (), floor
        if time_exhausted():
            return INF, (), floor

        stats["states"] += 1
        stats[f"{phase}_states"] += 1
        node = order[depth]
        if mode == "preferred":
            labels = preferred[node]
        else:
            labels = labels_by_node[node]

        children = []
        for label in labels:
            if time_exhausted():
                assignment.pop(node, None)
                return INF, (), floor
            child_mode = "full" if mode == "omitted" and label in outside[node] else mode
            if child_mode == "omitted" and depth == last_outside:
                continue
            assignment[node] = label
            changed = []
            closed = []
            deltas = [floor]
            for index in touched[depth]:
                previous = values[index]
                value = evaluators[index](assignment)
                if value == INF or value > limits[index]:
                    stats["pruned_infeasible"] += 1
                    break
                changed.append((index, previous, value))
                if index < len(factors):
                    deltas.append(previous.copy_negate())
                    if closes[index] == depth:
                        closed.append(value)
                    else:
                        deltas.append(value)
            else:
                new_cost = _sum(closed)
                child_floor = _sum(deltas)
                child_bound = _sum((new_cost, child_floor))
                children.append((child_bound, child_floor, new_cost, label, child_mode, changed))
        assignment.pop(node, None)

        best = INF
        suffix = ()
        proven_floor = INF
        for child_bound, child_floor, new_cost, label, child_mode, changed in sorted(children, key=lambda c: c[0]):
            threshold = min(upper, best)
            if child_bound >= threshold:
                stats["pruned_bound"] += 1
                proven_floor = min(proven_floor, child_bound)
                break
            assignment[node] = label
            for index, _, value in changed:
                values[index] = value
            cost, path, bound = search(depth + 1, child_mode, child_floor,
                                       _sum((threshold, new_cost.copy_negate())), phase)
            for index, previous, _ in changed:
                values[index] = previous
            del assignment[node]
            cost = _sum((new_cost, cost))
            proven_floor = min(proven_floor, _sum((new_cost, bound)))
            if cost < best:
                best, suffix = cost, (label, *path)
        proven_floor = max(floor, proven_floor)
        result = best, suffix, proven_floor
        if best == proven_floor:
            memo[cache_key] = result
        return result

    phases = (("omitted", "full"),) if fixed_is_omitted else (("preferred", "preferred"), ("omitted", "omitted"))
    bounds = {"preferred": INF, "omitted": INF}
    for phase, mode in phases:
        cost, path, bound = search(0, mode, root_floor, _sum((score, constant.copy_negate())), phase)
        cost = _sum((constant, cost))
        if cost < score:
            score, witness = cost, fixed | dict(zip(order, path))
        bounds[phase] = _sum((constant, bound))
    stats["memo_entries"] = len(memo)
    return report(score, witness, bounds["preferred"], bounds["omitted"])


def _single_node_warm_scorer(ordinary, evaluators, limits, factor_count):
    baseline = tuple(evaluate(ordinary) for evaluate in evaluators)
    failed_rules = {i for i in range(factor_count, len(evaluators))
                    if baseline[i] == INF or baseline[i] > limits[i]}
    factor_scores = baseline[:factor_count]
    infinite_factors = factor_scores.count(INF)
    finite_total = _sum(value for value in factor_scores if value != INF)

    def price(assignment, indices):
        remaining_failures = len(failed_rules)
        for i in indices:
            if i < factor_count:
                continue
            value = evaluators[i](assignment)
            if value == INF or value > limits[i]:
                return INF
            remaining_failures -= i in failed_rules
        if remaining_failures:
            return INF

        # A move can repair an infeasible ordinary factor in its scope.
        # Keep infinities out of the arithmetic when replacing its price.
        deltas = [finite_total]
        remaining_infinite = infinite_factors
        for i in indices:
            if i >= factor_count:
                break
            value = evaluators[i](assignment)
            if value == INF:
                return INF
            previous = baseline[i]
            if previous == INF:
                remaining_infinite -= 1
            elif previous != value:
                deltas.append(previous.copy_negate())
            else:
                continue
            deltas.append(value)
        return INF if remaining_infinite else _sum(deltas)

    return price


def solve_ranked(domains, factors, ordinary, wanted, *, warm_starts=(), single_node_warm=None,
                 constraints=(), signature_labels=None, max_states=None, time_limit=None, include_ordinary=False):
    """Return the cheapest distinct non-default configurations from one search.

    Signature labels map a subset of variables to physical port configurations.
    Omitted variables can affect cost, but never create another rank. Bounds on
    interrupted work describe unseen configurations as well as cheaper witnesses
    for already observed signatures. Component searches can include the
    ordinary physical signature among the requested ranks.

    After full warm starts, try each ``(node, label)`` in ``single_node_warm``
    in order against the ordinary assignment. A node absent from the domain
    projects to the ordinary assignment. Uncapped search prices these moves
    by updating the terms that depend on the changed node.
    """
    start = monotonic()
    if wanted < 1 or (max_states is not None and max_states < 0) or (
            time_limit is not None and time_limit < 0):
        raise ValueError("Rank count must be positive and budgets nonnegative")
    domains = {node: tuple(dict.fromkeys(labels)) for node, labels in domains.items()}
    factors, constraints = tuple(factors), tuple(constraints)
    scopes = [tuple(term.scope) for term in (*factors, *constraints)]
    if any(len(set(scope)) != len(scope) or not set(scope).issubset(domains) for scope in scopes):
        raise ValueError("Invalid ranked factor scope")
    if signature_labels is None:
        signature_labels = {node: dict(zip(labels, labels)) for node, labels in domains.items()
                            if len(labels) > 1}
    for node, classes in signature_labels.items():
        if node not in domains or not set(domains[node]).issubset(classes):
            raise ValueError("Physical signatures must cover the ranked domain")
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 64)
        ctx.traps[Inexact] = True
        return _solve_ranked(domains, factors, ordinary, wanted, warm_starts, single_node_warm, constraints,
                             signature_labels, max_states, start,
                             None if time_limit is None else start + time_limit, scopes, include_ordinary)


def _solve_ranked(domains, factors, ordinary, wanted, warm_starts, single_node_warm, constraints,
                  signature_labels, max_states, start, deadline, scopes, include_ordinary):
    stats = dict(states=0, memo_hits=0, memo_entries=0, factor_evaluations=0,
                 pruned_bound=0, pruned_infeasible=0, root_bound_labels_pruned=0,
                 warm_starts_evaluated=0,
                 max_frontier=0, cutoff=None)
    winners = {}
    dominance = {}
    cutoff = INF
    completed = None

    def report(unresolved):
        stats["elapsed_seconds"] = monotonic() - start
        stats["memo_entries"] = len(dominance) if completed is None else len(completed)
        stats["unresolved_lower_bound"] = unresolved
        ordered = sorted(winners.values())
        results = [dict(score=score, assignment=witness, lower_bound=min(score, unresolved),
                        exact=score <= unresolved, stats=stats)
                   for score, _, witness in ordered]
        if len(results) < wanted:
            results.append(dict(score=None, assignment=None, lower_bound=unresolved,
                                exact=unresolved == INF, stats=stats))
        return results

    if any(not labels for labels in domains.values()):
        return report(INF)
    if set(ordinary) != set(domains) or any(ordinary[n] not in v for n, v in domains.items()):
        raise ValueError("The default layout must belong to the ranked domain")
    fixed = {node: labels[0] for node, labels in domains.items() if len(labels) == 1}
    variables = {node: labels for node, labels in domains.items() if node not in fixed}
    order, touched, _, frontiers, components = _scope_schedule(variables, scopes)
    signature_order = [node for node in order if node in signature_labels]
    ordinary_signature = tuple(signature_labels[node][ordinary[node]] for node in signature_order)
    signature_end = max((i + 1 for i, node in enumerate(order) if node in signature_labels), default=0)
    stats.update(components=components, fixed_variables=len(fixed), search_variables=len(variables),
                 max_frontier=max(map(len, frontiers)))
    if not signature_order and not include_ordinary:
        return report(INF)

    def time_exhausted():
        if deadline is not None and monotonic() >= deadline:
            stats["cutoff"] = "time_limit"
            return True
        return False

    serial = 0

    def offer(key, score, assignment):
        nonlocal serial, cutoff
        if score >= cutoff or (not include_ordinary and key == ordinary_signature):
            return
        prior = winners.get(key)
        if prior is not None and prior[0] <= score:
            return
        serial += 1
        winners[key] = score, serial, assignment.copy()
        if len(winners) > wanted:
            del winners[max(winners, key=winners.__getitem__)]
        if len(winners) == wanted:
            cutoff = max(item[0] for item in winners.values())

    evaluators = tuple(_cached_lower(term, scope, stats) for term, scope in
                       zip((*factors, *constraints), scopes))
    limits = (INF,) * len(factors) + tuple(_decimal(rule.limit) for rule in constraints)
    assignment = dict(fixed)
    values = [evaluate(assignment) for evaluate in evaluators]
    if any(value == INF or value > limit for value, limit in zip(values, limits)):
        return report(INF)
    root_bound = _sum(values[:len(factors)])

    unbounded = deadline is None and max_states is None
    incremental_warm = unbounded
    if not incremental_warm and single_node_warm is not None:
        warm_starts = chain(warm_starts, (
            dict(ordinary) | {node: label} if node in domains else ordinary
            for node, label in single_node_warm
        ))

    for candidate in warm_starts:
        if time_exhausted():
            return report(root_bound)
        if candidate is None or set(candidate) != set(domains) or any(
                candidate[node] not in labels for node, labels in domains.items()):
            continue
        key = tuple(signature_labels[node][candidate[node]] for node in signature_order)
        if not include_ordinary and key == ordinary_signature:
            continue
        stats["warm_starts_evaluated"] += 1
        checks = zip((evaluate(candidate) for evaluate in evaluators[len(factors):]), limits[len(factors):])
        if any(value == INF or value > limit for value, limit in checks):
            continue
        offer(key, _sum(evaluate(candidate) for evaluate in evaluators[:len(factors)]), candidate)

    if incremental_warm and single_node_warm is not None:
        moves = {}
        positions = {node: i for i, node in enumerate(signature_order)}
        for depth, node in enumerate(order):
            if include_ordinary or node in positions:
                moves[node] = positions.get(node), touched[depth]
        price_move = None
        for node, label in single_node_warm:
            if node not in moves or label not in domains[node]:
                continue
            position, indices = moves[node]
            if position is not None:
                physical = signature_labels[node][label]
                if not include_ordinary and physical == ordinary_signature[position]:
                    continue
            if price_move is None:
                warm_assignment = dict(ordinary)
                price_move = _single_node_warm_scorer(warm_assignment, evaluators, limits, len(factors))
            stats["warm_starts_evaluated"] += 1
            warm_assignment[node] = label
            score = price_move(warm_assignment, indices)
            if score < cutoff:
                key = ordinary_signature if position is None else (
                    *ordinary_signature[:position], physical, *ordinary_signature[position + 1:])
                offer(key, score, warm_assignment)
            warm_assignment[node] = ordinary[node]

    indexed = None
    # The untimed online route can amortize its compiled keys and joint tables
    # over a large search. The historical time and state budgets keep their path.
    if unbounded and len(variables) >= INDEXED_RANK_MIN_VARIABLES:
        from .ranked_frontier_cache import CompletedFrontiers
        from .region_lower_bound import build_regions

        search_factors = build_regions(domains, factors, order, stats=stats)
        if search_factors != factors:
            search_scopes = [tuple(term.scope) for term in (*search_factors, *constraints)]
            search_evaluators = tuple(_cached_lower(term, scope, stats) for term, scope in
                                      zip((*search_factors, *constraints), search_scopes, strict=True))
            search_values = [evaluate(fixed) for evaluate in search_evaluators]
            joint_bound = _sum(search_values[:len(search_factors)])
            stats["independent_root_bound"] = root_bound
            stats["joint_root_bound"] = joint_bound
            # Keep the original dependency graph if the new tables fail to
            # improve the root, since grouping can widen the active frontier.
            stats["joint_bound_used"] = joint_bound > root_bound
            if joint_bound > root_bound:
                factors, scopes, evaluators, values = search_factors, search_scopes, search_evaluators, search_values
                order, touched, _, frontiers, _ = _scope_schedule(
                    variables, scopes, schedule=(order, components))
                limits = (INF,) * len(factors) + tuple(_decimal(rule.limit) for rule in constraints)
                if any(value == INF or value > limit for value, limit in zip(values, limits)):
                    return report(INF)
                root_bound = joint_bound
                completed = CompletedFrontiers(wanted)
            del search_evaluators, search_scopes, search_values
        del search_factors
        stats["max_frontier"] = max(map(len, frontiers))
        indexed, offsets = _indexed_factor_prices((*factors, *constraints), scopes, order, domains, fixed, stats)
        keys = [0] * len(evaluators)
        stats["indexed_factor_keys"] = True
        stats["frontier_memo_hits"] = 0

    root_values = tuple(values)
    checked_depths = set()
    ranked_labels = {}

    def labels_for_depth(depth, node):
        labels = domains[node]
        # Prepare a reusable bound only at a depth visited under multiple
        # prefixes. The first visit would pay for two sets of factor lookups.
        if deadline is not None or cutoff == INF:
            return labels
        if depth not in checked_depths:
            checked_depths.add(depth)
            return labels
        if depth in ranked_labels:
            return ranked_labels[depth]
        retained = []
        for label in labels:
            partial = fixed | {node: label}
            deltas = [root_bound]
            for i in touched[depth]:
                value = evaluators[i](partial)
                if value == INF or value > limits[i]:
                    break
                if i < len(factors):
                    deltas.extend((root_values[i].copy_negate(), value))
            else:
                # The sum relaxes interactions between different factors.
                # Keep equal scores and leave the original model domain intact.
                if _sum(deltas) <= cutoff:
                    retained.append(label)
        stats["root_bound_labels_pruned"] += len(labels) - len(retained)
        ranked_labels[depth] = tuple(retained)
        return ranked_labels[depth]

    # Each completed factor stays in the aggregate bound at its exact cost.
    # At a fixed depth and frontier, all unclosed factors see the same inputs.
    # Only collapse prefixes in the same physical class, since different
    # classes may both belong to the requested top ranks.
    def search(depth, bound, prefix, nonordinary=False):
        if bound >= cutoff:
            stats["pruned_bound"] += 1
            return INF
        if not include_ordinary and depth >= signature_end and prefix == ordinary_signature:
            return INF
        if depth == len(order):
            offer(prefix, bound, assignment)
            return INF
        if max_states is not None and stats["states"] >= max_states:
            stats["cutoff"] = "max_states"
            return bound
        if time_exhausted():
            return bound

        frontier = depth, tuple(assignment[n] for n in frontiers[depth])
        if completed is not None:
            # All open factors and constraints see the same partial values at
            # this boundary. The difference in bounds is the fixed prefix cost.
            if completed.dominates(frontier, prefix, bound):
                stats["memo_hits"] += 1
                stats["frontier_memo_hits"] += 1
                return INF
        else:
            key = (*frontier, prefix)
            known = dominance.get(key)
            if known is not None and known <= bound:
                stats["memo_hits"] += 1
                return INF
            if known is not None or len(dominance) < 8192:
                dominance[key] = bound

        stats["states"] += 1
        node = order[depth]
        classes = signature_labels.get(node)
        children = []
        for label in labels_for_depth(depth, node):
            if time_exhausted():
                assignment.pop(node, None)
                return bound
            assignment[node] = label
            changed = []
            deltas = [bound]
            updates = offsets[depth][label] if indexed is not None else ()
            for entry in updates if indexed is not None else touched[depth]:
                if indexed is None:
                    i = entry
                    value = evaluators[i](assignment)
                else:
                    i, delta = entry
                    value = indexed[i](keys[i] + delta)
                if value == INF or value > limits[i]:
                    stats["pruned_infeasible"] += 1
                    break
                previous = values[i]
                if value != previous:
                    changed.append((i, previous, value))
                    if i < len(factors):
                        deltas.extend((previous.copy_negate(), value))
            else:
                child_bound = _sum(deltas)
                children.append((child_bound, label, changed, updates))
        assignment.pop(node, None)
        children.sort(key=lambda row: row[0])
        for index, (child_bound, label, changed, updates) in enumerate(children):
            if child_bound >= cutoff:
                stats["pruned_bound"] += 1
                break
            if stats["cutoff"] is not None or time_exhausted():
                return child_bound
            assignment[node] = label
            for i, _, value in changed:
                values[i] = value
            for i, delta in updates:
                keys[i] += delta
            child_prefix = prefix if classes is None else (*prefix, classes[label])
            child_nonordinary = nonordinary or (completed is not None and classes is not None
                                                 and child_prefix[-1] != ordinary_signature[len(prefix)])
            unresolved = yield depth + 1, child_bound, child_prefix, child_nonordinary
            for i, delta in updates:
                keys[i] -= delta
            for i, previous, _ in changed:
                values[i] = previous
            del assignment[node]
            if stats["cutoff"] is not None:
                # Earlier children are finished; this child's unfinished
                # frontier can be higher than a sibling's initial estimate.
                sibling_bound = children[index + 1][0] if index + 1 < len(children) else INF
                return max(bound, min(unresolved, sibling_bound))
        if completed is not None and (nonordinary or include_ordinary):
            completed.record(frontier, prefix, bound)
        return INF

    # Suspend each DFS frame explicitly so graph depth is independent of
    # Python's recursion limit, including when a state cap is active.
    pending = [search(0, root_bound, ())]
    unresolved = None
    while pending:
        try:
            child = pending[-1].send(unresolved)
        except StopIteration as finished:
            pending.pop()
            unresolved = finished.value
        else:
            pending.append(search(*child))
            unresolved = None
    return report(unresolved)
