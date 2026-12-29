"""Combine exact physical ranks from independent objective components."""

from dataclasses import dataclass
from decimal import Decimal, Inexact, localcontext
from heapq import heappop, heappush
from time import monotonic

from .memo_search import INF, _decimal, _sum


_COUNTERS = ("states", "memo_hits", "memo_entries", "factor_evaluations", "pruned_bound",
             "pruned_infeasible", "root_bound_labels_pruned", "warm_starts_evaluated")


@dataclass(frozen=True, slots=True)
class _Rank:
    score: Decimal
    ordinary: bool
    trace: object


def _merge(left, right, count):
    """Enumerate the cheapest Cartesian pairs using the sorted score lists."""
    heap = []

    def push(i, j):
        heappush(heap, (_sum((left[i].score, right[j].score)), i, j))

    push(0, 0)
    combined = []
    while heap and len(combined) < count:
        score, i, j = heappop(heap)
        a, b = left[i], right[j]
        combined.append(_Rank(score, a.ordinary and b.ordinary, (a.trace, b.trace)))
        if j + 1 < len(right):
            push(i, j + 1)
        if j == 0 and i + 1 < len(left):
            push(i + 1, 0)
    return combined


def _restore(fixed, trace):
    assignment = fixed.copy()
    pending = [trace]
    while pending:
        step = pending.pop()
        if isinstance(step, tuple):
            pending.extend(step)
        elif step is not None:
            assignment.update(step)
    return assignment


def _partition(variables, scopes):
    parent = {node: node for node in variables}
    size = dict.fromkeys(variables, 1)

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for scope in scopes:
        if not scope:
            continue
        source = root(scope[0])
        for node in scope[1:]:
            target = root(node)
            if source == target:
                continue
            if size[source] < size[target]:
                source, target = target, source
            parent[target] = source
            size[source] += size[target]
    owners = {node: root(node) for node in variables}
    parts = {}
    for node, owner in owners.items():
        parts.setdefault(owner, []).append(node)
    return owners, parts


def _read_ranks(rows, ordinary, classes, count):
    ranks = []
    signatures = set()
    nodes = tuple(classes)
    default = tuple(classes[node][ordinary[node]] for node in nodes)
    exhausted = False
    for result in rows:
        if not result["exact"]:
            return None
        witness = result["assignment"]
        if witness is None:
            exhausted = result["lower_bound"] == INF
            break
        score = result["score"]
        if score is None or set(witness) != set(ordinary):
            return None
        score = _decimal(score)
        if score == INF:
            return None
        signature = tuple(classes[node][witness[node]] for node in nodes)
        if signature in signatures:
            return None
        signatures.add(signature)
        ranks.append(_Rank(score, signature == default, witness))
    if len(ranks) < count and not exhausted:
        return None
    return sorted(ranks, key=lambda rank: rank.score)[:count]


def try_solve_ranked(domains, factors, ordinary, wanted, *, solve_component,
                     constraints=(), signature_labels=None, audit=None, min_other_variables=0):
    """Solve multiple independent components and return exact global ranks.

    ``solve_component`` accepts the same inputs plus local ``audit`` and must
    include the local ordinary physical signature when it ranks highly enough.
    It returns standard exact ranked rows with an infeasibility sentinel when
    fewer rows exist, or ``None`` to decline. A declined or incomplete part
    declines the entire component route.
    """
    start = monotonic()
    if wanted < 1:
        raise ValueError("Rank count must be positive")
    domains = {node: tuple(dict.fromkeys(labels)) for node, labels in domains.items()}
    fixed = {node: labels[0] for node, labels in domains.items() if len(labels) == 1}
    variables = {node: labels for node, labels in domains.items() if node not in fixed}
    factors, constraints = tuple(factors), tuple(constraints)
    terms = (*factors, *constraints)
    scopes = [tuple(term.scope) for term in terms]
    if any(len(set(scope)) != len(scope) or not set(scope).issubset(domains) for scope in scopes):
        raise ValueError("Invalid ranked factor scope")
    variable_scopes = [tuple(node for node in scope if node in variables) for scope in scopes]
    owners, parts = _partition(variables, variable_scopes)
    if len(parts) < 2 or any(not labels for labels in variables.values()):
        return None
    if set(ordinary) != set(domains) or any(ordinary[node] not in labels for node, labels in domains.items()):
        raise ValueError("The default layout must belong to the ranked domain")
    if signature_labels is None:
        signature_labels = {node: {label: label for label in labels} for node, labels in variables.items()}
    if any(node not in domains or not set(domains[node]).issubset(classes)
           for node, classes in signature_labels.items()):
        raise ValueError("Physical signatures must cover the ranked domain")

    receipt = dict(status="exact", components=len(parts), solved_components=0,
                   largest_component=max(map(len, parts.values())), parts=[])
    if audit is not None:
        audit["component_rank_search"] = receipt
    if len(variables) - receipt["largest_component"] < min_other_variables:
        receipt.update(status="fallback", reason="small_independent_remainder",
                       elapsed_seconds=monotonic() - start)
        return None
    stats = dict.fromkeys(_COUNTERS, 0)
    stats.update(components=len(parts), fixed_variables=len(fixed), search_variables=len(variables),
                 max_frontier=0, cutoff=None, unresolved_lower_bound=INF, component_rank_search=receipt)

    def report(ranks):
        result = [dict(score=rank.score, assignment=_restore(fixed, rank.trace), lower_bound=rank.score,
                       exact=True, stats=stats) for rank in ranks if not rank.ordinary][:wanted]
        if len(result) < wanted:
            result.append(dict(score=None, assignment=None, lower_bound=INF, exact=True, stats=stats))
        stats["elapsed_seconds"] = receipt["elapsed_seconds"] = monotonic() - start
        return result

    objective = {part: [] for part in parts}
    rules = {part: [] for part in parts}
    constants = []
    count = wanted + 1
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 64)
        ctx.traps[Inexact] = True
        for i, (term, scope) in enumerate(zip(terms, variable_scopes)):
            is_rule = i >= len(factors)
            if scope:
                (rules if is_rule else objective)[owners[scope[0]]].append(term)
                continue
            stats["factor_evaluations"] += 1
            value = _decimal(term.lower(fixed))
            if value == INF or (is_rule and value > _decimal(term.limit)):
                receipt["infeasible_constant"] = True
                stats["pruned_infeasible"] += 1
                return report(())
            if not is_rule:
                constants.append(value)
        ranks = [_Rank(_sum(constants), True, None)]
        for part, nodes in parts.items():
            sub_factors, sub_rules = tuple(objective[part]), tuple(rules[part])
            local_domains = {node: domains[node] for node in nodes}
            for term in (*sub_factors, *sub_rules):
                for node in term.scope:
                    if node in fixed:
                        local_domains[node] = domains[node]
            local_ordinary = {node: ordinary[node] for node in local_domains}
            classes = {node: signature_labels[node] for node in nodes if node in signature_labels}
            step = dict(variables=len(nodes), fixed_variables=len(local_domains) - len(nodes),
                        factors=len(sub_factors), constraints=len(sub_rules))
            receipt["parts"].append(step)
            child_audit = {}
            rows = solve_component(local_domains, sub_factors, local_ordinary, count,
                                   constraints=sub_rules, signature_labels=classes, audit=child_audit)
            step.update(child_audit)
            if rows is not None:
                rows = tuple(rows)
            local_ranks = None if rows is None else _read_ranks(rows, local_ordinary, classes, count)
            if local_ranks is None:
                receipt.update(status="fallback", reason="declined" if rows is None else "incomplete",
                               elapsed_seconds=monotonic() - start)
                return None
            receipt["solved_components"] += 1
            step["ranks"] = len(local_ranks)
            sub_stats = rows[0].get("stats", {})
            for key in _COUNTERS:
                stats[key] += sub_stats.get(key, 0)
            stats["max_frontier"] = max(stats["max_frontier"], sub_stats.get("max_frontier", 0))
            if not local_ranks:
                return report(())
            # A discarded local signature has at least count distinct local
            # replacements no dearer. Only one global signature is excluded.
            ranks = _merge(ranks, local_ranks, count)
    return report(ranks)
