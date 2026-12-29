"""Exact distinct physical ranks for graphs with small elimination tables."""

from dataclasses import dataclass
from decimal import Decimal, Inexact, localcontext
from heapq import heapify, heappop, heappush
from itertools import combinations, product
from math import fsum, log2, prod
from time import monotonic

from .memo_search import INF, ZERO, _decimal, _sum


MAX_SEPARATOR_WIDTH = 12
MAX_JOIN_ROWS = 65_536
MAX_TOTAL_ROWS = 262_144
MAX_RANK_ENTRIES = 524_288


@dataclass(frozen=True, slots=True)
class _Trace:
    node: object
    label: object
    child: object


@dataclass(frozen=True, slots=True)
class _Rank:
    score: Decimal
    signature: int
    # A tuple is a join of traces. A _Trace assigns one variable and descends.
    trace: object

    def key(self):
        return self.score, self.signature


@dataclass(frozen=True, slots=True)
class _Table:
    scope: tuple
    rows: dict


def _plan(variables, scopes, count, receipt, *, total_rows=None, rank_entries_limit=None):
    """Check dense table sizes before evaluating factors or forming joins."""
    if total_rows is None:
        total_rows = MAX_TOTAL_ROWS
    if rank_entries_limit is None:
        rank_entries_limit = MAX_RANK_ENTRIES
    sizes = {node: len(labels) for node, labels in variables.items()}
    input_rows = sum(prod(sizes[node] for node in scope) for scope in scopes)
    receipt["input_rows"] = input_rows
    if input_rows > total_rows:
        return "input_rows", None
    if any(len(scope) > MAX_SEPARATOR_WIDTH + 1 for scope in scopes):
        return "separator_width", None
    if any(prod(sizes[node] for node in scope) > MAX_JOIN_ROWS for scope in scopes):
        return "join_rows", None

    # Weighted min-fill charges more for coupling large label domains.
    ordinal = {node: i for i, node in enumerate(variables)}
    weights = {node: log2(size) for node, size in sizes.items()}
    neighbors = {node: set() for node in variables}
    for scope in scopes:
        for left, right in combinations(scope, 2):
            neighbors[left].add(right)
            neighbors[right].add(left)

    plan = []
    peak = total = width = output = 0
    unseen = set(variables)
    for seed in variables:
        if seed not in unseen:
            continue
        unseen.remove(seed)
        component = {seed}
        pending = [seed]
        while pending:
            discovered = unseen & neighbors[pending.pop()]
            unseen.difference_update(discovered)
            component.update(discovered)
            pending.extend(discovered)

        def priority(node):
            peers = neighbors[node]
            fill = fsum(weights[a] * weights[b] for a, b in combinations(peers, 2)
                        if b not in neighbors[a])
            return fill, fsum(weights[peer] for peer in peers), len(peers), ordinal[node]

        revisions = dict.fromkeys(component, 0)
        pending = [(priority(node), 0, node) for node in component]
        heapify(pending)
        while component:
            _, revision, node = heappop(pending)
            if node not in component or revisions[node] != revision:
                continue
            component.remove(node)
            peers = neighbors.pop(node)
            separator_rows = prod(sizes[peer] for peer in peers)
            join_rows = separator_rows * sizes[node]
            peak = max(peak, join_rows)
            total += join_rows
            width = max(width, len(peers))
            output += separator_rows
            rank_entries = (output + peak) * count
            receipt.update(peak_join_rows=peak, total_join_rows=total,
                           separator_width=width, estimated_rank_entries=rank_entries)
            if width > MAX_SEPARATOR_WIDTH:
                return "separator_width", None
            if peak > MAX_JOIN_ROWS:
                return "join_rows", None
            if input_rows + total > total_rows:
                return "total_rows", None
            # Include the largest live candidate collection at this step as
            # well as the accumulated ranks stored by earlier bucket tables.
            if rank_entries > rank_entries_limit:
                return "rank_entries", None

            plan.append((node, tuple(sorted(peers, key=ordinal.__getitem__))))
            dirty = set(peers)
            for peer in peers:
                neighbors[peer].remove(node)
            for left, right in combinations(peers, 2):
                if right not in neighbors[left]:
                    # The new chord also changes the fill cost of each
                    # remaining node that already sees both endpoints.
                    dirty.update(neighbors[left] & neighbors[right])
                    neighbors[left].add(right)
                    neighbors[right].add(left)
            for peer in dirty:
                revisions[peer] += 1
                heappush(pending, (priority(peer), revisions[peer], peer))
            if len(pending) > 4 * len(component):
                pending = [(priority(peer), revisions[peer], peer) for peer in component]
                heapify(pending)
    return None, plan


def _signature_digits(variables, classes):
    # Every physical coordinate gets its own mixed-radix digit. Signatures
    # from disjoint eliminated sets can be joined by integer addition, which
    # also preserves the deterministic tie order for a fixed complement.
    stride = 1
    digits = {}
    for node in reversed(variables):
        if node in classes:
            physical = classes[node]
            codes = dict.fromkeys(physical[label] for label in variables[node])
            ranks = {key: i * stride for i, key in enumerate(codes)}
            digits[node] = {label: ranks[physical[label]] for label in variables[node]}
            stride *= len(ranks)
    return digits, stride


def _join(left, right, count):
    """Take the first ranks of two sorted lists over disjoint coordinates."""
    if not left or not right:
        return ()
    if len(left) == 1:
        a = left[0]
        return [_Rank(_sum((a.score, b.score)), a.signature + b.signature, (a.trace, b.trace))
                for b in right[:count]]
    if len(right) == 1:
        b = right[0]
        return [_Rank(_sum((a.score, b.score)), a.signature + b.signature, (a.trace, b.trace))
                for a in left[:count]]
    heap = []

    def push(i, j):
        a, b = left[i], right[j]
        heappush(heap, (_sum((a.score, b.score)), a.signature + b.signature, i, j))

    push(0, 0)
    ranks = []
    while heap:
        score, signature, i, j = heappop(heap)
        ranks.append(_Rank(score, signature, (left[i].trace, right[j].trace)))
        if len(ranks) == count:
            break
        if j + 1 < len(right):
            push(i, j + 1)
        if j == 0 and i + 1 < len(left):
            push(i + 1, 0)
    return ranks


def _lookup(tables, scope):
    positions = {node: i for i, node in enumerate(scope)}
    return [(table.rows, tuple(positions[node] for node in table.scope)) for table in tables]


def _solve_tables(variables, fixed, factors, constraints, scopes, digits, count, plan, stats, receipt):
    ordinal = {node: i for i, (node, _) in enumerate(plan)}
    incoming_costs = {node: [] for node in variables}
    incoming_ranks = {node: [] for node in variables}
    constants, roots = [], []
    for i, (term, scope) in enumerate(zip((*factors, *constraints), scopes, strict=True)):
        is_constraint = i >= len(factors)
        limit = _decimal(term.limit) if is_constraint else INF
        rows = {}
        for labels in product(*(variables[node] for node in scope)):
            stats["factor_evaluations"] += 1
            cost = _decimal(term.lower(fixed | dict(zip(scope, labels, strict=True))))
            if cost != INF and cost <= limit:
                rows[labels] = ZERO if is_constraint else cost
            else:
                stats["pruned_infeasible"] += 1
        receipt["stored_input_rows"] += len(rows)
        if not rows:
            return ()
        if scope:
            incoming_costs[min(scope, key=ordinal.__getitem__)].append(_Table(scope, rows))
        else:
            constants.append(rows[()])

    for node, separator in plan:
        scope = (node, *separator)
        cost_tables = _lookup(incoming_costs.pop(node), scope)
        rank_tables = _lookup(incoming_ranks.pop(node), scope)
        rows = {}
        for boundary in product(*(variables[peer] for peer in separator)):
            best = {}
            for label in variables[node]:
                row = (label, *boundary)
                costs = [table.get(tuple(row[i] for i in projection), INF)
                         for table, projection in cost_tables]
                if INF in costs:
                    continue
                signature = digits[node][label] if node in digits else 0
                ranks = (_Rank(_sum(costs), signature, None),)
                for table, projection in rank_tables:
                    ranks = _join(ranks, table.get(tuple(row[i] for i in projection), ()), count)
                    if not ranks:
                        break
                # Every continuation at this separator sees the same boundary
                # and adds the same disjoint physical coordinates. Only the
                # cheapest witness per local signature can contribute a rank.
                for rank in ranks:
                    prior = best.get(rank.signature)
                    if prior is None or rank.score < prior.score:
                        best[rank.signature] = _Rank(rank.score, rank.signature, _Trace(node, label, rank.trace))
            if best:
                retained = sorted(best.values(), key=_Rank.key)[:count]
                rows[boundary] = retained
                receipt["stored_rank_entries"] += len(retained)
        if not rows:
            return ()
        if separator:
            incoming_ranks[min(separator, key=ordinal.__getitem__)].append(_Table(separator, rows))
        else:
            roots.append(rows[()])

    stats["components"] = len(roots)
    ranks = (_Rank(_sum(constants), 0, None),)
    for part in roots:
        ranks = _join(ranks, part, count)
    return ranks


def _restore(fixed, trace):
    point = fixed.copy()
    pending = [trace]
    while pending:
        branch = pending.pop()
        if isinstance(branch, _Trace):
            point[branch.node] = branch.label
            pending.append(branch.child)
        elif branch is not None:
            pending.extend(branch)
    return point


def try_solve_ranked(domains, factors, ordinary, wanted, *, constraints=(), signature_labels=None,
                     audit=None, include_ordinary=False, total_rows=None, rank_entries_limit=None):
    """Return exact ranks, or None when the elimination tables exceed admission.

    Whole-scope factor values are exact; constraint limits are hard filters.
    Retain one extra physical rank so the ordinary signature can be removed
    after joining all components. Equal costs use the order of domain labels
    and stable elimination traceback, which can differ from DFS tie order.
    """
    start = monotonic()
    if wanted < 1:
        raise ValueError("Rank count must be positive")
    domains = {node: tuple(dict.fromkeys(labels)) for node, labels in domains.items()}
    factors, constraints = tuple(factors), tuple(constraints)
    scopes = [tuple(term.scope) for term in (*factors, *constraints)]
    if any(len(set(scope)) != len(scope) or not set(scope).issubset(domains) for scope in scopes):
        raise ValueError("Invalid ranked factor scope")
    if signature_labels is None:
        signature_labels = {node: dict(zip(labels, labels)) for node, labels in domains.items() if len(labels) > 1}
    for node, classes in signature_labels.items():
        if node not in domains or not set(domains[node]).issubset(classes):
            raise ValueError("Physical signatures must cover the ranked domain")

    fixed = {node: labels[0] for node, labels in domains.items() if len(labels) == 1}
    variables = {node: labels for node, labels in domains.items() if node not in fixed}
    receipt = dict(status="exact", tie_order="physical_domain_order", stored_input_rows=0, stored_rank_entries=0)
    if audit is not None:
        audit["local_rank_search"] = receipt
    stats = dict(states=0, memo_hits=0, memo_entries=0, factor_evaluations=0, pruned_bound=0,
                 pruned_infeasible=0, root_bound_labels_pruned=0, warm_starts_evaluated=0,
                 max_frontier=0, cutoff=None, components=0, fixed_variables=len(fixed),
                 search_variables=len(variables), unresolved_lower_bound=INF, local_rank_search=receipt)

    def report(ranks, ordinary_code):
        results = [dict(score=rank.score, assignment=_restore(fixed, rank.trace), lower_bound=rank.score,
                        exact=True, stats=stats)
                   for rank in ranks if include_ordinary or rank.signature != ordinary_code][:wanted]
        if len(results) < wanted:
            results.append(dict(score=None, assignment=None, lower_bound=INF, exact=True, stats=stats))
        stats["elapsed_seconds"] = monotonic() - start
        return results

    if any(not labels for labels in domains.values()):
        return report((), 0)
    if set(ordinary) != set(domains) or any(ordinary[n] not in v for n, v in domains.items()):
        raise ValueError("The default layout must belong to the ranked domain")
    digits, signatures = _signature_digits(variables, signature_labels)
    if signatures == 1 and not include_ordinary:
        return report((), 0)

    count = min(wanted + (not include_ordinary), signatures)
    scopes = [tuple(node for node in scope if node in variables) for scope in scopes]
    reason, plan = _plan(variables, scopes, count, receipt, total_rows=total_rows,
                         rank_entries_limit=rank_entries_limit)
    if plan is None:
        receipt.update(status="fallback", reason=reason, elapsed_seconds=monotonic() - start)
        return None
    stats["max_frontier"] = receipt["separator_width"]
    ordinary_code = sum(labels[ordinary[node]] for node, labels in digits.items())
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 64)
        ctx.traps[Inexact] = True
        ranks = _solve_tables(variables, fixed, factors, constraints, scopes, digits, count, plan, stats, receipt)
    return report(ranks, ordinary_code)
