"""Strengthen ranked DFS with bounded reverse-order min-marginals."""

from collections import defaultdict
from decimal import Inexact, localcontext
from itertools import product
from math import prod

from .memo_search import INF, ZERO, SharedConversionFactor, TableFactor, _sum


class _Residual:
    """A bucket's exact score minus its finite boundary minimum."""

    def __init__(self, scope, rows):
        self.scope = scope
        self.rows = rows

    def lower(self, partial):
        # The pivot comes last in DFS order. A finite boundary has a pivot
        # choice with zero residual. The marginal carries infeasible boundaries.
        if self.scope[-1] not in partial:
            return ZERO
        labels = tuple(partial[node] for node in self.scope if node in partial)
        return self.rows.get(labels, INF) if len(labels) == len(self.scope) else ZERO


def _joint_table(scope, members, domains, fixed):
    positions = {node: i for i, node in enumerate(scope)}
    tables = []
    for term, nodes in members:
        projection = tuple(positions[node] for node in nodes)
        if type(term) is TableFactor and term.scope == nodes:
            values = term.table
        else:
            fixed_row = {node: fixed[node] for node in term.scope if node in fixed}
            values = {}
            for labels in product(*(domains[node] for node in nodes)):
                values[labels] = term.lower(fixed_row | dict(zip(nodes, labels)))
        tables.append((projection, values))

    rows = {}
    for labels in product(*(domains[node] for node in scope)):
        costs = [table.get(tuple(labels[i] for i in projection), INF) for projection, table in tables]
        if INF not in costs:
            rows[labels] = _sum(costs)
    return rows


def _split_bucket(terms, sizes, row_limit):
    groups = []
    for term, scope in terms:
        term_scope = frozenset(scope)
        choices = []
        for index, (region_scope, _, rows) in enumerate(groups):
            combined_rows = rows * prod(sizes[node] for node in term_scope - region_scope)
            if combined_rows <= row_limit:
                choices.append((combined_rows, -len(region_scope & term_scope), index))
        if choices:
            rows, _, index = min(choices)
            region_scope, members, _ = groups[index]
            members.append((term, scope))
            groups[index] = region_scope | term_scope, members, rows
        else:
            groups.append((term_scope, [(term, scope)], prod(sizes[node] for node in scope)))
    return groups


def build_regions(domains, factors, order, *, stats=None, row_limit=4096, work_limit=800_000):
    """Replace eligible objective terms with exact full-score equivalents.

    Visit variables in reverse DFS order and partition each bucket into groups
    with affordable joint tables. Move each group's exact minimum over the
    pivot to a new term on the earlier boundary. The residual charges the
    difference when its scope is assigned, leaving all original choices
    available to DFS. Hard constraints stay with the caller.

    Row and work limits apply to preprocessing. Unsupported or over-budget
    terms remain in the objective, including any marginals already built.
    """
    factors = tuple(factors)
    buckets = defaultdict(list)
    sizes = {node: len(labels) for node, labels in domains.items()}
    fixed = {node: labels[0] for node, labels in domains.items() if sizes[node] == 1}
    positions = {node: i for i, node in enumerate(order)}
    retained = []
    work = transformed = splits = 0

    def place(term):
        scope = tuple(node for node in term.scope if node in positions)
        if (scope and type(term) in (TableFactor, SharedConversionFactor)
                and prod(sizes[node] for node in scope) <= row_limit):
            pivot = max(scope, key=positions.__getitem__)
            buckets[pivot].append((term, scope))
        else:
            retained.append(term)

    for term in factors:
        place(term)
    with localcontext() as ctx:
        ctx.prec = max(ctx.prec, 64)
        ctx.traps[Inexact] = True
        for pivot in reversed(order):
            # Largest scopes seed groups first. Ties preserve the term order.
            terms = sorted(buckets.pop(pivot, ()), key=lambda term: -len(term[1]))
            groups = _split_bucket(terms, sizes, row_limit)
            splits += max(0, len(groups) - 1)
            for scope, members, row_count in groups:
                # Charge for the lookups in the join and the two passes over
                # its rows to compute the marginals and the residual.
                cost = row_count * (len(members) + 2)
                if work + cost > work_limit:
                    retained.extend(term for term, _ in members)
                    continue
                work += cost
                transformed += len(members)
                scope = tuple(sorted(scope, key=positions.__getitem__))
                rows = _joint_table(scope, members, domains, fixed)
                marginals = {}
                for labels, value in rows.items():
                    boundary = labels[:-1]
                    if value < marginals.get(boundary, INF):
                        marginals[boundary] = value
                # Missing joint rows stay infeasible in the residual. An
                # infeasible boundary has no marginal, so no infinity is subtracted.
                retained.append(_Residual(scope, {
                    labels: _sum((value, marginals[labels[:-1]].copy_negate()))
                    for labels, value in rows.items()
                }))
                place(TableFactor(scope[:-1], marginals))
    if stats is not None:
        stats.update(minibucket_splits=splits, minibucket_terms=transformed, minibucket_work=work)
    return tuple(retained) if transformed else factors
