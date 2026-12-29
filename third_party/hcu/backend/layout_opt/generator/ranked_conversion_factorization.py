"""Exact projection of wide shared-conversion costs through target activations."""

from dataclasses import dataclass

from .memo_search import INF, ZERO, SharedConversionFactor, TableFactor, _product


@dataclass(frozen=True, eq=False, slots=True)
class _Activation:
    factor: int
    target: int


@dataclass(slots=True)
class FactorizedConversions:
    domains: dict
    factors: tuple
    split_factors: int
    added_rows: int
    budget_refusals: int
    _demands: dict

    @property
    def auxiliary_variables(self):
        return tuple(self._demands)

    def extend(self, assignment):
        """Complete an original assignment using exactly its demanded activations."""
        expanded = dict(assignment)
        for activation, demands in self._demands.items():
            expanded[activation] = int(any(assignment[node] in labels for node, labels in demands.items()))
        return expanded

    def project(self, assignment):
        """Remove auxiliary variables before original-graph scoring or writeback."""
        return {node: label for node, label in assignment.items() if node not in self._demands}


def _demands_by_target(factor, domains):
    targets = {}
    for node, projections in factor.uses:
        for label in domains[node]:
            demands = targets.setdefault(projections[label], {})
            demands.setdefault(node, set()).add(label)
    return targets


def _plan_targets(factor, domains, targets, sources, row_budget, variable_budget):
    plan = []
    rows = activations = 0
    producer = factor.producer
    producer_size = len(domains[producer])
    for target, demands in targets.items():
        prices = {source: factor._price(source, target) for source in sources}
        if all(price != INF and (factor.count == ZERO or price == ZERO) for price in prices.values()):
            continue
        mandatory = any(len(labels) == len(domains[node]) for node, labels in demands.items())
        unary = mandatory or (len(demands) == 1 and producer in demands)
        if unary:
            rows += producer_size
        else:
            rows += 2 * (producer_size + sum(len(domains[node]) for node in demands if node != producer))
            activations += 1
        if rows > row_budget or activations > variable_budget:
            return None
        plan.append((demands, prices, mandatory, unary))
    return plan, rows


def _make_tables(domains, factor, factor_index, plans):
    producer = factor.producer
    for target_index, (demands, prices, mandatory, unary) in enumerate(plans):
        costs = {source: price if price == INF else _product(price, factor.count)
                 for source, price in prices.items()}
        producer_demands = demands.get(producer, ())
        if unary:
            rows = {}
            for label in domains[producer]:
                cost = costs[factor.result[label]] if mandatory or label in producer_demands else ZERO
                if cost != INF:
                    rows[label,] = cost
            yield TableFactor((producer,), rows), None
            continue

        activation = _Activation(factor_index, target_index)
        rows = {}
        for label in domains[producer]:
            if label not in producer_demands:
                rows[label, 0] = ZERO
            cost = costs[factor.result[label]]
            if cost != INF:
                rows[label, 1] = cost
        yield TableFactor((producer, activation), rows), (activation, demands)
        for node, labels in demands.items():
            if node != producer:
                rows = {(label, used): ZERO for label in domains[node] for used in (0, 1)
                        if used or label not in labels}
                yield TableFactor((node, activation), rows), None


def factorize_shared_conversions(domains, factors, *, min_active_arity=8, max_added_rows=262_144,
                                 max_projection_rows=262_144, max_added_variables=256):
    """Split eligible objective factors within the planning and row budgets.

    Each demand forces its target's activation. Its producer cost is zero when
    inactive and the original conversion price when active. Extra activations
    cannot improve the objective because conversion prices are nonnegative.
    Minimizing over auxiliaries therefore preserves the original function for
    every fixed assignment of original variables. Constraints can be reused
    unchanged. Supply physical signatures only for original variables.

    The row budget counts dense rows across all new tables. A factor stays
    intact when its replacement exceeds a budget.
    """
    if min_active_arity < 1 or min(max_added_rows, max_projection_rows, max_added_variables) < 0:
        raise ValueError("Active arity must be positive and factorization budgets nonnegative")

    expanded = dict(domains)
    terms = []
    aux_demands = {}
    split_factors = added_rows = budget_refusals = 0
    projection_rows_left = max_projection_rows
    for index, factor in enumerate(factors):
        if type(factor) is not SharedConversionFactor or (
                sum(len(domains[node]) > 1 for node in factor.scope) < min_active_arity):
            terms.append(factor)
            continue

        plans = None
        demand_rows = sum(len(domains[node]) for node, _ in factor.uses)
        if demand_rows <= projection_rows_left:
            projection_rows_left -= demand_rows
            targets = _demands_by_target(factor, domains)
            sources = tuple(dict.fromkeys(factor.result[label] for label in domains[factor.producer]))
            price_rows = len(sources) * len(targets)
            if price_rows <= projection_rows_left:
                projection_rows_left -= price_rows
                plans = _plan_targets(factor, domains, targets, sources,
                                      max_added_rows - added_rows, max_added_variables - len(aux_demands))
        if plans is None:
            terms.append(factor)
            budget_refusals += 1
            continue

        plan, rows = plans
        added_rows += rows
        split_factors += 1
        for term, activation in _make_tables(domains, factor, index, plan):
            terms.append(term)
            if activation is not None:
                node, demands = activation
                expanded[node] = (0, 1)
                aux_demands[node] = demands

    return FactorizedConversions(expanded, tuple(terms), split_factors, added_rows, budget_refusals, aux_demands)
