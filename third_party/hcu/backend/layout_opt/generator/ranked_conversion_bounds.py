"""Tighten wide shared-conversion factors with a small target alphabet."""

from decimal import DecimalException, Inexact, localcontext
from functools import lru_cache

from .memo_search import INF, MISSING, ZERO, SharedConversionFactor, _product, _sum


_MIN_ACTIVE_ARITY = 6
_MAX_TARGETS = 8
_MAX_FACTORS = 256
_MAX_PROJECTIONS = 262_144
_MAX_PRICE_CELLS = 65_536
_UNRESOLVED_CACHE = 128
_COST_CACHE = 512


def _indices(bits):
    while bits:
        bit = bits & -bits
        yield bit.bit_length() - 1
        bits ^= bit


@lru_cache(maxsize=_MAX_TARGETS + 1)
def _covering_masks(target_count):
    """For each required mask, return the bitset of its supersets."""
    full = (1 << target_count) - 1
    result = []
    for required in range(full + 1):
        optional = full ^ required
        subset = optional
        covering = 1 << required
        while subset:
            covering |= 1 << (required | subset)
            subset = (subset - 1) & optional
        result.append(covering)
    return tuple(result)


def _targets_by_node(factor, domains):
    bits = {}
    by_node = {}
    for node, projections in factor.uses:
        if node not in by_node:
            by_node[node] = dict.fromkeys(domains[node], 0)
        masks = by_node[node]
        for label in masks:
            target = projections[label]
            if target not in bits:
                if len(bits) == _MAX_TARGETS:
                    return None
                bits[target] = 1 << len(bits)
            masks[label] |= bits[target]
    return tuple(bits), by_node


def _price_rows(factor, sources, targets):
    rows = []
    for source in sources:
        prices = tuple(factor._price(source, target) for target in targets)
        row = [ZERO]
        for mask in range(1, 1 << len(targets)):
            bit = mask & -mask
            row.append(_sum((row[mask ^ bit], prices[bit.bit_length() - 1])))
        rows.append(tuple(row))
    return tuple(rows)


class _ExactSharedConversion:
    """Evaluate the minimum complete shared conversion cost in the given domains."""

    def __init__(self, factor, domains, sources, targets, by_node):
        self.scope = factor.scope
        self._producer = factor.producer
        self._consumers = []
        self._mandatory = 0
        covering = _covering_masks(len(targets))
        producer_uses = by_node.get(self._producer, {})
        self._source_by_label = {
            label: (sources[factor.result[label]], producer_uses.get(label, 0))
            for label in domains[self._producer]
        }
        self._sources = tuple(dict.fromkeys(self._source_by_label.values()))
        compatible = []
        for node, masks in by_node.items():
            if node == self._producer:
                continue
            options = set(masks.values())
            if len(options) == 1:
                self._mandatory |= next(iter(options))
                continue
            self._consumers.append((1 << len(compatible), node, masks))
            allowed = 0
            for mask in options:
                allowed |= covering[mask]
            compatible.append(allowed)
        self._all_unresolved = (1 << len(compatible)) - 1

        prices = _price_rows(factor, sources, targets)
        count = factor.count

        @lru_cache(maxsize=_UNRESOLVED_CACHE)
        def feasible_masks(unresolved):
            # A paying set covers a consumer only if one of its labels
            # serves all that consumer's ports with targets in the set.
            possible = covering[0]
            for index in _indices(unresolved):
                possible &= compatible[index]
            return possible

        @lru_cache(maxsize=_COST_CACHE)
        def price(unresolved, paid, source):
            source_index, producer_mask = source
            paid |= producer_mask
            row = prices[source_index]
            if not unresolved:
                cost = row[paid]
            else:
                eligible = feasible_masks(unresolved) & covering[paid]
                # Each eligible set contains a union attainable by choosing
                # one coverable label per consumer. Because prices are
                # nonnegative, permitting unused targets leaves the min exact.
                cost = min((row[mask] for mask in _indices(eligible)), default=INF)
            # A missing price remains infeasible at zero execution count.
            return INF if cost == INF else _product(cost, count)

        self._price = price

    def lower(self, partial):
        paid = self._mandatory
        unresolved = self._all_unresolved
        for bit, node, masks in self._consumers:
            label = partial.get(node, MISSING)
            if label is not MISSING:
                paid |= masks[label]
                unresolved ^= bit
        producer_label = partial.get(self._producer, MISSING)
        if producer_label is not MISSING:
            return self._price(unresolved, paid, self._source_by_label[producer_label])
        return min(self._price(unresolved, paid, source) for source in self._sources)


def tighten_shared_conversions(domains, factors, *, stats=None):
    """Use exact partial lower bounds for wide factors over at most eight targets.

    Keep each factor's original scope. Partial assignments use labels from the
    supplied domains. Leave factors unchanged when any setup budget is reached.
    """
    retained = []
    tightened = projections = price_cells = budget_refusals = target_refusals = arithmetic_refusals = 0
    with localcontext() as ctx:
        ctx.traps[Inexact] = True
        for factor in factors:
            if type(factor) is not SharedConversionFactor or len(factor.scope) < _MIN_ACTIVE_ARITY:
                retained.append(factor)
                continue
            sizes = tuple(len(domains[node]) for node in factor.scope)
            if not all(sizes) or sum(size > 1 for size in sizes) < _MIN_ACTIVE_ARITY:
                retained.append(factor)
                continue
            work = sum(len(domains[node]) for node, _ in factor.uses)
            if tightened >= _MAX_FACTORS or projections + work > _MAX_PROJECTIONS:
                budget_refusals += 1
                retained.append(factor)
                continue
            projections += work
            shape = _targets_by_node(factor, domains)
            if shape is None:
                target_refusals += 1
                retained.append(factor)
                continue
            targets, by_node = shape
            sources = {}
            for label in domains[factor.producer]:
                source = factor.result[label]
                if source not in sources:
                    sources[source] = len(sources)
            cells = len(sources) << len(targets)
            if price_cells + cells > _MAX_PRICE_CELLS:
                budget_refusals += 1
                retained.append(factor)
                continue
            price_cells += cells
            try:
                replacement = _ExactSharedConversion(factor, domains, sources, targets, by_node)
            except DecimalException:
                # Precomputation can see target sets that no assignment uses.
                arithmetic_refusals += 1
                retained.append(factor)
                continue
            retained.append(replacement)
            tightened += 1
    if stats is not None:
        stats.update(shared_conversion_bounds_tightened=tightened,
                     shared_conversion_bounds_projection_rows=projections,
                     shared_conversion_bounds_price_cells=price_cells,
                     shared_conversion_bounds_budget_refusals=budget_refusals,
                     shared_conversion_bounds_target_refusals=target_refusals,
                     shared_conversion_bounds_arithmetic_refusals=arithmetic_refusals)
    return tuple(retained)
