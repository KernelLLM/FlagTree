"""Exactly eliminate small, layout-only leaf domains before ranked search."""

from dataclasses import dataclass
from decimal import Decimal, localcontext
from itertools import product
from math import prod


@dataclass(frozen=True)
class _Elimination:
    node: str
    peers: tuple
    choice: dict


@dataclass(frozen=True)
class FoldedSearch:
    domains: dict
    factors: tuple
    elimination: tuple

    def restrict(self, assignment):
        return {node: assignment[node] for node in self.domains}

    def restore(self, assignment):
        restored = assignment.copy()
        for item in reversed(self.elimination):
            restored[item.node] = item.choice[tuple(restored[peer] for peer in item.peers)]
        return restored


def eliminate(model, factor_type, foldable, *, table_limit=1024):
    """Minimize over fold-only choices absent from every selection constraint."""
    domains = model.domains.copy()
    ordinary = model.ordinary
    protected = {node for rule in model.constraints for node in rule.scope}
    factors = list(model.factors)
    steps = []
    for node in sorted(set(foldable) - protected):
        if len(domains[node]) < 2:
            continue
        incident = tuple(f for f in factors if node in f.scope)
        adjacent = set(peer for f in incident for peer in f.scope) - {node}
        peers = tuple(sorted(peer for peer in adjacent if len(domains[peer]) > 1))
        if len(domains[node]) * prod(len(domains[peer]) for peer in peers) > table_limit:
            continue
        fixed = {peer: ordinary[peer] for peer in adjacent - set(peers)}
        options = (ordinary[node], *(label for label in domains[node] if label != ordinary[node]))
        table, choices = {}, {}
        with localcontext() as arithmetic:
            arithmetic.prec = max(arithmetic.prec, 64)
            for row in product(*(domains[peer] for peer in peers)):
                values = fixed | dict(zip(peers, row, strict=True))
                def cost(label):
                    complete = values | {node: label}
                    return sum((f.lower(complete) for f in incident), Decimal(0))

                value, label = min(((cost(label), label) for label in options), key=lambda pair: pair[0])
                table[row] = value
                choices[row] = label
        factors = [f for f in factors if node not in f.scope]
        if incident:
            factors.append(factor_type(peers, table))
        del domains[node]
        steps.append(_Elimination(node, peers, choices))
    return FoldedSearch(domains, tuple(factors), tuple(steps))
