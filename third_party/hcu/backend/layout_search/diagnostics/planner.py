"""Legacy offline bounded-plan probe; never imported by production search.

Kernel domains must already have compiler legality certificates. Structural
families coordinate edits across occurrences; no operator-name rules or measured
winner tables are consulted. This module does not pick per-kernel winners.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict, deque
from itertools import combinations, product
from .index_sampling import budgeted_choice_indices
import math
from types import MappingProxyType
from typing import Mapping
from ..contracts import ContractError, KernelPlan, OperatorGraph, OperatorPlan


@dataclass(frozen=True)
class VariantChoice:
    plan: KernelPlan
    family: str

    def __post_init__(self):
        if not isinstance(self.family, str) or not self.family:
            raise ContractError('A candidate needs a structural provenance family')


@dataclass(frozen=True)
class CandidatePool:
    plans: tuple[OperatorPlan, ...]
    variants: Mapping[str, KernelPlan]
    provenance: Mapping[str, tuple[str, ...]]
    theoretical_product: int
    truncated: bool
    uncovered_families: tuple[str, ...]


def generate_operator_plans(graph: OperatorGraph,
                            domains: Mapping[str, tuple[VariantChoice, ...]], *,
                            baseline: Mapping[str, str] | None = None,
                            max_plans: int = 64) -> CandidatePool:
    if type(max_plans) is not int or max_plans < 1:
        raise ContractError('max_plans must be positive')
    call_ids = tuple(call.id for call in graph.calls)
    if set(domains) != set(call_ids):
        raise ContractError('Kernel domains must cover every call occurrence')
    choices = {}
    variants = {}
    for call in graph.calls:
        domain = domains[call.id]
        if not isinstance(domain, tuple) or not domain:
            raise ContractError('Each call needs a nonempty immutable variant domain')
        unique = {}
        for choice in domain:
            if choice.plan.specialization != call.specialization or choice.plan.topology.target != graph.target:
                raise ContractError('Foreign kernel variant in call domain')
            unique.setdefault((choice.plan.id, choice.family), choice)
            variants[choice.plan.id] = choice.plan
        choices[call.id] = tuple(unique.values())
    base = dict(baseline) if baseline is not None else {c: choices[c][0].plan.id for c in call_ids}
    base_plan = OperatorPlan(graph.id, tuple((c, base[c]) for c in call_ids)) if set(base) == set(call_ids) else None
    if base_plan is None:
        raise ContractError('Baseline must cover every call occurrence')
    base_plan.validate(graph, variants)
    for call in call_ids:
        if base[call] not in {x.plan.id for x in choices[call]}:
            raise ContractError('Baseline is not in the corresponding domain')
    unique_domains = {c: tuple(dict.fromkeys(x.plan.id for x in choices[c])) for c in call_ids}
    theoretical = math.prod(len(unique_domains[c]) for c in call_ids)
    plans = {}; origins = {}; assignment_ids = {}; uncovered = set()

    def add(mapping, provenance):
        assignments = tuple((call, mapping[call]) for call in call_ids)
        existing = assignment_ids.get(assignments)
        if existing is not None:
            origins[existing].add(provenance)
            return True
        if len(plans) >= max_plans:
            return False
        plan = base_plan if assignments == base_plan.assignments else OperatorPlan(graph.id, assignments)
        plan.validate(graph, variants)
        plans[plan.id] = plan; origins[plan.id] = {provenance}
        assignment_ids[assignments] = plan.id
        return True

    add(base, 'baseline')
    # Reserve a complete representative for every legal wave count before
    # many provenance labels of the original topology can consume the pool.
    # Domain order starts with its topology's B0; this is structural coverage,
    # not a per-kernel performance decision.
    waves = sorted({variant.topology.num_warps for variant in variants.values()})
    for wave_count in waves:
        assignment = dict(base)
        for call in call_ids:
            options = [variant for variant in unique_domains[call] if variants[variant].topology.num_warps == wave_count]
            if options: assignment[call] = options[0]
        add(assignment, 'topology-representative:' + str(wave_count))
    # Reserve coordinated family representatives before single edits can consume
    # the pool. Both coupled GEMMs, for example, may need the same generic family.
    families = sorted({x.family for c, d in choices.items() for x in d if x.plan.id != base[c]})
    members_by_family = {family: {c: tuple(dict.fromkeys(x.plan.id for x in choices[c] if x.family == family))
                                  for c in call_ids} for family in families}
    family_buckets = defaultdict(deque)
    for family, members in members_by_family.items():
        topology_key = tuple(sorted({variants[variant].topology.num_warps
                                     for values in members.values() for variant in values}))
        family_buckets[topology_key].append(family)
    family_order = []
    while any(family_buckets.values()):
        for key in sorted(family_buckets):
            if family_buckets[key]: family_order.append(family_buckets[key].popleft())
    members_by_family = {family: members_by_family[family] for family in family_order}
    # Allocate representative family ordinals before constructing full plans.
    # A large family keeps its far endpoints without exhausting the pool on a
    # prefix; each supported topology was already reserved above.
    sizes = {family: max((len(values) for values in members.values()), default=0)
             for family, members in members_by_family.items()}
    selected, _ = budgeted_choice_indices(sizes, budget=max(0, max_plans - len(plans)))
    for family, members in members_by_family.items():
        for ordinal in selected[family]:
            assignment = dict(base)
            for call in call_ids:
                if members[call]:
                    assignment[call] = members[call][min(ordinal, len(members[call]) - 1)]
            add(assignment, 'coordinated-family:' + family)
        # A topology representative may already carry this complete family.
        member_sets = {call: set(values) for call, values in members.items()}
        if not any(all(variant in member_sets[call] if member_sets[call] else variant == base[call]
                       for call, variant in plan.assignments) for plan in plans.values()):
            uncovered.add(family)
    # Independent callsites and actual shared-storage edges each form indexed
    # domains. Only admitted indices become complete plan objects.
    if len(plans) < max_plans:
        sizes = {call: len(domain) for call, domain in unique_domains.items()}
        selected, _ = budgeted_choice_indices(sizes, budget=max_plans - len(plans))
        for call in call_ids:
            for ordinal in selected[call]:
                assignment = dict(base); assignment[call] = unique_domains[call][ordinal]
                add(assignment, 'single-occurrence')
    tensor_storage = {tensor.name: tensor.storage for tensor in graph.tensors}
    used_storage = {call.id: {tensor_storage[x] for x in call.buffers} for call in graph.calls}
    if len(plans) < max_plans:
        sizes = {(left, right): len(unique_domains[left]) * len(unique_domains[right])
                 for left, right in combinations(call_ids, 2) if used_storage[left] & used_storage[right]}
        selected, _ = budgeted_choice_indices(sizes, budget=max_plans - len(plans))
        for (left, right), ordinals in selected.items():
            for ordinal in ordinals:
                a, b = divmod(ordinal, len(unique_domains[right]))
                assignment = dict(base)
                assignment[left], assignment[right] = unique_domains[left][a], unique_domains[right][b]
                add(assignment, 'shared-storage-bridge')
    # Only enumerate a small complete product; large products remain explicitly
    # bounded. A truncated pool must never be reported as exhaustive/covered.
    if theoretical <= max_plans:
        for values in product(*(unique_domains[c] for c in call_ids)):
            add(dict(zip(call_ids, values)), 'small-complete-product')
    return CandidatePool(tuple(plans.values()), MappingProxyType(variants),
                         MappingProxyType({k: tuple(sorted(v)) for k, v in origins.items()}),
                         theoretical, len(plans) < theoretical, tuple(sorted(uncovered)))
