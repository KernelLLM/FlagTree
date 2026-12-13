"""Bounded composition of complete verified kernel configurations.

Explicit anchor pins, including pins to the original layout, distinguish an
intended decision from propagation collateral. Composition never reads a timing,
operator name, reference layout, or tensor value. Native materialize/verify and
physical-survival checks remain mandatory after every accepted composition.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import cached_property
import copy
from .contracts import ContractError, identity


@dataclass(frozen=True)
class PlanIntent:
    specification: dict
    pins: dict
    family: str

    @cached_property
    def id(self):
        return identity((self.specification, self.pins))


def _choose(original, left, right, prefer):
    if left == right: return copy.deepcopy(left)
    if left == original: return copy.deepcopy(right)
    if right == original: return copy.deepcopy(left)
    return copy.deepcopy(left if prefer == 'left' else right)


def compose_specifications(baseline, left: PlanIntent, right: PlanIntent, operation_names, *, prefer='left'):
    if prefer not in ('left', 'right'):
        raise ContractError('Invalid composition conflict policy')
    for source in (left.specification, right.specification):
        if any(source.get(key) != baseline.get(key) for key in ('schema', 'num_warps', 'module_fingerprint')):
            raise ContractError('Cannot compose different planning snapshots/topologies')
    for key in left.pins.keys() & right.pins.keys():
        if left.pins[key] != right.pins[key]: return None
    pins = dict(left.pins, **right.pins)
    base = {op['id']: op for op in baseline['operations']}
    a = {op['id']: op for op in left.specification['operations']}
    b = {op['id']: op for op in right.specification['operations']}
    if set(a) != set(base) or set(b) != set(base) or not set(pins) <= set(base):
        raise ContractError('Composition requires complete operation assignments and real anchor pins')
    result = copy.deepcopy(baseline)
    assignments = []
    for op in baseline['operations']:
        key = op['id']
        if key in pins:
            # A root can intentionally pin its baseline configuration even if
            # another seed propagated a change through that anchor as collateral.
            chosen = copy.deepcopy(pins[key])
        elif operation_names[key] in ('scf.for', 'scf.if', 'scf.yield'):
            chosen = {'id': key}
            for role in ('operands', 'results'):
                if not len(op[role]) == len(a[key][role]) == len(b[key][role]):
                    raise ContractError('SCF composition arity mismatch')
                chosen[role] = [_choose(old, x, y, prefer)
                                for old, x, y in zip(op[role], a[key][role], b[key][role])]
        else:
            # Ordinary op configs are coupled. Do not merge their individual
            # ports; getValueAs inserts legal edge conversions between configs.
            chosen = _choose(op, a[key], b[key], prefer)
        assignments.append(chosen)
    result['operations'] = assignments
    original = baseline.get('block_arguments', {})
    arguments = {}
    for key in original.keys() | left.specification.get('block_arguments', {}).keys() | right.specification.get('block_arguments', {}).keys():
        value = _choose(original.get(key), left.specification.get('block_arguments', {}).get(key, original.get(key)),
                         right.specification.get('block_arguments', {}).get(key, original.get(key)), prefer)
        if value is not None: arguments[key] = value
    result['block_arguments'] = arguments
    return PlanIntent(result, copy.deepcopy(pins), 'composed')
