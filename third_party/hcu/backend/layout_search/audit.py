"""Physical survival certificates for edited memory/reduction/MMA anchors.

Compiler-owned location origins follow clones without adding semantic attributes
that inhibit CSE. Missing or transformed origins are NOT silently accepted: they
need an explicit equivalence proof before a candidate can be model-selected.
"""
from __future__ import annotations
from dataclasses import dataclass
from .contracts import ContractError, UnsupportedScope

PRIMARY_ROLES = ('load-value', 'store-value', 'reduce-input', 'reduce-result',
                 'mma-lhs', 'mma-rhs', 'mma-accumulator', 'mma-result',
                 'atomic-value', 'atomic-result', 'gather-source', 'gather-index',
                 'gather-result', 'scan-input', 'scan-result')


def _shared_access(op, role):
    if role not in ('load-value', 'store-value'):
        return False
    roles = op.get('semantic_roles', {})
    return ('shared-source' in roles or 'shared-destination' in roles or
            any(p.get('pointer_address_space') == 3 for p in op.get('operands', ())))


def role_signatures(op, role):
    output = []
    for reference in op.get('semantic_roles', {}).get(role, []):
        side = 'operands' if reference['side'] == 'operand' else 'results'
        port = op[side][reference['index']]
        if not port.get('tensor'): continue
        if 'physical' not in port or 'element_type' not in port:
            raise ContractError('Native physical/type evidence is incomplete')
        output.append({'shape': port['shape'],
                       'element_type': reference.get('logical_dtype', port['element_type']),
                       'physical': port['physical'],
                       **({'shared_access': True} if _shared_access(op, role) else {}),
                       **({'instruction_operand': port['instruction_operand']} if port.get('instruction_operand') else {}),
                       **({'matrix_encoding': port['encoding']} if port.get('matrix_geometry') else {})})
        if role in ('atomic-value', 'atomic-result'):
            # A buffer atomic has a scalar base instead of a tensor of
            # pointers. Compare the address space and memory contract, not
            # the two different operand indices. MLIR verifies offset/mask
            # shapes and their encoding against the value.
            attrs = op.get('attributes', {})
            fields = ('atomic_rmw_op', 'sem', 'scope')
            addresses = op['semantic_roles'].get('address', ())
            if len(addresses) != 1 or any(k not in attrs for k in fields):
                raise ContractError('Missing atomic address or memory semantics')
            address, = addresses
            pointer = op['operands'][address['index']]
            if 'pointer_address_space' not in pointer:
                raise ContractError('Missing atomic pointer address space')
            output[-1]['atomic'] = dict(
                address_space=pointer['pointer_address_space'],
                **{key: attrs[key] for key in fields})
    return output


def edited_anchor_roles(source_catalog, specification):
    source = {op['id']: op for op in source_catalog['operations']}
    edited = {}
    for choice in specification['operations']:
        original = source[choice['id']]
        if original['kind'] not in ('soft-memory', 'reduction-input', 'coupled-compute') and not original.get('layout_mutable'): continue
        changed = any(choice[role][i] != port.get('encoding')
                      for role in ('operands', 'results')
                      for i, port in enumerate(original[role]) if port.get('tensor'))
        if changed:
            edited[choice['id']] = set(original.get('semantic_roles', {})) & set(PRIMARY_ROLES)
    return edited


def capture_expectations(source_catalog, specification, materialized_catalog, *, edited=None):
    if edited is None:
        edited = edited_anchor_roles(source_catalog, specification)
    by_origin = {}
    for op in materialized_catalog['operations']:
        for origin in op.get('origin_ids', []): by_origin.setdefault(origin, []).append(op)
    expected = {}
    originals = {op['id']: op for op in source_catalog['operations']}
    for origin, primary in edited.items():
        # NameLocs are debug/source wrappers, not exclusive semantic IDs. A
        # convert of an integer data leaf can inherit the defining load's loc;
        # that pure transfer is not a second memory decision. Multiple real
        # anchors with this origin still reject atomically.
        actual = [op for op in by_origin.get(origin, [])
                  if any(_shared_access(op, role) ==
                         (origin.startswith('supply') or _shared_access(originals.get(origin, {}), role))
                         for role in primary.intersection(op.get('semantic_roles', {})))]
        if len(actual) != 1:
            raise UnsupportedScope('Missing/ambiguous materialized decision origin: ' + origin)
        if not actual[0].get('semantic_roles'):
            raise UnsupportedScope('Native compiler has not exported semantic anchor roles')
        roles = {role: role_signatures(actual[0], role) for role in PRIMARY_ROLES}
        expected[origin] = {role: signatures for role, signatures in roles.items() if signatures}
        if not expected[origin]:
            raise UnsupportedScope('No physical primary decision port for ' + origin)
    return expected


@dataclass(frozen=True)
class SurvivalCertificate:
    passed: bool
    decisions: tuple[dict, ...]
    failures: tuple[dict, ...]


def audit_lowered_anchors(expected, lowered_catalog):
    by_origin = {}
    for op in lowered_catalog['operations']:
        for origin in op.get('origin_ids', []): by_origin.setdefault(origin, []).append(op)
    decisions = []; failures = []
    for origin, roles in expected.items():
        observed = by_origin.get(origin, [])
        if not observed:
            failures.append({'origin': origin, 'reason': 'origin_lost_without_equivalence_proof'})
            continue
        for role, signatures in roles.items():
            # RDD can inherit a global read's NameLoc on its new LDS read.
            # Require all clones in the requested space, including async replacements.
            shared = any(s.get('shared_access') for s in signatures)
            relevant = [(op, role_signatures(op, role)) for op in observed
                        if role in op.get('semantic_roles', {}) and _shared_access(op, role) == shared]
            if not relevant:
                failures.append({'origin': origin, 'role': role, 'reason': 'decision_port_lost'})
                continue
            for op, actual in relevant:
                same = signatures == actual
                row = {'origin': origin, 'lowered_op': op['id'], 'kind': op['name'],
                       'role': role, 'equivalent': same, 'expected': signatures, 'observed': actual}
                decisions.append(row)
                if not same:
                    failures.append({'origin': origin, 'role': role,
                                     'reason': 'physical_ownership_or_dtype_changed', 'lowered_op': op['id']})
    return SurvivalCertificate(not failures, tuple(decisions), tuple(failures))


def check_shared_allocations(expected, catalog):
    """Every surviving clone of each selected allocation must retain the descriptor."""
    observed = {}
    for op in catalog['operations']:
        if op['name'] == 'ttg.local_alloc':
            for origin in op['origin_ids']:
                if origin in expected:
                    observed.setdefault(origin, []).extend(port.get('shared_encoding') for port in op['results']
                                                           if port.get('memdesc'))
    if any(set(observed.get(origin, ())) != {encoding} for origin, encoding in expected.items()):
        raise ContractError('Private allocation disappeared or changed its shared encoding')
    return observed
