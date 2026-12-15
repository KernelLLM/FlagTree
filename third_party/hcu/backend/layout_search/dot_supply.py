"""Plan only ordinary dot supply edges on the already assigned tensor graph.

The preview operates on a private materialization before any suffix runs.
Replay checks the exact sealed descriptors and never requests a new layout.
"""
import json
import re
from collections import defaultdict

from .audit import check_shared_allocations
from .budget import check_deadline
from .contracts import ContractError


def _refine(compiler, module, mode):
    changed, proof = compiler.hcu.layout.pack_static_fields(module, mode)
    changed.context = compiler.context
    return changed, json.loads(proof)['groups']


def _identity(group):
    # An RDD conversion may have inherited the global load's NameLoc.
    # The newly assigned allocation identity takes precedence over that ancestor.
    projected = [s for s in group['origins'] if s.startswith('supply')]
    if len(projected) == 1:
        return projected[0]
    roots = [s for s in group['origins'] if s.startswith('op')]
    return roots[0] if not projected and len(roots) == 1 else None


def _modes(groups, staged):
    if len(groups) > 1:
        yield 'shared-no-phase'
        yield 'shared-interfaces'
    for origin, group in groups.items():
        yield 'shared-no-phase@' + origin
        yield 'shared-interfaces@' + origin
        for field, name in (('bank_phase', 'bank-phase'), ('rotating', 'rotating'),
                            ('padding', 'padded'), ('linear', 'linear')):
            # A single static tile does not prove the offsets of a ring
            # buffer. Do not transfer a static padding/shear proof to a loop.
            if staged and name in ('padded', 'linear'):
                continue
            if group.get(field + '_supported'):
                yield 'shared-' + name + '@' + origin


def _supply_sets(groups, count):
    """Independent edges, both operands of one dot and the proved joint set.

    The ordinary (empty) plan already exists. No power set across a chain of
    unrelated dots. A missing or ambiguous proof only excludes that edge.
    """
    edges = tuple(f'supply{i}' for i in range(count) if f'supply{i}' in groups)
    sets = {edges: None}
    by_dot = defaultdict(list)
    for edge in edges:
        sets[(edge,)] = None
        owners = groups[edge].get('dot_origins', ())
        if len(owners) == 1:
            by_dot[owners[0]].append(edge)
    for pair in by_dot.values():
        if len(pair) == 2:
            sets[tuple(pair)] = None
    if any(origin.startswith('op') for origin in groups):
        sets[()] = None  # Also allow an existing allocation alone.
    return tuple(sets)


def plan_supplies(compiler, spec, *, deadline=None):
    if 'dot_supply' in spec:
        raise ContractError('A sealed supply cannot be expanded again')
    module = compiler.materialize(spec)
    count = compiler.hcu.layout.project_dot_supplies(module)
    if not count and not any(op['name'] == 'ttg.local_alloc' for op in compiler.catalog['operations']):
        return []
    _, rows = _refine(compiler, module, 'shared-interface-potential')
    groups = {}
    ambiguous = set()
    for row in rows:
        origin = _identity(row)
        if not origin:
            continue
        if origin in groups:
            ambiguous.add(origin)
        groups[origin] = row
    for origin in ambiguous:
        del groups[origin]
    # Each native group proves a private, non-aliasing descriptor. Preview
    # each recipe once, then restrict its effect to the chosen allocations.
    # Replay materializes exactly those edges and rechecks all descriptors.
    subsets = _supply_sets(groups, count)
    result = []
    seen = set()

    def emit(mode, selected, changes):
        expected = {key: groups[key]['old_encoding'] for key in selected}
        expected.update(changes)
        key = tuple(sorted(expected.items()))
        if key and key not in seen:
            result.append(dict(mode=mode, descriptors=expected))
            seen.add(key)

    for selected in subsets:
        emit('factory', selected, {})
    staged = any(op['name'] in ('scf.for', 'scf.while') for op in compiler.catalog['operations'])
    for mode in _modes(groups, staged):
        if deadline is not None:
            check_deadline(deadline)
        _, changed = _refine(compiler, module, mode)
        updates = {_identity(row): row['new_encoding'] for row in changed}
        if not updates or not updates.keys() <= groups.keys():
            continue
        for selected in subsets:
            changes = {key: value for key, value in updates.items()
                       if key in selected or key.startswith('op')}
            if changes:
                emit(mode, selected, changes)
    return result


def apply_supply(compiler, module, route):
    if compiler.source_stage != 'ttir' or compiler.original_pipeline or compiler.late_pipeline:
        raise ValueError('Cannot project a supply on an already lowered module')
    mode, expected = route['mode'], route['descriptors']
    if (not isinstance(expected, dict) or not expected or
            any(not re.fullmatch(r'(supply|op)(0|[1-9][0-9]*)', s) for s in expected)):
        raise ValueError('Sealed dot supply no longer matches the graph')
    # The descriptor keys form the sealed projection mask and are already
    # part of KernelPlan.view_choices, verification deltas and replay IDs.
    selected = sorted(int(s[6:]) for s in expected if s.startswith('supply'))
    if mode == 'factory' and len(selected) != len(expected):
        raise ValueError('Factory mode requires projected dot supplies')
    compiler.hcu.layout.project_dot_supplies(module, selected)
    if mode != 'factory':
        from .compiler import SHARED_RECIPES
        if mode.partition('@')[0] not in SHARED_RECIPES:
            raise ValueError('Unknown sealed dot supply')
        module, changes = _refine(compiler, module, mode)
        if not changes or any(expected.get(_identity(row)) != row['new_encoding'] for row in changes):
            raise ValueError('Sealed dot supply recipe changed')
    facts = json.loads(compiler.hcu.layout.anchor_facts(module, (), tuple(expected)))
    check_shared_allocations(expected, facts)
    return module
