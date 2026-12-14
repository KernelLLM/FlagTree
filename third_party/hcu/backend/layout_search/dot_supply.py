"""Plan only ordinary dot supply edges on the already assigned tensor graph.

The preview operates on a private materialization before any suffix runs.
Replay checks the exact sealed descriptors and never requests a new layout.
"""
import json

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


def plan_supplies(compiler, spec, *, deadline=None):
    if 'dot_supply' in spec:
        raise ContractError('A sealed supply cannot be expanded again')
    module = compiler.materialize(spec)
    count = compiler.hcu.layout.project_dot_supplies(module)
    if not count and not any(op['name'] == 'ttg.local_alloc' for op in compiler.catalog['operations']):
        return []
    _, rows = _refine(compiler, module, 'shared-interface-potential')
    groups = {}
    for row in rows:
        origin = _identity(row)
        if not origin:
            continue
        if origin in groups:
            raise ValueError('Ambiguous shared allocation origin')
        groups[origin] = row
    predicted = {'supply' + str(i) for i in range(count)}
    if not predicted.issubset(groups):
        # The ordinary, unprojected plan remains independently available.
        return []
    factory = {key: groups[key]['old_encoding'] for key in sorted(predicted)}
    result = []
    if factory:
        result.append(dict(mode='factory', descriptors=factory))
    staged = any(op['name'] in ('scf.for', 'scf.while') for op in compiler.catalog['operations'])
    seen = {tuple(sorted(factory.items()))}
    for mode in _modes(groups, staged):
        if deadline is not None:
            check_deadline(deadline)
        _, changed = _refine(compiler, module, mode)
        if not changed or any(_identity(row) not in groups for row in changed):
            continue
        expected = dict(factory)
        expected.update((_identity(row), row['new_encoding']) for row in changed)
        key = tuple(sorted(expected.items()))
        if key not in seen:
            result.append(dict(mode=mode, descriptors=expected))
            seen.add(key)
    return result


def apply_supply(compiler, module, route):
    if compiler.source_stage != 'ttir' or compiler.original_pipeline or compiler.late_pipeline:
        raise ValueError('Cannot project a supply on an already lowered module')
    mode, expected = route['mode'], route['descriptors']
    count = compiler.hcu.layout.project_dot_supplies(module)
    actual = {'supply' + str(i) for i in range(count)}
    if not expected or actual != {s for s in expected if s.startswith('supply')}:
        raise ValueError('Sealed dot supply no longer matches the graph')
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
