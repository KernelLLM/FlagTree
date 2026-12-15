"""Basis-level layout algebra over native physical bases (R2: neighborhood).

Blocked/MFMA factorizations are owned by the anchor domain (R1); this module
supplies the bounded neighborhood around anchors and their propagated
solutions: ordered basis permutations of explicit linear encodings.  Bases
are never invented here — they come from native-provided ``physical``
evidence attached to ports and seeds, and every derived encoding is still
only a request that native inference must validate.

Transform inventory:
  T1 swap adjacent lane bits      (depth 1, default channel)
  T2 reverse one level            (depth 1, default channel)
  T5 exchange bits across levels  (depth 1, risky: move-bits)
  T6 swap replica/zero slots      (depth 1, risky: replica-swap)
  T7 xor shear of adjacent bits   (depth 1, risky: xor-shear)

Depth-2 chains combine two primitives on different levels; every state is
deduplicated by its printed encoding and carries a replayable trace
(invariant I).
"""
from __future__ import annotations

from ..layout_encodings import LinearSpec, linear_encoding, parse_linear
from .policy import ExplorationPolicy

LEVELS = ('register', 'lane', 'warp', 'block')


def basis_levels(physical):
    """Normalize a native ``physical`` basis dict into level -> tuple rows."""
    if not isinstance(physical, dict):
        return None
    levels = {}
    for level in LEVELS:
        rows = physical.get(level)
        if rows is None:
            levels[level] = ()
        elif isinstance(rows, (list, tuple)) and all(
                isinstance(row, (list, tuple)) for row in rows):
            levels[level] = tuple(tuple(int(n) for n in row) for row in rows)
        else:
            return None
    if not any(levels[level] for level in ('register', 'lane', 'warp')):
        return None
    width = {len(row) for level in LEVELS for row in levels[level]}
    return levels if len(width) <= 1 else None


def levels_to_encoding(levels):
    return linear_encoding(LinearSpec(levels['register'], levels['lane'],
                                      levels['warp'], levels['block']))


def _updated(levels, **changes):
    merged = dict(levels)
    merged.update(changes)
    return merged


def _swap_adjacent(levels, level, index):
    rows = list(levels[level])
    if index < 0 or index + 1 >= len(rows):
        return None
    rows[index], rows[index + 1] = rows[index + 1], rows[index]
    return _updated(levels, **{level: tuple(rows)})


def _reverse_level(levels, level):
    if len(levels[level]) < 2:
        return None
    return _updated(levels, **{level: tuple(reversed(levels[level]))})


def _exchange_bits(levels, source, target, index=0):
    """Swap one basis vector between two resource levels (T5)."""
    source_rows, target_rows = list(levels[source]), list(levels[target])
    if index >= len(source_rows) or not target_rows:
        return None
    partner = len(target_rows) - 1 - index
    source_rows[index], target_rows[partner] = target_rows[partner], source_rows[index]
    return _updated(levels, **{source: tuple(source_rows), target: tuple(target_rows)})


def _swap_replica_slot(levels, level):
    """Exchange a zero (replica) row with its nearest active row (T6)."""
    rows = list(levels[level])
    zero = next((i for i, row in enumerate(rows) if not any(rows[i])), None)
    if zero is None:
        return None
    partner = zero + 1 if zero + 1 < len(rows) else zero - 1
    if partner < 0:
        return None
    rows[zero], rows[partner] = rows[partner], rows[zero]
    return _updated(levels, **{level: tuple(rows)})


def _xor_shear(levels, level, index):
    """Replace basis[i] with basis[i] xor basis[i-1] over GF(2) (T7)."""
    rows = list(levels[level])
    if index < 1 or index >= len(rows):
        return None
    rows[index] = tuple(a ^ b for a, b in zip(rows[index], rows[index - 1]))
    return _updated(levels, **{level: tuple(rows)})


def primitive_transforms(policy: ExplorationPolicy):
    """The declared primitive set: (name, risky flag, callable).

    Risky primitives are only applied when their name is declared in the
    policy; the flag marks the risk class, never the permission.
    """
    declared = [
        ('lane-bit-swap', False, lambda lv: _swap_adjacent(lv, 'lane', 0)),
        ('lane-bit-swap-tail', False, lambda lv: _swap_adjacent(
            lv, 'lane', max(len(lv['lane']) - 2, 0))),
        ('lane-reverse', False, lambda lv: _reverse_level(lv, 'lane')),
        ('register-reverse', False, lambda lv: _reverse_level(lv, 'register')),
        ('move-bits', True, lambda lv: _exchange_bits(lv, 'register', 'lane')),
        ('move-bits-warp', True, lambda lv: _exchange_bits(lv, 'lane', 'warp')),
        ('replica-swap', True,
         lambda lv: _swap_replica_slot(lv, 'lane') or _swap_replica_slot(lv, 'register')),
        ('xor-shear', True, lambda lv: _xor_shear(lv, 'lane', 1)),
    ]
    return tuple((name, risky, fn) for name, risky, fn in declared)


def iter_algebra_encodings(port, *, policy: ExplorationPolicy):
    """Bounded transform derivations for one port from native bases.

    Returns ``[(encoding, family, trace), ...]``.  Depth-2 chains only apply
    a second primitive that acts on a different level than the first.
    """
    if 'algebra' not in policy.channels:
        return
    bases = []
    natural = basis_levels(port.get('physical'))
    if natural is not None:
        bases.append(('natural', natural))
    for seed in port.get('candidates', ()):
        levels = basis_levels(seed.get('physical'))
        if levels is not None:
            bases.append((seed.get('family', 'seed'), levels))
    parsed = parse_linear(port.get('encoding', ''))
    if parsed is not None:
        bases.append(('natural-linear', {'register': parsed.register, 'lane': parsed.lane,
                                         'warp': parsed.warp, 'block': parsed.block}))
    existing = {port.get('encoding')}
    emitted = 0
    seen = set()
    primitives = primitive_transforms(policy)
    for origin, levels in bases:
        frontier = [(levels, ())]
        for depth in range(max(1, policy.algebra_depth)):
            next_frontier = []
            for state, trace in frontier:
                for name, risky, fn in primitives:
                    if risky and name not in policy.risky_transforms:
                        continue
                    if trace and trace[-1].rsplit('-', 1)[0] == name.rsplit('-', 1)[0]:
                        continue
                    derived = fn(state)
                    if derived is None:
                        continue
                    encoding = levels_to_encoding(derived)
                    if encoding in existing or encoding in seen:
                        continue
                    seen.add(encoding)
                    emitted += 1
                    yield encoding, 'algebra-' + name, (*trace, name)
                    if depth + 1 < policy.algebra_depth:
                        next_frontier.append((derived, (*trace, name)))
                    if emitted >= policy.max_algebra_derivations_per_port:
                        return
            frontier = next_frontier


def derive_algebra_encodings(port, *, policy: ExplorationPolicy):
    return list(iter_algebra_encodings(port, policy=policy))


def algebra_request_streams(catalog, *, policy: ExplorationPolicy):
    """Lazy neighborhoods grouped by their own tensor port."""
    if 'algebra' not in policy.channels:
        return
    for op in catalog['operations']:
        if op['kind'] not in ('soft-memory', 'reduction-input', 'coupled-compute') \
                and not op.get('layout_mutable'):
            continue
        for side in ('operand', 'result'):
            for index, port in enumerate(op.get(side + 's', ())):
                if not port.get('tensor'):
                    continue
                key = op['id'], side, index
                def requests(key=key, port=port):
                    for encoding, family, _trace in iter_algebra_encodings(port, policy=policy):
                        yield (*key, encoding), family
                yield key, requests()


def algebra_requests(catalog, *, policy: ExplorationPolicy):
    return [request for _key, stream in algebra_request_streams(catalog, policy=policy)
            for request in stream]
