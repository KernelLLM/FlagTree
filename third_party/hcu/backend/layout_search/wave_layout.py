"""Explore wave counts and axis splits on typed, already discovered launch topologies."""
from collections import deque
from dataclasses import replace
from math import prod

from .coordinates import integer_attribute

from .layout_encodings import blocked_encoding, parse_blocked
from .structural_graph import TensorDataflow


def _power_of_two(value):
    return type(value) is int and value > 0 and value & (value - 1) == 0


def _blocked(encoding, rank, waves):
    layout = parse_blocked(encoding)
    if (layout is not None and len(layout.order) == rank
            and all(map(_power_of_two, layout.size_per_thread + layout.threads_per_warp + layout.warps_per_cta))
            and prod(layout.threads_per_warp) == 64 and prod(layout.warps_per_cta) == waves
            and blocked_encoding(layout) == encoding):
        return layout  # Round-trip excludes unsupported CTA layouts.


def _interleave(streams):
    pending = deque(map(iter, streams))
    while pending:
        stream = pending.popleft()
        item = next(stream, None)
        if item is not None:
            yield item
            pending.append(stream)


def _memory_access(op, shape):
    access = op.get('memory_access', {})
    if (tuple(access.get('shape', ())) != shape
            or any(p.get('pointer_address_space') == 3 for p in op.get('operands', ()))
            or any(k in op.get('semantic_roles', {}) for k in ('shared-source', 'shared-destination'))):
        return None
    varying = tuple(i for i in access.get('varying_axes', ()) if 0 <= i < len(shape) and shape[i] > 1)
    if varying:
        axis = TensorDataflow.contiguous_axis(op)
        contiguity = access.get('contiguity', ())
        if len(shape) == 1 and len(contiguity) == 1 and contiguity[0] > 1:
            axis = 0
        return (axis if axis in varying else None), varying


def _matrix_encoding(port, old, new):
    # Replace only the native warp vector. Preserve tilesPerWarp, instruction
    # shape, transposition, CTA layout and all backend-specific MFMA fields.
    encoding = port.get('encoding', '')
    field = 'warpsPerCTA = ' + str(list(old))
    if encoding.startswith('#ttg.amd_mfma<{') and encoding.count(field) == 1:
        return encoding.replace(field, 'warpsPerCTA = ' + str(list(new)))


def _placements(waves, capacity, old, local_axis=None):
    """Cover balanced and axis-heavy placements before their intermediate splits."""
    bits = waves.bit_length() - 1
    rank = len(old)
    # Beyond useful coverage, retain one replicated wave bit as a counterexample.
    upper = tuple(min(bits, n.bit_length()) for n in capacity)
    feasible = []
    def replicas(split):
        return prod(max(1, w // n) for w, n in zip(split, capacity))
    for split in _bounded_factors(bits, (0,) * rank, upper):
        if split != old and replicas(split) <= 2:
            feasible.append(split)
    if not feasible:
        return ()
    def pressure(split):
        return (replicas(split), split[local_axis] if local_axis is not None else 1,
                max(n // w for n, w in zip(capacity, split)),
                sum(abs(n.bit_length() - w.bit_length()) for n, w in zip(old, split)), split)
    ordered = sorted(feasible, key=pressure)
    tips = [min(ordered, key=lambda split: (replicas(split), -split[axis])) for axis in range(rank)]
    return tuple(dict.fromkeys([ordered[0], *tips, *ordered[1:]]))


def _seed_layouts(port, rank, original, validated):
    natural = _blocked(port.get('encoding'), rank, original)
    if natural is None:
        return
    yield natural
    # Pair the warp experiment with one existing per-thread/lane packing.
    # This lets the same warp split exercise different vector widths without
    # opening a register/lane grid. Only use a seed already validated here.
    for seed in port.get('candidates', ()):
        encoding = seed['encoding']
        if encoding not in validated:
            continue
        layout = _blocked(encoding, rank, original)
        if (layout is not None and layout.order == natural.order
                and (layout.size_per_thread, layout.threads_per_warp) !=
                    (natural.size_per_thread, natural.threads_per_warp)):
            yield layout
            return


def _anchor_requests(op, ref, role, port, original, waves, domains):
    shape = tuple(port.get('shape', ()))
    if (not port.get('tensor') or len(shape) not in (1, 2, 3) or not all(map(_power_of_two, shape))
            or prod(shape) == 1):
        return
    key = op['id'], ref['side'], ref['index']
    axis, varying = None, tuple(range(len(shape)))
    packings = []
    if role == 'mma-result':
        geometry = port.get('matrix_geometry', {})
        instruction = tuple(geometry.get('instruction_shape', ()))[:2]
        tiles = tuple(geometry.get('tiles_per_warp') or (1, 1))
        old = tuple(geometry.get('warps_per_cta', ()))
        if (len(shape) != 2 or len(old) != 2 or len(instruction) != 2 or len(tiles) != 2
                or not all(map(_power_of_two, old + instruction + tiles)) or prod(old) != original):
            return
        span = tuple(n * t for n, t in zip(instruction, tiles))
        packings.append((old, span, None))
    else:
        if role == 'reduce-input':
            axis = integer_attribute(op.get('attributes', {}).get('axis'))
            if axis is None or not 0 <= axis < len(shape) or shape[axis] == 1:
                return
        else:
            access = _memory_access(op, shape)
            if access is None or port.get('index_source'):
                return
            axis, varying = access
        for layout in _seed_layouts(port, len(shape), original, domains.get(key, ())):
            span = tuple(s * l for s, l in zip(layout.size_per_thread, layout.threads_per_warp))
            packings.append((layout.warps_per_cta, span, layout))

    def for_topology(waves, packing):
        old, span, layout = packing
        capacity = tuple(max(1, n // s) if i in varying else 1 for i, (n, s) in enumerate(zip(shape, span)))
        # When a reduction fits in at most two lane/register tiles, try
        # avoiding inter-wave communication first. For contiguous memory,
        # prioritize independent rows when the fast axis fits in one tile.
        local_axis = None
        if axis is not None and capacity[axis] <= (2 if role == 'reduce-input' else 1):
            local_axis = axis
        for new in _placements(waves, capacity, old, local_axis):
            encoding = (blocked_encoding(replace(layout, warps_per_cta=new)) if layout is not None
                        else _matrix_encoding(port, old, new))
            if encoding is None:
                continue
            if role == 'mma-result':
                reason = 'balanced-mn' if new[0] == new[1] else 'split-m' if new[0] > new[1] else 'split-n'
            elif role == 'reduce-input':
                reason = 'wave-local-reduction' if new[axis] == 1 else 'cross-wave-reduction'
            else:
                reason = 'strided-tiles' if axis is None else 'independent-rows' if new[axis] == 1 else 'split-segments'
            yield dict(reason=reason, role=role, name=op['name'], shape=shape, axis=axis, varying_axes=varying,
                origin_ids=tuple(op.get('origin_ids', ())), lineage_ids=tuple(op.get('lineage_ids', ())),
                source_roots=tuple(port.get('source_roots', ())), element_type=port.get('element_type'),
                wave_tile=span, original_warps=original, original_warps_per_cta=old, num_warps=waves,
                warps_per_cta=new, request=(*key, encoding))
    yield from _interleave(for_topology(waves, packing) for packing in packings)


def propose_wave_layouts(catalog, topologies, port_domains):
    """Propose typed partition breakpoints for compute, read and write anchors."""
    if catalog.get('wave_size') != 64:
        return ()
    original = catalog['num_warps']
    waves = sorted(topologies, key=lambda w: (abs(w.bit_length() - original.bit_length()), w))
    anchors = {}
    for op in catalog['operations']:
        roles = {'coupled-compute': ('mma-result',), 'reduction-input': ('reduce-input',),
                 'soft-memory': ('load-value', 'store-value')}.get(op.get('kind'), ())
        for role in roles:
            refs = op.get('semantic_roles', {}).get(role, ())
            if not refs or (role == 'reduce-input' and op['name'] != 'tt.reduce'):
                continue
            # Native inference couples all inputs of a variadic reduction.
            ref = refs[0]
            port = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
            anchors.setdefault(role, []).append((op, ref, role, port))

    def for_role(role, wave_count):
        return _interleave(_anchor_requests(*anchor, original, wave_count, port_domains)
                           for anchor in anchors[role])

    def for_topology(wave_count):
        return _interleave(for_role(role, wave_count) for role in
                           ('mma-result', 'reduce-input', 'load-value', 'store-value') if role in anchors)

    return tuple(_interleave(for_topology(w) for w in waves))


def matches_wave_layout(catalog, graph, proposal):
    """Match the original typed port before requesting a target relation."""
    request = tuple(proposal['request'])
    operation, side, index, encoding = request
    op = graph.operations.get(operation)
    role = proposal['role']
    if (catalog['num_warps'] != proposal['num_warps'] or op is None or op['name'] != proposal['name']
            or any(tuple(op.get(key, ())) != tuple(proposal[key]) for key in ('origin_ids', 'lineage_ids'))
            or not any(r['side'] == side and r['index'] == index for r in op.get('semantic_roles', {}).get(role, ()))):
        return False
    field = 'operands' if side == 'operand' else 'results'
    port = op[field][index]
    shape = tuple(proposal['shape'])
    if (not port.get('tensor') or tuple(port.get('shape', ())) != shape
            or tuple(port.get('source_roots', ())) != tuple(proposal['source_roots'])
            or port.get('element_type') != proposal['element_type']):
        return False
    if role == 'mma-result':
        current = port.get('matrix_geometry', {}).get('warps_per_cta', ())
        matches = _matrix_encoding(port, current, proposal['warps_per_cta']) == encoding
    else:
        axis = (integer_attribute(op.get('attributes', {}).get('axis')) if role == 'reduce-input'
                else _memory_access(op, shape))
        expected = proposal['axis'] if role == 'reduce-input' else (proposal['axis'], tuple(proposal['varying_axes']))
        matches = axis == expected and _blocked(port['encoding'], len(shape), catalog['num_warps']) is not None
    return matches


def _bounded_factors(total, lower, upper):
    """Yield feasible power-of-two vectors in the old repr ordering.

    Prefix bounds prune impossible suffixes before constructing a vector.
    Only the few vectors requested by a bucket are visited.
    """
    rank = len(lower)
    low_suffix, high_suffix = [0] * (rank + 1), [0] * (rank + 1)
    for axis in range(rank - 1, -1, -1):
        low_suffix[axis] = low_suffix[axis + 1] + lower[axis]
        high_suffix[axis] = high_suffix[axis + 1] + upper[axis]
    if any(lo > hi for lo, hi in zip(lower, upper)) or not low_suffix[0] <= total <= high_suffix[0]:
        return

    def visit(axis, remaining, prefix):
        if axis == rank:
            yield prefix
            return
        lo = max(lower[axis], remaining - high_suffix[axis + 1])
        hi = min(upper[axis], remaining - low_suffix[axis + 1])
        for exponent in sorted(range(lo, hi + 1), key=lambda n: str(1 << n) + ','):
            yield from visit(axis + 1, remaining - exponent, (*prefix, 1 << exponent))

    yield from visit(0, total, ())
