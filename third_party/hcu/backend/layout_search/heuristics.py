"""Layout requests from the immutable planning snapshot and natural closure."""
from collections import Counter, defaultdict, deque
from itertools import pairwise
from math import gcd, prod
import re

from .budget import check_deadline
from .coordinates import coordinate_requests, integer_attribute, permutation_attribute
from .layout_encodings import LinearSpec, linear_encoding, parse_blocked, parse_mfma
from .physical_layout import ordered_physical_key
from .proposal import Proposal, global_memory, data_ports, role_ports
from .interface_probes import interface_probes, reduction_publication
from .structural_graph import TensorDataflow, matrix_tile_capacity


from .candidate_rules import HEURISTIC_RULES
from .cohort_probes import cohort_probes, merged_readers
from .matrix_probes import matrix_strips, packet_boundary

RESOURCES = ('register', 'lane', 'warp', 'block')
WIDTH_FACTS = ('contiguity', 'alignment_elements', 'mask_run')


def same_wave_anchor(original, target, root):
    op, side, index, _ = root
    node = target.operations[op]
    port = target.port(op, side, index)

    def signature(operation, endpoint):
        roles = tuple(sorted(role for role, refs in operation.get('semantic_roles', {}).items()
                             if any(ref['side'] == side and ref['index'] == index for ref in refs)))
        return (operation['name'], endpoint.get('shape'), endpoint.get('element_type'),
                operation.get('attributes', {}).get('axis'),
                endpoint.get('source_roots', ()), roles)

    token = signature(node, port)
    origins = set(node.get('origin_ids', ()))
    lineage = set(node.get('lineage_ids', ()))
    if not origins and not lineage:
        return False
    for candidate in original.operations.values():
        if not (origins.intersection(candidate.get('origin_ids', ())) or
                lineage.intersection(candidate.get('lineage_ids', ()))):
            continue
        inputs = candidate['operands' if side == 'operand' else 'results']
        if index < len(inputs) and signature(candidate, inputs[index]) == token:
            return True
    return False


def repeated_atomic_loops(catalog):
    """Detect independent loop stages with tensor atomic issue pressure."""
    operations = {op['id']: op for op in catalog['operations']}
    loops = set()
    for op in operations.values():
        if op['kind'] != 'hard-atomic' or not any(
                prod(port['shape']) > 1 for _, port in role_ports(op, 'atomic-value')):
            continue
        parent = operations.get(op.get('parent_id'))
        while parent is not None:
            if parent['name'] in ('scf.for', 'scf.while'):
                loops.add(parent['id'])
                break
            parent = operations.get(parent.get('parent_id'))
        if len(loops) > 1:
            return True
    return False


def straight_line_tile_elements(catalog):
    """Find work for a broader lane exploration at independent launches."""
    operations = catalog['operations']
    if any(op['kind'] in ('coupled-compute', 'hard-atomic') or
           op['name'] in ('scf.for', 'scf.while', 'tt.call', 'func.call')
           for op in operations):
        return 0
    return max((prod(port['shape']) for op in operations if global_memory(op)
                for _, port in data_ports(op)), default=0)


def loop_expansion(catalog):
    """Identify loops where more waves mostly replicate a recurring vector."""
    operations = catalog['operations']
    wave_size = catalog.get('wave_size')
    looping = any(op['name'] in ('scf.for', 'scf.while') for op in operations)
    if not wave_size:
        return None
    if any(op['kind'] in ('coupled-compute', 'hard-atomic') or
           op['name'] in ('tt.scan', 'tt.call', 'func.call', 'ttg.local_alloc') for op in operations):
        return None
    reads, writes = [], []
    read_tiles, written_tiles = set(), set()
    reductions = Counter()
    for op in operations:
        if global_memory(op):
            for key, port in data_ports(op):
                read = key[1] == 'result'
                shape = tuple(port['shape'])
                (reads if read else writes).append(shape)
                argument = (op.get('memory_access') or {}).get('argument_index')
                if argument is not None and len(shape) == 2:
                    (read_tiles if read else written_tiles).add((argument, shape))
        if op['name'] == 'tt.reduce':
            for _, port in role_ports(op, 'reduce-input'):
                shape = tuple(port['shape'])
                axis = _axis(op, shape)
                if axis is not None:
                    reductions[len(shape), shape[axis]] += 1
    if not reads or not writes:
        return None
    # Require multiple streams. A single load/store loop may distribute
    # independent work even if the visible tensor has only a few elements.
    shape = reads[0]
    original = catalog['num_warps']
    if (looping and len(reads) + len(writes) > 2 and len(shape) == 1 and
            all(s == shape for s in (*reads, *writes)) and
            1 < shape[0] <= wave_size * original and
            all(prod(p['shape']) <= shape[0] for op in operations
                for p in (*op['operands'], *op['results']) if p.get('tensor'))):
        return 'uniform-vector-loop', original

    # Repeated scalar and row reductions sharing a long inner extent.
    # Preserve the adjacent launch above both vector coverage and the
    # original topology. Larger launches still get their natural controls.
    paired = [width for (rank, width), count in reductions.items()
              if rank == 1 and count > 1 and reductions[2, width] > 1 and width > wave_size]
    if paired:
        coverage = max(original, (max(paired) + wave_size - 1) // wave_size)
        # Both a single update and a recurrence may read and write the same
        # state tile. Once every normalization element has a lane, another
        # wave mostly duplicates the vector and its scalar reductions.
        if any(shape[1] in paired for _, shape in read_tiles & written_tiles):
            return 'feedback-vector-replication', coverage
        if looping:
            return 'recurrent-reduction', 2 * coverage
    return None


def single_matrix_wave_tiles(catalog):
    matrices = [port for op in catalog['operations'] for _, port in role_ports(op, 'mma-result')
                if port.get('matrix_geometry')]
    if len(matrices) != 1:
        return 0
    capacity = matrix_tile_capacity(matrices[0])
    return prod(capacity) if capacity else 0


def matrix_reduction_expansion(space):
    """Find the launch boundary for dots sharing the surviving reduction axis."""
    matrices = space.ownership.get('matrix_roots', ())
    reductions = space.ownership.get('owned_reductions', ())
    if len(matrices) < 2 or not reductions:
        return None
    outputs = [p for dot in matrices for _, p in role_ports(space.graph.operations[dot], 'mma-result')]
    tiles = [matrix_tile_capacity(p) for p in outputs]
    if len(tiles) != len(matrices) or not all(tiles):
        return None
    components = {space.dataflow.coordinate_component(p['value_id']) for p in outputs}
    survivors = set()
    for ident in reductions:
        op = space.graph.operations[ident]
        for _, port in role_ports(op, 'reduce-input'):
            axis = _axis(op, port['shape'])
            if (len(port['shape']) != 2 or axis is None or
                    space.dataflow.coordinate_component(port['value_id']) not in components):
                return None
            survivors.add((1 - axis, port['shape'][1 - axis]))
    if len(survivors) != 1:
        return None
    (axis, extent), = survivors
    if any(p['shape'][axis] != extent for p in outputs):
        return None
    # Beyond the first split across the reduced dimension, the row
    # statistics have to cross additional waves for each dependent dot.
    # Always retain the original launch and complete natural controls.
    coverage = min(max(map(prod, tiles)), 2 * max(tile[axis] for tile in tiles))
    return 'matrix-reduction', max(space.original_wave, coverage)


def _one_role(op, role):
    return next(role_ports(op, role), (None, None))


def _axis(op, shape):
    axis = integer_attribute(op.get('attributes', {}).get('axis'))
    return axis if axis is not None and 0 <= axis < len(shape) else None


def _change_fields(encoding, **fields):
    """Edit just the named vectors, retaining all nominal encoding contracts."""
    for field, values in fields.items():
        encoding, count = re.subn(rf'\b{field}\s*=\s*\[[^\]]*\]',
                                   f'{field} = {list(values)}', encoding, count=1)
        if not count:
            return None
    return encoding


def _move_factor(factors, source, target):
    changed = list(factors)
    changed[source] //= 2
    changed[target] *= 2
    return tuple(changed)


def _set_factor(factors, axis, value):
    changed = list(factors)
    changed[axis] = value
    return tuple(changed)


def _coverage(extents, spans, factors):
    return tuple(min(factor, (extent + span - 1) // span)
                 for extent, span, factor in zip(extents, spans, factors))


def _grain_landmarks(grain, maximum):
    if maximum < 1:
        return ()
    # Include scalar access, both sides of the current packing, and the
    # widest power of two the address/mask or tile actually supports.
    widest = 1 << (maximum.bit_length() - 1)
    return tuple(value for value in dict.fromkeys((grain // 2, grain * 2, 1, widest))
                 if 1 <= value <= maximum and value != grain)


def _wave_moves(waves, extents, spans, useful):
    old = _coverage(extents, spans, waves)
    for source, count in enumerate(waves):
        if count == 1:
            continue
        for target in useful:
            if source == target:
                continue
            changed = _move_factor(waves, source, target)
            if _coverage(extents, spans, changed) != old:
                yield changed


def _partition_breakpoints(factors, extents, spans, useful):
    """Transfer directly to a coverage boundary, keeping the CTA size fixed."""
    for target in useful:
        needed = (extents[target] + spans[target] - 1) // spans[target]
        for limit in dict.fromkeys((1 << (needed - 1).bit_length(), prod(factors))):
            changed = list(factors)
            # Take replicated slots before removing productive work on another axis.
            donors = sorted((i for i in range(len(factors)) if i != target),
                            key=lambda i: factors[i] * spans[i] / extents[i], reverse=True)
            for donor in donors:
                while changed[target] < limit and changed[donor] > 1:
                    changed[donor] //= 2
                    changed[target] *= 2
            if _coverage(extents, spans, factors) != _coverage(extents, spans, changed):
                yield tuple(changed)


def _address_breakpoints(op, port):
    facts = op.get('memory_access', {})
    layout = parse_blocked(port['encoding'])
    shape = port['shape']
    if not layout or not all(len(facts.get(k, ())) == len(shape) for k in WIDTH_FACTS):
        return
    for axis in facts.get('varying_axes', ()):
        bound = min(shape[axis], facts.get('instruction_limit', 1),
                    *(facts[k][axis] for k in WIDTH_FACTS))
        order = (axis, *(i for i in layout.order if i != axis))
        for shift in range(1, bound.bit_length()):
            grain = 1 << shift
            for other in facts['varying_axes']:
                if other == axis or shape[other] <= 1:
                    continue
                sizes = _set_factor(layout.size_per_thread, axis, grain)
                lanes = list(layout.threads_per_warp)
                span = lanes[axis] * layout.size_per_thread[axis]
                if span % grain or not span // grain or span // grain == lanes[axis]:
                    continue
                pair = lanes[axis] * lanes[other]
                lanes[axis] = span // grain
                if pair % lanes[axis]:
                    continue
                lanes[other] = pair // lanes[axis]
                yield _change_fields(port['encoding'], sizePerThread=sizes, threadsPerWarp=lanes,
                                     order=order), (('axis', axis), ('thread_grain', grain),
                                                    ('vector_width_bound', bound), ('wave_span', span))


def _line_boundaries(op, port):
    facts, layout = op.get('memory_access', {}), parse_blocked(port['encoding'])
    bits = port.get('element_bits', 0)
    if not layout or bits < 8:
        return
    # gfx936's calibrated VMEM line is 64 B. A lane-span crossing
    # concerns the main contiguous region, independently of a masked tail.
    for axis in facts.get('varying_axes', ()):
        for other in facts['varying_axes']:
            if axis == other or facts['contiguity'][axis] < 2 or layout.order[0] != axis:
                continue
            grain = layout.size_per_thread[axis]
            pair = layout.threads_per_warp[axis] * layout.threads_per_warp[other]
            for boundary in (512 // bits, facts['mask_run'][axis]):
                if boundary < grain:
                    continue
                before = 1 << ((boundary // grain).bit_length() - 1)
                for count in (before, before * 2):
                    if count > pair or count * grain > min(facts['contiguity'][axis], port['shape'][axis]):
                        continue
                    lanes = list(layout.threads_per_warp)
                    lanes[axis], lanes[other] = count, pair // count
                    yield _change_fields(port['encoding'], threadsPerWarp=lanes), (
                        ('axis', axis), ('boundary_elements', boundary), ('contiguous_wave_span', count * grain))


def _linear_address_moves(op, port):
    if port.get('encoding_kind') != 'linear' or not port.get('physical'):
        return
    facts = op.get('memory_access', {})
    _, levels = ordered_physical_key(port['shape'], port['physical'])
    for axis in facts.get('varying_axes', ()):
        width = min(facts['contiguity'][axis], facts['alignment_elements'][axis],
                    facts['mask_run'][axis], facts['instruction_limit'])
        for source, target in ((0, 1), (1, 0)):
            src, dst = levels[source], levels[target]
            bit = next((i for i, row in enumerate(src) if 0 < row[axis] < width), None)
            spare = next((i for i, row in enumerate(dst) if not row[axis]), None)
            if bit is None or spare is None:
                continue
            moved = [list(rows) for rows in levels]
            moved[source][bit], moved[target][spare] = dst[spare], src[bit]
            yield linear_encoding(LinearSpec(*moved)), (('axis', axis), ('from', source), ('bit', src[bit][axis]))


def _group_bits(port, axis, width, *, allow_shear=False):
    """Put an active address/fragment bit at the requested physical lane-group boundary."""
    if port.get('encoding_kind') not in ('blocked', 'linear') or not port.get('physical') or width < 2:
        return
    _, levels = ordered_physical_key(port['shape'], port['physical'])
    lane = levels[1]
    slot = min(len(lane), (width - 1).bit_length()) - 1
    if slot < 0 or any(any(row) for row in levels[3]):
        return
    for i, row in enumerate(lane):
        if i <= slot or not row[axis] or lane[slot][axis]:
            continue
        changed = list(levels)
        changed[1] = (*lane[:slot], row, *lane[slot:i], *lane[i+1:])
        yield linear_encoding(LinearSpec(*changed)), (('axis', axis), ('from', i), ('to', slot))
        break

    if allow_shear:
        for i in range(1, min(len(lane), slot + 1)):
            if not lane[i][axis] or not lane[i-1][axis]:
                continue
            combined = tuple(a ^ b for a, b in zip(lane[i], lane[i-1]))
            if sum(bool(v) for v in combined) != 1:
                continue
            changed = list(levels)
            changed[1] = (*lane[:i], combined, *lane[i+1:])
            yield linear_encoding(LinearSpec(*changed)), (('axis', axis), ('shear_slot', i))
            break


def _memory_moves(op, port):
    shape = tuple(port['shape'])
    layout = parse_blocked(port['encoding'])
    facts = op.get('memory_access', {})
    if not layout or not all(len(facts.get(key, ())) == len(shape) for key in WIDTH_FACTS):
        return
    useful = tuple(axis for axis in facts.get('varying_axes', ()) if shape[axis] > 1)
    for axis in useful:
        if facts['contiguity'][axis] < 2:
            continue
        width = layout.size_per_thread[axis]
        legal_width = min(facts['contiguity'][axis], facts['alignment_elements'][axis],
                          facts['mask_run'][axis], facts.get('instruction_limit', 1), shape[axis])
        order = (axis, *(other for other in layout.order if other != axis))

        def offer(reason, grain, selected_order, **fields):
            width_bound = min(grain, legal_width) if selected_order[0] == axis else 1
            witness = (('axis', axis), ('thread_grain', grain), ('vector_width_bound', width_bound))
            return _change_fields(port['encoding'], **fields), reason, witness

        if order != layout.order and legal_width >= 2:
            yield offer('continuous-axis', width, order, order=order)
        for grain in _grain_landmarks(width, min(shape[axis], max(width // 2, legal_width))):
            if grain > width and grain > legal_width:
                continue
            sizes = _set_factor(layout.size_per_thread, axis, grain)
            yield offer('thread-grain', grain, order, sizePerThread=sizes, order=order)
            # Preserve the contiguous span when the compensating lane bit has
            # a real destination. Wave64 is preserved in both directions.
            if grain not in (width // 2, width * 2):
                continue  # Couple only a one-bit change in packing with lane placement.
            for other in useful:
                if other == axis:
                    continue
                source, target = (axis, other) if grain > width else (other, axis)
                lanes = layout.threads_per_warp
                if lanes[source] > 1 and shape[target] > sizes[target] * lanes[target]:
                    yield offer('thread-lane-trade', grain, order, sizePerThread=sizes, order=order,
                                threadsPerWarp=_move_factor(lanes, source, target))
        for other in useful:
            if other == axis:
                continue
            for source, target in ((axis, other), (other, axis)):
                lanes = layout.threads_per_warp
                if lanes[source] > 1 and shape[target] > layout.size_per_thread[target] * lanes[target]:
                    changed = _move_factor(lanes, source, target)
                    yield offer('lane-direction', width, layout.order, threadsPerWarp=changed)


def _linear_wave_partitions(port, useful):
    if port.get('encoding_kind') != 'linear' or not port.get('physical'):
        return
    _, levels = ordered_physical_key(port['shape'], port['physical'])
    for axis in useful:
        # Exchange proved coordinate bits. This also works when the
        # distribute-and-replicate pattern is not a rectangular Blocked tile.
        for warp, owned in enumerate(levels[2]):
            if owned[axis]:
                continue
            for level in (0, 1):
                bit = next((i for i in reversed(range(len(levels[level]))) if levels[level][i][axis]), None)
                if bit is None:
                    continue
                moved = [list(rows) for rows in levels]
                moved[level][bit], moved[2][warp] = owned, levels[level][bit]
                yield linear_encoding(LinearSpec(*moved)), (axis, warp, level, bit)
            break


def _slice_publication(graph, store):
    for key, port in role_ports(store, 'store-value'):
        source = graph.definitions.get(port['value_id'])
        if source is None:
            continue
        owner = graph.port(*source)
        if owner.get('encoding_kind') != 'slice' or not owner.get('physical'):
            continue
        shape, levels = ordered_physical_key(owner['shape'], owner['physical'])
        if prod(shape) > (1 << len(levels[1])):
            continue
        fixed = (source[0],)
        if owner['encoding'] != port['encoding']:
            yield Proposal(((*key, owner['encoding']),), 'handoff', 'publish-natural-slice', fixed, True,
                           witness=(source, key))
        active = tuple(v for v in levels[1] if any(v))
        replicas = tuple(v for v in levels[1] if not any(v))
        if active and replicas and levels[1] != active + replicas:
            compact = linear_encoding(LinearSpec(levels[0], active + replicas, levels[2], levels[3]))
            yield Proposal(((*key, compact),), 'handoff', 'compact-slice-publication', fixed, True,
                           witness=(source, key))


def _layout_bits(port, *, transport=False, packing_boundary=False, publication=False):
    mapping = port.get('physical')
    if port.get('encoding_kind') not in ('linear', 'blocked') or not mapping:
        return
    shape, levels = ordered_physical_key(port['shape'], mapping)
    if prod(shape) <= 1 or any(any(row) for row in levels[3]):
        return
    # Low lane bits choose which neighboring lanes send a packet or reach an
    # LDS bank. Higher same-axis swaps do not introduce a new packet pattern.
    # For real transport also probe the boundary between active and replicated
    # wave slots, which can change who publishes a value.
    for level in ((0, 1, 2) if transport else (1,)):
        rows = levels[level]
        pairs = tuple(pairwise(rows))
        active = [i for i, (a, b) in enumerate(pairs) if a != b and any(a) and any(b)]
        boundary = next((i for i, (a, b) in enumerate(pairs) if bool(any(a)) != bool(any(b))), None)
        selected = []
        if active and level != 2:
            selected.append(active[0])
        if boundary is not None:
            selected.append(boundary)
        if level == 1 and len(active) > 1 and prod(shape) <= (1 << len(rows)):
            # Probe which packet groups share active lanes while keeping
            # the lowest lane bit and its contiguous pair unchanged.
            selected.append(active[1])
        for bit in selected:
            changed = list(levels)
            changed[level] = (*rows[:bit], rows[bit + 1], rows[bit], *rows[bit + 2:])
            yield linear_encoding(LinearSpec(*changed)), 'ordered-' + RESOURCES[level]
    if (transport or packing_boundary) and levels[0] and levels[1] and levels[0][-1] != levels[1][0]:
        changed = list(levels)
        changed[0] = (*levels[0][:-1], levels[1][0])
        changed[1] = (levels[0][-1], *levels[1][1:])
        yield linear_encoding(LinearSpec(*changed)), 'exchange-register'
    if publication:
        lanes = [i for i, row in enumerate(levels[1]) if any(row)]
        empty_waves = [i for i, row in enumerate(levels[2]) if not any(row)]
        if lanes and empty_waves:
            # Exchange disjoint live and replica bits. Even when all owners
            # cannot move, a two-bit transfer changes the publication group.
            available = min(len(lanes), len(empty_waves))
            joint = available if available == len(lanes) else min(available, 2)
            for count in dict.fromkeys((1, joint)):
                changed = [list(rows) for rows in levels]
                for lane, warp in zip(reversed(lanes[-count:]), empty_waves):
                    changed[1][lane], changed[2][warp] = changed[2][warp], changed[1][lane]
                yield linear_encoding(LinearSpec(*changed)), 'publication-waves'


def _address_index_sources(op, graph, *, include_mask=False, ordered=False):
    roles = ('address', 'offsets', 'mask') if include_mask else ('address', 'offsets')
    pending = deque((p['value_id'], tuple(range(len(p['shape']))))
                    for role in roles for _, p in role_ports(op, role))
    seen = set()
    while pending:
        value, axes = pending.popleft()
        if (value, axes) in seen:
            continue
        seen.add((value, axes))
        root = graph.definitions.get(value)
        if root is None:
            continue
        parent = graph.operations[root[0]]
        port = graph.port(*root)
        shape = tuple(port['shape'])
        if port.get('index_source'):
            yield root, axes if ordered else frozenset(axis for axis in axes if axis is not None)
            continue
        if parent['kind'] != 'transfer' or not parent.get('memory_effect_free', True):
            continue
        operands = [p for p in parent['operands'] if p.get('tensor')]
        name = parent['name']
        if name == 'tt.expand_dims':
            inserted = _axis(parent, shape)
            if inserted is not None and len(operands) == 1:
                pending.append((operands[0]['value_id'], axes[:inserted] + axes[inserted + 1:]))
        elif name == 'tt.trans':
            order = permutation_attribute(parent.get('attributes', {}).get('order'))
            if order is not None and sorted(order) == list(range(len(shape))) and len(operands) == 1:
                pending.append((operands[0]['value_id'], tuple(axes[order.index(i)] for i in range(len(shape)))))
        elif name == 'tt.reshape' and ordered and len(operands) == 1:
            # Only inserting/removing extent-one coordinates is unambiguous.
            extents = operands[0]['shape']
            nonunit = [axis for axis, extent in zip(axes, shape) if extent != 1]
            if [n for n in shape if n != 1] == [n for n in extents if n != 1]:
                active = iter(nonunit)
                pending.append((operands[0]['value_id'], tuple(next(active) if n != 1 else None for n in extents)))
        elif name == 'tt.broadcast' and len(operands) == 1 and len(operands[0]['shape']) == len(shape):
            projected = tuple(axis if extent > 1 else None for axis, extent in zip(axes, operands[0]['shape']))
            pending.append((operands[0]['value_id'], projected))
        elif name in ('tt.addptr', 'ttg.convert_layout', 'tt.fp_to_fp', 'tt.bitcast') or name.startswith('arith.'):
            pending.extend((p['value_id'], axes) for p in operands if tuple(p['shape']) == shape)


def _metadata_owners(port, metadata, axes):
    shape = metadata['shape']
    if len(shape) != len(axes) or not port.get('physical'):
        return
    active = [axis for axis, extent in zip(axes, shape) if extent > 1]
    if not active or None in active or len(set(active)) != len(active):
        return
    if any(port['shape'][axis] != extent for axis, extent in zip(axes, shape) if extent > 1):
        return
    _, levels = ordered_physical_key(port['shape'], port['physical'])
    projected = [tuple(tuple(row[axis] if extent > 1 else 0 for axis, extent in zip(axes, shape))
                       for row in rows) for rows in levels]
    yield linear_encoding(LinearSpec(*projected))
    if list(axes) == sorted(active) and len(active) < len(port['shape']):
        encoding = port['encoding']
        for dim in reversed(range(len(port['shape']))):
            if dim not in active:
                encoding = f'#ttg.slice<{{dim = {dim}, parent = {encoding}}}>'
        yield encoding


def _record_moves(op, port, indirect):
    layout = parse_blocked(port['encoding'])
    memory = op.get('memory_access', {})
    runs = memory.get('contiguity', ())
    constancy = memory.get('constancy', ())
    if not layout or len(runs) != len(port['shape']) or len(constancy) != len(runs):
        return
    if not indirect and not op.get('packing_ids') and not op.get('packing_fields'):
        return
    for record_axis in memory.get('varying_axes', ()):
        for field_axis, run in enumerate(runs):
            if field_axis == record_axis or run < 2:
                continue
            if indirect and not op.get('packing_ids') and not op.get('packing_fields'):
                if not any(record_axis in axes and field_axis not in axes for _, axes in indirect):
                    continue
            lanes = layout.threads_per_warp
            for source, target in ((record_axis, field_axis), (field_axis, record_axis)):
                if lanes[source] > 1 and port['shape'][target] > 1:
                    changed = _move_factor(lanes, source, target)
                    witness = (tuple(root for root, _ in indirect), record_axis, field_axis)
                    yield _change_fields(port['encoding'], threadsPerWarp=changed), 'record-subgroup', witness
                    old = layout.size_per_thread[field_axis]
                    grain = old * 2 if source == field_axis else old // 2
                    if 1 <= grain <= min(run, port['shape'][field_axis]):
                        sizes = _set_factor(layout.size_per_thread, field_axis, grain)
                        yield (_change_fields(port['encoding'], sizePerThread=sizes, threadsPerWarp=changed),
                               'record-subgroup-and-grain', witness)
            if op.get('packing_fields') and op['packing_fields'] <= run:
                grain = op['packing_fields']
                if grain > 1 and not grain & (grain - 1):
                    yield (_change_fields(port['encoding'], sizePerThread=_set_factor(layout.size_per_thread, field_axis, grain)),
                           'packed-field-owner', (record_axis, field_axis, grain))


def _projected_parents(shape, axis, output):
    """Lift a proved downstream ownership through Slice without changing its projection."""
    if axis is None or not output.get('physical') or output['shape'] != [*shape[:axis], *shape[axis+1:]]:
        return
    _, levels = ordered_physical_key(output['shape'], output['physical'])
    if any(any(row) for row in levels[3]):
        return
    for priority in ((1, 0), (2, 1, 0), (0,)):
        parent = [[list((*v[:axis], 0, *v[axis:])) for v in rows] for rows in levels]
        bits = iter(1 << n for n in range((shape[axis] - 1).bit_length()))
        for level in priority:
            for row in parent[level]:
                if not any(row):
                    row[axis] = next(bits, 0)
        for bit in bits:
            vector = [0] * len(shape)
            vector[axis] = bit
            parent[0].append(vector)
        encoding = linear_encoding(LinearSpec(*parent))
        yield f'#ttg.slice<{{dim = {axis}, parent = {encoding}}}>', priority


def _collective_moves(port, axis):
    layout = parse_blocked(port['encoding'])
    if axis is None or port['shape'][axis] < 2:
        return
    shape = port['shape']
    if not layout:
        # Slice/linear reductions can have spare lane or wave slots even
        # when there is no nominal Blocked S/T/W to edit.
        physical = port.get('physical')
        if not physical or port.get('encoding_kind') not in ('linear', 'blocked', 'slice'):
            return
        _, levels = ordered_physical_key(shape, physical)
        if any(any(row) for row in levels[3]):
            return
        for level, reason in ((0, 'collective-linear-register'), (1, 'collective-linear-lane')):
            a, b = levels[level:level + 2]
            for source, destination in ((a, b), (b, a)):
                owned = next((i for i, row in reversed(tuple(enumerate(source))) if row[axis]), None)
                spare = next((i for i, row in enumerate(destination)
                              if not any(row) or not row[axis]), None)
                if owned is None or spare is None:
                    continue
                source_rows, destination_rows = list(source), list(destination)
                source_rows[owned], destination_rows[spare] = destination[spare], source[owned]
                changed = list(levels)
                changed[level:level + 2] = ((source_rows, destination_rows) if source is a
                                            else (destination_rows, source_rows))
                yield linear_encoding(LinearSpec(*changed)), reason
        return
    natural = port['encoding']
    sizes, lanes, waves = layout.size_per_thread, layout.threads_per_warp, layout.warps_per_cta

    def groups(s, t, w):
        local = min(shape[axis], s[axis])
        lane = min(t[axis], (shape[axis] + local - 1) // local)
        span = s[axis] * t[axis]
        wave = min(w[axis], (shape[axis] + span - 1) // span)
        return local, lane, wave

    original = groups(sizes, lanes, waves)
    for grain in _grain_landmarks(sizes[axis], min(shape[axis], 2 * sizes[axis])):
        if 1 <= grain <= shape[axis]:
            changed = _set_factor(sizes, axis, grain)
            if groups(changed, lanes, waves) != original:
                yield _change_fields(natural, sizePerThread=changed), 'collective-register'
    for kept in range(len(shape)):
        if kept == axis or shape[kept] == 1:
            continue
        for source, target in ((axis, kept), (kept, axis)):
            if lanes[source] > 1:
                changed = _move_factor(lanes, source, target)
                if groups(sizes, changed, waves) != original:
                    yield _change_fields(natural, threadsPerWarp=changed), 'collective-lane'
            if waves[source] > 1:
                changed = _move_factor(waves, source, target)
                if groups(sizes, lanes, changed) != original:
                    yield _change_fields(natural, warpsPerCTA=changed), 'collective-wave'
        # Move one unit of work from lanes into registers, or the reverse,
        # while keeping the number of live groups on the surviving axis.
        for grain, source, target in ((sizes[kept] // 2, axis, kept),
                                      (2 * sizes[kept], kept, axis)):
            if not (1 <= grain <= shape[kept] and lanes[source] > 1):
                continue
            changed_sizes = _set_factor(sizes, kept, grain)
            changed_lanes = _move_factor(lanes, source, target)
            if groups(changed_sizes, changed_lanes, waves) != original:
                yield _change_fields(natural, sizePerThread=changed_sizes,
                                     threadsPerWarp=changed_lanes), 'collective-survivor'
        # At the coverage limit, exchange enough lane bits to reach the
        # smallest packet that keeps the existing per-wave survivor span.
        # This separates register pressure from the number of result groups.
        span = min(shape[kept], sizes[kept] * lanes[kept])
        for shift in range(2, min(sizes[kept].bit_length(), lanes[axis].bit_length())):
            grain = sizes[kept] >> shift
            changed_sizes = _set_factor(sizes, kept, grain)
            changed_lanes = list(lanes)
            changed_lanes[axis] >>= shift
            changed_lanes[kept] <<= shift
            if grain * (changed_lanes[kept] // 2) >= span:
                continue
            if groups(changed_sizes, changed_lanes, waves) != original:
                yield _change_fields(natural, sizePerThread=changed_sizes,
                                     threadsPerWarp=changed_lanes), 'collective-survivor-span'
            break


def natural_roots(catalog):
    for op in catalog['operations']:
        if op.get('layout_mutable'):
            continue  # Atomic ownership changes are always explicit protocols.
        for role in ('load-value', 'store-value', 'reduce-input', 'scan-input', 'mma-result'):
            for key, port in role_ports(op, role):
                if port.get('pointer_address_space') is None:
                    yield (*key, port['encoding'])
                if role in ('reduce-input', 'scan-input'):
                    break  # Native couples all tensor ports.


def _edge_proposals(graph, op):
    name = op['name']
    control = name in {'scf.for', 'scf.while'}
    if not control and not op.get('memory_effect_free', True):
        return
    cast = name in {'tt.fp_to_fp', 'arith.truncf', 'arith.extf', 'arith.trunci',
                    'arith.extui', 'arith.extsi', 'tt.bitcast'}
    for index, port in enumerate(op['results']):
        if not port.get('tensor'):
            continue
        key = op['id'], 'result', index
        peers = [user for user in graph.uses[port['value_id']]
                 if graph.port(*user).get('tensor')]
        if not peers:
            continue
        requested = {graph.port(*user)['encoding'] for user in peers}
        inputs = [p for p in op['operands'] if p.get('tensor')]
        crosses_layout = any(p['encoding'] != port['encoding'] for p in inputs)
        projection = name in {'tt.expand_dims', 'tt.broadcast', 'tt.trans', 'tt.reshape', 'tt.reduce'}
        real_boundary = bool(requested - {port['encoding']})
        if not (real_boundary or (crosses_layout and (cast or control or projection or
                                                     name == 'ttg.convert_layout'))):
            continue
        witness = (port['value_id'],)
        yield Proposal(((*key, port['encoding']),), 'handoff', 'producer-owner', witness=witness)
        for layout in sorted(requested - {port['encoding']}):
            compatible = tuple((*p, layout) for p in peers if graph.port(*p)['encoding'] == layout)
            if len(compatible) > 1 or len(requested) > 1:
                # A conversion on a branch is a port choice. A whole-op
                # barrier can freeze unrelated SCF fields on the same user.
                cuts = tuple(p for p in peers if graph.port(*p)['encoding'] != layout)
                yield Proposal(((*key, layout), *compatible), 'handoff', 'compatible-consumers',
                               preserve_ports=cuts, witness=witness)
        for user in peers:
            layout = graph.port(*user)['encoding']
            preserve = tuple(other[0] for other in peers if other[0] != user[0])
            if (name == 'ttg.convert_layout' and len(inputs) == 1 and
                    inputs[0].get('shape') == port.get('shape') and
                    inputs[0]['encoding'] != port['encoding'] and
                    any(peer == user for peer, _ in role_ports(graph.operations[user[0]], 'store-value'))):
                # Give the actual Store the pre-conversion owner. Freezing
                # other uses preserves independently chosen output layouts.
                yield Proposal(((*key, inputs[0]['encoding']), (*user, inputs[0]['encoding'])),
                               'handoff', 'publish-producer-layout', preserve, witness=witness)
            if layout != port['encoding']:
                yield Proposal(((*key, layout),), 'handoff', 'consumer-owner', preserve, witness=witness)
                yield Proposal(((*user, layout),), 'handoff', 'keep-consumer-boundary',
                               tuple(dict.fromkeys((op['id'], *preserve))), witness=witness)
            if cast and len(op['operands']) == 1 and op['operands'][0].get('shape') == port.get('shape'):
                producer = graph.definitions.get(op['operands'][0]['value_id'])
                incoming = op['operands'][0]['encoding']
                if producer and incoming != layout:
                    fixed = tuple(dict.fromkeys((producer[0], *(peer[0] for peer in peers))))
                    pin = op['id'], 'operand', 0
                    yield Proposal(((*pin, layout),), 'handoff', 'convert-before-cast', fixed, witness=witness)
                    yield Proposal(((*pin, incoming),), 'handoff', 'convert-after-cast', fixed, witness=witness)


def _wave_alignment(reference, moving):
    """Match wave ownership modulo the coordinates already covered in each wave."""
    if (reference.get('shape') != moving.get('shape') or
            any(p.get('encoding_kind') not in ('blocked', 'linear') or not p.get('physical')
                for p in (reference, moving))):
        return None
    shape, fixed = ordered_physical_key(reference['shape'], reference['physical'])
    _, changed = ordered_physical_key(shape, moving['physical'])
    if (not 1 < len(fixed[2]) == len(changed[2]) or
            any(any(row) for rows in (fixed[3], changed[3]) for row in rows)):
        return None

    def bits(row):
        mask, offset = 0, 0
        for coordinate, extent in zip(row, shape):
            mask |= coordinate << offset
            offset += (extent - 1).bit_length()
        return mask

    def remainder(mask, pivots):
        for bit in sorted(pivots, reverse=True):
            if mask & (1 << bit):
                mask ^= pivots[bit]
        return mask

    def span(levels):
        pivots = {}
        for row in (*levels[0], *levels[1]):
            value = remainder(bits(row), pivots)
            if value:
                pivots[value.bit_length() - 1] = value
        return pivots

    intra_wave = span(changed)
    fixed_span = span(fixed)
    if len(fixed_span) != len(intra_wave) or any(remainder(value, intra_wave) for value in fixed_span.values()):
        return None
    # Stable matching preserves the relative order of equivalent replica slots.
    destinations = defaultdict(deque)
    for row in changed[2]:
        destinations[remainder(bits(row), intra_wave)].append(row)
    warp = []
    for row in fixed[2]:
        matches = destinations.get(remainder(bits(row), intra_wave))
        if not matches:
            return None
        warp.append(matches.popleft())
    if tuple(warp) == changed[2]:
        return None
    return linear_encoding(LinearSpec(changed[0], changed[1], tuple(warp), changed[3]))


def _wave_local_transfers(graph, op):
    if op['name'] != 'ttg.convert_layout' or len(op['operands']) != 1 or len(op['results']) != 1:
        return
    source, target = op['operands'][0], op['results'][0]
    definition = graph.definitions.get(source['value_id'])
    uses = tuple(graph.uses[target['value_id']])
    if not definition or not uses:
        return
    key = op['id']
    witness = (source['value_id'], target['value_id'])
    outgoing = _wave_alignment(source, target)
    if outgoing:
        for use in uses:
            user = graph.operations[use[0]]
            port = graph.port(*use)
            if (user['kind'] not in ('soft-memory', 'transfer', 'reduction-input') or
                    port.get('encoding') != target.get('encoding')):
                continue
            fixed = tuple(dict.fromkeys((definition[0], *(other[0] for other in uses if other[0] != use[0]))))
            yield Proposal(((key, 'result', 0, outgoing), (*use, outgoing)),
                           'handoff', 'align-consumer-waves', fixed, True, witness=witness)
    incoming = _wave_alignment(target, source)
    if incoming and graph.operations[definition[0]]['kind'] in ('soft-memory', 'transfer'):
        fixed = tuple(dict.fromkeys(use[0] for use in uses))
        yield Proposal(((*definition, incoming), (key, 'operand', 0, incoming)),
                       'handoff', 'align-producer-waves', fixed, True, witness=witness)


def _atomic_protocol(op, graph, coordinates):
    key, value = _one_role(op, 'atomic-value')
    if not op.get('layout_mutable') or not value:
        return
    layout = parse_blocked(value['encoding'])
    if not layout:
        return
    terminals = set()
    for _, result in role_ports(op, 'atomic-result'):
        chart = coordinates.axes(result['value_id'])
        pending = deque((result['value_id'],))
        seen = set()
        while pending:
            current = pending.popleft()
            if current in seen:
                continue
            seen.add(current)
            for use in graph.uses[current]:
                user = graph.operations[use[0]]
                shared = user.get('semantic_roles', {}).get('shared-destination') or any(
                    port.get('pointer_address_space') == 3 for port in user['operands'])
                if shared and user.get('semantic_roles', {}).get('store-value'):
                    for sink, port in role_ports(user, 'store-value'):
                        if port['shape'] == value['shape'] and (
                                port['value_id'] == current or
                                chart and all(coordinates.known(axis) for axis in chart) and
                                coordinates.axes(port['value_id']) == chart):
                            terminals.add(sink)
                elif TensorDataflow.transferable(user) or user['name'] == 'tt.addptr':
                    pending.extend(port['value_id'] for port in user['results'] if port.get('tensor'))

    active = [axis for axis, extent in enumerate(value['shape']) if extent > 1]
    if not active:
        return
    axis = next(axis for axis in layout.order if axis in active)
    grain = layout.size_per_thread[axis]
    for width in (grain // 2, grain * 2):
        if not 1 <= width <= value['shape'][axis]:
            continue
        encoding = _change_fields(value['encoding'], sizePerThread=_set_factor(layout.size_per_thread, axis, width))
        if encoding:
            roots = ((*key, encoding), *((*sink, encoding) for sink in sorted(terminals)))
            yield Proposal(roots, 'record', 'shared-atomic-interface', isolate=True,
                           witness=(op['id'], *sorted(terminals)))


def _matrix_suppliers(graph, dot, *, joint):
    """Match the physical fragment only across edges that preserve coordinates."""
    for role in ('mma-lhs', 'mma-rhs'):
        for operand_key, operand in role_ports(dot, role):
            contract = operand.get('instruction_operand')
            if not contract or not operand.get('physical') or len(operand['shape']) != 2:
                continue
            k = 1 - contract['operand_index']
            _, fragment = ordered_physical_key(operand['shape'], operand['physical'])
            value = operand['value_id']
            while (source := graph.definitions.get(value)) is not None:
                op = graph.operations[source[0]]
                port = graph.port(*source)
                if op['name'] == 'tt.dot':
                    parent = parse_mfma(contract['parent_encoding'])
                    if parent and port.get('matrix_geometry'):
                        layout = _change_fields(port['encoding'], warpsPerCTA=parent.warps_per_cta)
                        if layout and layout != port['encoding']:
                            yield Proposal(((*source, layout),), 'matrix', 'dot-chain-partition',
                                           (dot['id'],), witness=(source, operand_key))
                    break
                if global_memory(op) or op['name'] == 'ttg.local_load':
                    if not port.get('physical') or port['shape'] != operand['shape']:
                        break
                    _, physical = ordered_physical_key(port['shape'], port['physical'])
                    targets = [(fragment, 'matrix-fragment-owner')]
                    low = [list(rows) for rows in physical]
                    # Move an observed low K bit into the consumer's register
                    # slot without changing the producer's other physical bits.
                    for slot, required in enumerate(fragment[0]):
                        if slot >= len(low[0]) or not required[k] or required[k] >= contract['k_width']:
                            continue
                        if low[0][slot] == required or required not in low[1]:
                            continue
                        lane = low[1].index(required)
                        low[1][lane], low[0][slot] = low[0][slot], required
                        targets.append((low, 'matrix-low-k-owner'))
                        break
                    for target, reason in targets:
                        if tuple(tuple(rows) for rows in target) == physical:
                            continue
                        encoding = linear_encoding(LinearSpec(*target))
                        root = (*source, encoding)
                        witness = (source, operand_key, contract['k_width'])
                        yield Proposal((root,), 'matrix', reason, (dot['id'],), True, witness=witness)
                        if joint:
                            yield Proposal((root, (*operand_key, operand['encoding'])), 'matrix',
                                           'fixed-fragment-and-supplier', isolate=True,
                                           contributors=('matrix',), witness=witness)
                    if joint and global_memory(op):
                        middle = packet_boundary(physical, fragment, k, contract['k_width'])
                        if middle and middle != port['encoding']:
                            yield Proposal(((*source, middle), (*operand_key, operand['encoding'])),
                                           'matrix', 'fixed-fragment-and-supplier', isolate=True,
                                           contributors=('matrix',),
                                           witness=(source, operand_key, 'packet-boundary', contract['k_width']))
                    break
                tensors = [p for p in op['operands'] if p.get('tensor')]
                if (op['name'] not in ('ttg.convert_layout', 'tt.fp_to_fp', 'arith.extf', 'arith.truncf',
                                       'arith.extui', 'arith.extsi', 'arith.trunci', 'tt.bitcast')
                        or len(tensors) != 1 or tensors[0]['shape'] != operand['shape']):
                    break
                value = tensors[0]['value_id']


def _matrix_proposals(graph, op, key, port, terminals, flow, shared_sources, *, scheduled, repartition):
    geometry = port.get('matrix_geometry')
    if not geometry or len(port['shape']) != 2:
        return
    waves = tuple(geometry['warps_per_cta'])
    spans = tuple(m * t for m, t in zip(geometry['instruction_shape'], geometry['tiles_per_warp']))
    useful = [axis for axis, extent in enumerate(port['shape']) if extent > 1]
    lineage = set(op.get('lineage_ids', ()))
    for placement in _wave_moves(waves, port['shape'], spans, useful) if not scheduled else ():
        roots = [(*key, _change_fields(port['encoding'], warpsPerCTA=placement))]
        for other in graph.operations.values():
            if other is op or not lineage.intersection(other.get('lineage_ids', ())):
                continue
            peer, p = _one_role(other, 'mma-result')
            if p and p.get('matrix_geometry') and p['matrix_geometry']['warps_per_cta'] == list(waves):
                roots.append((*peer, _change_fields(p['encoding'], warpsPerCTA=placement)))
        if all(root[3] for root in roots):
            yield Proposal(tuple(roots), 'matrix', 'matrix-parent', witness=tuple(sorted(lineage)))
            if terminals and not repartition:
                yield Proposal(tuple(roots), 'matrix', 'matrix-parent-fixed-endpoints', isolate=True,
                               witness=tuple(sorted(lineage)))
    for role in ('mma-lhs', 'mma-rhs') if scheduled else ():
        for _, operand in role_ports(op, role):
            loads = flow.producers(operand['value_id'], lambda load, side, index:
                                   any((load['id'], side, index) == k for k, _ in role_ports(load, 'load-value')))
            origins = []
            for ident in loads:
                load = graph.operations[ident]
                if load['name'] == 'ttg.local_load':
                    for descriptor in load['operands']:
                        src = shared_sources.get(descriptor['value_id'])
                        if src is not None:
                            origins.extend(flow.producers(src, lambda origin, side, index:
                                global_memory(origin) and any((origin['id'], side, index) == k
                                                              for k, _ in role_ports(origin, 'load-value'))))
                # Direct global producers already have the memory experiment.
                # Follow this branch only when the asynchronous/shared
                # interface introduces a second transport representation.
            for ident in dict.fromkeys(origins):
                load = graph.operations[ident]
                for source, p in role_ports(load, 'load-value'):
                    for encoding, detail, witness in _memory_moves(load, p):
                        if detail in ('thread-grain', 'thread-lane-trade') and encoding and encoding != p['encoding']:
                            yield Proposal(((*source, encoding),), 'matrix', role + '-' + detail,
                                           (op['id'],), True, witness=(op['id'], role, *witness))
    for terminal in terminals if not scheduled else ():
        store = graph.operations[terminal]
        for sink, p in role_ports(store, 'store-value'):
            if not repartition:
                yield Proposal(((*sink, p['encoding']),), 'matrix', 'matrix-store-owner',
                               (op['id'],), witness=(op['id'], terminal))
                for encoding, detail, witness in _memory_moves(store, p):
                    if detail in ('thread-grain', 'continuous-axis') and encoding and encoding != p['encoding']:
                        yield Proposal(((*sink, encoding),), 'matrix', 'matrix-store-' + detail,
                                       (op['id'],), True, witness=(op['id'], terminal, *witness))
            layout = parse_blocked(p['encoding'])
            if not layout or len(p['shape']) != 2 or min(p['shape']) < 2:
                continue
            # Balance the lane groups against the actual C tile, separately
            # from operand packing. A transposed store can benefit despite
            # having the same scalar instruction width.
            lanes = prod(layout.threads_per_warp)
            spans = tuple(s * w for s, w in zip(layout.size_per_thread, layout.warps_per_cta))
            def remaining(tile, span, threads):
                return (tile + span * threads - 1) // (span * threads)
            def imbalance(t):
                a, b = (remaining(tile, span, n) for tile, span, n in zip(p['shape'], spans, t))
                return a * b, abs(a - b), -t[layout.order[0]]
            balanced = min(((1 << i, lanes >> i) for i in range(lanes.bit_length())), key=imbalance)
            orders = (layout.order,) if repartition else (layout.order, tuple(reversed(layout.order)))
            for order in orders:
                encoding = _change_fields(p['encoding'], threadsPerWarp=balanced, order=order)
                if encoding != p['encoding']:
                    yield Proposal(((*sink, encoding),), 'matrix', 'matrix-store-balanced',
                                   (op['id'],), True, witness=(op['id'], terminal))


def proposals(catalog, graph, natural, enabled, *, wave_requests=(), deadline=None):
    if not enabled or any(op['name'] in {'tt.elementwise_inline_asm', 'gpu.thread_id',
                                         'gpu.lane_id', 'gpu.subgroup_id'} for op in catalog['operations']):
        return
    enabled = frozenset(enabled)
    allow_shear = False
    flow = TensorDataflow(graph)
    local = []
    if 'wave' in enabled:
        from .wave_layout import matches_wave_layout
        for row in wave_requests:
            if matches_wave_layout(catalog, graph, row):
                root = tuple(row['request'])
                for isolate in (False, True):
                    local.append(Proposal((root,), 'wave', row['reason'], isolate=isolate, matched_topology=True,
                                          witness=(row['role'], tuple(row['wave_tile']), row['original_warps'])))
    metadata_ports = set()
    ownership = catalog.get('source_ownership', {})
    terminals = ownership.get('matrix_terminals', {})
    stage = catalog.get('candidate_stage', {})
    scheduled = stage.get('snapshot') == 'interfaces'
    waves = stage.get('topology')
    repartition = (waves not in (1, catalog.get('heuristic_original_topology') or waves) and
                   not catalog.get('heuristic_dedicated_matrix'))
    matrix_stores = set(ownership.get('owned_stores', ())) if 'matrix' in enabled and not scheduled else set()
    matrix_inputs = set(ownership.get('owned_loads', ())) if terminals else set()
    shared_sources = {p['value_id']: op['operands'][0]['value_id'] for op in catalog['operations']
                      if op['name'] == 'ttg.local_alloc' and len(op['operands']) == 1 and op['operands'][0].get('tensor')
                      for p in op['results'] if p.get('memdesc')}

    def add(key, port, encoding, rule, reason, *, isolate=False, witness=()):
        if rule == 'memory':
            access = graph.operations[key[0]].get('memory_access', {})
            if not access.get('varying_axes') or any(len(access.get(f, ())) != len(port['shape']) for f in WIDTH_FACTS):
                return
        if encoding is not None and encoding != port['encoding']:
            local.append(Proposal(((*key, encoding),), rule, reason, isolate=isolate, witness=witness))

    for op in catalog['operations']:
        if deadline is not None:
            check_deadline(deadline)
        memory = global_memory(op)
        records = ()
        if memory and 'record' in enabled:
            records = tuple(_address_index_sources(op, graph))
            metadata_ports.update(root for root, _ in records)
            if op.get('semantic_roles', {}).get('mask'):
                metadata_ports.update(root for root, _ in _address_index_sources(op, graph, include_mask=True))
        collective_key, collective = _one_role(op, 'reduce-input' if op['name'] == 'tt.reduce' else 'scan-input')
        matrix_key, matrix = _one_role(op, 'mma-result')
        for key, port in data_ports(op) if memory and stage.get('representation') not in (
                'scalar-views', 'use-ownership') else ():
            if 'memory' in enabled and op['id'] not in matrix_stores:
                for encoding, reason, witness in _memory_moves(op, port):
                    if op['id'] not in matrix_inputs or reason in ('thread-grain', 'thread-lane-trade'):
                        add(key, port, encoding, 'memory', reason, isolate=True, witness=witness)
            if 'record' in enabled:
                for encoding, reason, witness in _record_moves(op, port, records):
                    add(key, port, encoding, 'record', reason, isolate=True, witness=witness)
            if 'record' in enabled and port.get('physical'):
                for root, axes in _address_index_sources(op, graph, include_mask=True, ordered=True):
                    metadata = graph.port(*root)
                    for encoding in _metadata_owners(port, metadata, axes):
                        add(root, metadata, encoding, 'record', 'metadata-axis-projection',
                            isolate=True, witness=(key, axes))
            if 'memory' in enabled:
                for encoding, witness in _address_breakpoints(op, port):
                    add(key, port, encoding, 'memory', 'constant-wave-address-span', isolate=True, witness=witness)
                for encoding, witness in _line_boundaries(op, port):
                    add(key, port, encoding, 'memory', 'contiguous-span-boundary', isolate=True, witness=witness)
                for encoding, witness in _linear_address_moves(op, port):
                    add(key, port, encoding, 'memory', 'low-address-owner', isolate=True, witness=witness)
            if 'memory' in enabled:
                access = op.get('memory_access', {})
                for axis in access.get('varying_axes', ()):
                    runs = access.get('contiguity', ())
                    if axis < len(runs):
                        width = min(runs[axis], access.get('instruction_limit', 1))
                        for encoding, witness in _group_bits(port, axis, width, allow_shear=allow_shear):
                            add(key, port, encoding, 'memory', 'address-group-slot', isolate=True, witness=witness)
        if collective and 'collective' in enabled:
            axis = _axis(op, collective['shape'])
            layout = parse_blocked(collective['encoding'])
            if layout and axis is not None:
                for lanes in _partition_breakpoints(layout.threads_per_warp, collective['shape'],
                                                   layout.size_per_thread, range(len(collective['shape']))):
                    add(collective_key, collective, _change_fields(collective['encoding'], threadsPerWarp=lanes),
                        'collective', 'collective-lane-span', witness=(axis, lanes))
        if collective and 'collective' in enabled and op['name'] in ('tt.scan', 'tt.reduce'):
            for encoding, reason in _collective_moves(collective, _axis(op, collective['shape'])):
                add(collective_key, collective, encoding, 'collective', reason)
        if 'collective' in enabled and op['name'] == 'tt.reduce':
            if (collective and not scheduled and {'memory', 'handoff'} <= enabled
                    and not ownership.get('matrix_roots')):
                yield from reduction_publication(graph, flow, op, _axis(op, collective['shape']))
            for result, output in role_ports(op, 'reduce-result'):
                for user in graph.uses.get(output['value_id'], ()):
                    desired = graph.port(*user)
                    for encoding, priority in _projected_parents(collective['shape'], _axis(op, collective['shape']),
                                                               desired) if collective else ():
                        add(result, output, encoding, 'collective', 'lift-surviving-ownership', isolate=True,
                            witness=(user, priority))
                    if desired.get('encoding_kind') == 'slice' and desired['shape'] == output['shape']:
                        add(result, output, desired['encoding'], 'collective', 'consumer-slice-parent',
                            isolate=True, witness=(user,))
        if memory and 'handoff' in enabled:
            local.extend(_slice_publication(graph, op))
        if 'handoff' in enabled:
            local.extend(_edge_proposals(graph, op))
            local.extend(_wave_local_transfers(graph, op))
        if 'record' in enabled and op.get('layout_mutable'):
            local.extend(_atomic_protocol(op, graph, graph.coordinates))
        if matrix and 'matrix' in enabled:
            local.extend(_matrix_suppliers(graph, op, joint=True))
            local.extend(_matrix_proposals(graph, op, matrix_key, matrix, terminals.get(op['id'], ()), flow,
                                           shared_sources, scheduled=scheduled, repartition=repartition))
        if ('handoff' in enabled and op['name'] in ('tt.trans', 'ttg.convert_layout', 'ttg.local_load')
                and (not scheduled or op.get('semantic_roles', {}).get('shared-source'))):
            for i, port in enumerate(op['results']):
                if not port.get('tensor') or not graph.uses.get(port['value_id']):
                    continue
                # Keep physical basis exploration at transport boundaries, not
                # at each bookkeeping conversion duplicated in the same path.
                if op['name'] == 'ttg.convert_layout' and not any(
                        graph.operations[use[0]]['kind'] in ('soft-memory', 'coupled-compute',
                                                              'reduction-input', 'constrained-collective')
                        for use in graph.uses[port['value_id']]):
                    continue
                for encoding, reason in _layout_bits(port, transport=True):
                    add((op['id'], 'result', i), port, encoding, 'handoff', reason, isolate=True)
        wave_ports = data_ports(op) if memory else ()
        if collective and 'collective' not in enabled:
            wave_ports += ((collective_key, collective),)
        if matrix and 'matrix' not in enabled:
            wave_ports += ((matrix_key, matrix),)
        for key, port in wave_ports:
            if 'wave' in enabled:
                axes = op.get('memory_access', {}).get('varying_axes', ()) if memory else range(len(port['shape']))
                for encoding, witness in _linear_wave_partitions(port, axes):
                    add(key, port, encoding, 'wave', 'linear-wave-partition', witness=witness)
                blocked = parse_blocked(port['encoding'])
                geometry = port.get('matrix_geometry')
                if blocked:
                    spans = tuple(s * t for s, t in zip(blocked.size_per_thread, blocked.threads_per_warp))
                    partition = blocked.warps_per_cta
                elif geometry:
                    spans = tuple(m * t for m, t in zip(geometry['instruction_shape'], geometry['tiles_per_warp']))
                    partition = tuple(geometry['warps_per_cta'])
                else:
                    partition, spans = (), ()
                axes = (op.get('memory_access', {}).get('varying_axes', ()) if memory else range(len(spans))) if spans else ()
                useful = [axis for axis in axes if port['shape'][axis] > 1]
                for moved in _partition_breakpoints(partition, port['shape'], spans, useful):
                    add(key, port, _change_fields(port['encoding'], warpsPerCTA=moved), 'wave',
                        'wave-coverage-boundary', witness=(tuple(spans), moved))
                for moved in _wave_moves(partition, port['shape'], spans, useful):
                    add(key, port, _change_fields(port['encoding'], warpsPerCTA=moved), 'wave', 'wave-placement')
            if 'memory' in enabled and memory and stage.get('representation') != 'use-ownership':
                if scheduled or op['id'] in matrix_stores or op['id'] in matrix_inputs:
                    continue
                publication = key[1] == 'operand' and bool(op.get('semantic_roles', {}).get('store-value'))
                for encoding, reason in _layout_bits(port, publication=publication,
                        packing_boundary=stage.get('representation') == 'scalar-views'):
                    add(key, port, encoding, 'memory', reason, isolate=True)
    if 'record' in enabled:
        for record in coordinate_requests(catalog, natural, coordinates=graph.coordinates,
                                          metadata_ports=metadata_ports):
            local.append(Proposal((tuple(record['request']),), 'record', 'coordinate-projection',
                                  witness=tuple(record['coordinate_source'])))
    local.extend(interface_probes(graph, enabled, scheduled, catalog=catalog))
    yield from local
    if {'memory', 'wave'} <= enabled:
        yield from _compensated_tiles(graph, local)
    if 'handoff' in enabled or {'wave', 'memory'} <= enabled:
        for action in _joint_proposals(graph, local, flow, deadline):
            if action.rule in enabled:
                yield action
    if not scheduled and {'handoff', 'memory', 'wave'} <= enabled:
        yield from cohort_probes(graph, flow, collective='collective' in enabled)
    if scheduled and {'matrix', 'wave', 'shared'} <= enabled:
        yield from matrix_strips(graph, flow)


def _compensated_tiles(graph, local):
    """Join W and S only at a real, common port with compensating axis spans."""
    by_port = defaultdict(lambda: defaultdict(list))
    for proposal in local:
        if len(proposal.roots) != 1 or proposal.rule not in ('wave', 'memory'):
            continue
        root, = proposal.roots
        layout = parse_blocked(root[3])
        if layout:
            kind = 'partition' if proposal.rule == 'wave' else 'packing'
            by_port[root[:3]][kind].append(layout)
    for key, groups in by_port.items():
        natural = parse_blocked(graph.port(*key)['encoding'])
        if not natural:
            continue
        # Index by the *exact* ratio carried by the moving wave factor;
        # avoid a product of packing and partition variants on this port.
        partitions = defaultdict(set)
        for partition in groups['partition']:
            for axis, (old, new) in enumerate(zip(natural.warps_per_cta, partition.warps_per_cta)):
                if old != new:
                    divisor = gcd(old, new)
                    partitions[axis, old // divisor, new // divisor].add(partition.warps_per_cta)
        for packing in groups['packing']:
            for axis, old in enumerate(natural.size_per_thread):
                new = packing.size_per_thread[axis]
                if old == new:
                    continue
                divisor = gcd(old, new)
                for waves in sorted(partitions.get((axis, new // divisor, old // divisor), ())):
                    if natural.threads_per_warp[axis] != packing.threads_per_warp[axis]:
                        continue
                    encoding = _change_fields(graph.port(*key)['encoding'], sizePerThread=packing.size_per_thread,
                        threadsPerWarp=packing.threads_per_warp, order=packing.order, warpsPerCTA=waves)
                    yield Proposal(((*key, encoding),), 'memory', 'compensated-tile-span', isolate=True,
                                   contributors=('wave', 'memory'), witness=(axis, old, new, waves))


def _joint_proposals(graph, proposals, flow, deadline):
    """One step over direct payload endpoints; no joins of heuristic descendants."""
    by_port = defaultdict(dict)
    for proposal in proposals:
        if len(proposal.roots) != 1:
            continue
        root, = proposal.roots
        if proposal.rule in ('wave', 'memory', 'record'):
            by_port[root[:3]].setdefault((proposal.rule, root[3]), proposal)
    coordinates = graph.coordinates
    sources = defaultdict(list)
    cohorts = defaultdict(set)
    for port, variants in by_port.items():
        if port[1] == 'result' and global_memory(graph.operations[port[0]]):
            sources[port[0]].append((port, variants))
    for port, variants in by_port.items():
        if deadline is not None:
            check_deadline(deadline)
        # Partition and packing each change a disjoint part of the same Blocked encoding.
        waves = [p for (rule, _), p in variants.items() if rule == 'wave']
        natural = parse_blocked(graph.port(*port)['encoding'])
        packing = []
        if natural is not None:
            for (rule, _), p in variants.items():
                if rule == 'memory' and p.reason == 'thread-grain':
                    facts = dict(p.witness)
                    grain = natural.size_per_thread[facts['axis']]
                    if facts['thread_grain'] in (grain // 2, grain * 2):
                        packing.append(p)
        for p in waves:
            layout = parse_blocked(p.roots[0][3])
            if not layout:
                continue
            for q in packing:
                merged = _change_fields(q.roots[0][3], warpsPerCTA=layout.warps_per_cta)
                if merged:
                    yield Proposal(((*port, merged),), 'wave', 'wave-and-grain', isolate=True,
                                   contributors=('wave', 'memory'), witness=port)
        if port[1] != 'operand' or not global_memory(graph.operations[port[0]]):
            continue
        target = graph.port(*port)
        producer_ids = flow.producers(target['value_id'], lambda op, side, index: op['id'] in sources)
        by_encoding = defaultdict(list)
        for (other_rule, encoding), q in variants.items():
            by_encoding[encoding].append((other_rule, q))
        for producer in producer_ids:
            for source, previous in sources[producer]:
                origin = graph.port(*source)
                if origin.get('shape') != target.get('shape') or origin.get('element_type') != target.get('element_type'):
                    continue
                left, right = coordinates.axes(origin['value_id']), coordinates.axes(target['value_id'])
                if origin['value_id'] != target['value_id'] and (left != right or not left or
                        not any(coordinates.known(axis) for axis in left)):
                    continue
                for (rule, encoding), p in previous.items():
                    matching = by_encoding.get(encoding, ())
                    if not matching:
                        continue
                    _, q = matching[0]
                    preserve = tuple(sorted(set(p.preserve + q.preserve) - {producer, port[0]}))
                    contributors = tuple(dict.fromkeys((rule, *(name for name, _ in matching))))
                    yield Proposal((p.roots[0], q.roots[0]), 'handoff', 'producer-consumer',
                                   preserve, True, contributors, (origin['value_id'], target['value_id']))
                    if (not preserve and len(target['shape']) == 1 and
                            origin.get('encoding') == target.get('encoding')):
                        group = (encoding, tuple(target['shape']), target.get('element_type'), target['encoding'])
                        cohorts[group].add((source, port))

    # A fan-in followed by a fan-out may require *all* payloads to agree.
    # Pairwise edits leave the other paths cutting back to the old layout.
    # Require a complete set of proven paths, never fill in a missing edge.
    for (encoding, *_), edges in cohorts.items():
        reads = sorted({a for a, _ in edges})
        writes = sorted({b for _, b in edges})
        if len(edges) != len(reads) * len(writes):
            continue
        reason = 'coherent-payload'
        if len(edges) <= len(reads) + len(writes):
            # A single output cannot form a dense bipartite graph. Its
            # independent readers may still feed one pointwise epilogue.
            # Only group a proven fan-in in the separate scalar-sum view.
            if (len(reads) < 2 or len(writes) != 1 or
                    graph.catalog.get('structural_mode') != 'scalar-views'):
                continue
            yield from merged_readers(graph, reads, writes[0], encoding)
            reason = 'terminal-fan-in'
        pins = tuple((*key, encoding) for key in (*reads, *writes))
        yield Proposal(pins, 'handoff', reason, isolate=True,
                       witness=(len(reads), len(writes)))
