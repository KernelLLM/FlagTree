"""Directed experiments at real handoffs, with one changed decision per control."""
from collections import defaultdict
from dataclasses import replace

from .proposal import Proposal, data_ports, global_memory, role_ports
from .layout_encodings import BlockedSpec, LinearSpec, blocked_encoding, linear_encoding, parse_blocked
from .physical_layout import ordered_physical_key


def _vector_width(access, axis):
    """Width witnessed by the same varying axis, including the predicate."""
    fields = ('contiguity', 'alignment_elements', 'mask_run')
    if axis not in access.get('varying_axes', ()) or any(len(access.get(k, ())) != 2 for k in fields):
        return 0
    return min(access.get('instruction_limit', 1), *(access[k][axis] for k in fields))


def _fragment_store(fragment, store, access):
    """Keep the MMAC wave's exact coordinates and pack only within that wave."""
    shape = fragment.get('shape', ())
    layout = parse_blocked(store.get('encoding'))
    if (not layout or len(layout.order) != 2 or len(shape) != 2 or shape != store.get('shape')
            or not fragment.get('physical') or not store.get('physical')):
        return None
    _, (register, lane, wave, block) = ordered_physical_key(shape, fragment['physical'])
    _, current = ordered_physical_key(shape, store['physical'])
    if (not wave or wave == current[2] or len(wave) != len(current[2]) or len(lane) != 6
            or block or current[3] or any(n & (n - 1) for n in shape)):
        return None
    # The fragment must be a permutation of independent coordinate bits.
    # A zero, XOR basis or shared accumulator requires a different proof.
    bits = [tuple((1 << i) if dim == axis else 0 for dim in range(2))
            for axis in layout.order for i in range((shape[axis] - 1).bit_length())]
    physical = register + lane + wave
    if len(bits) != len(physical) or set(bits) != set(physical):
        return None
    fast = layout.order[0]
    width = _vector_width(access, fast)
    inside = [row for row in bits if row not in wave]
    packet = 0
    while (packet < len(register) and 2 << packet <= width and inside[packet][fast] == 1 << packet):
        packet += 1
    if not packet:
        return None
    end = packet + len(lane)
    registers = tuple(inside[:packet] + inside[end:])
    return linear_encoding(LinearSpec(registers, tuple(inside[packet:end]), wave, block))


def _matrix_publication(graph, convert):
    if len(convert['operands']) != 1 or len(convert['results']) != 1:
        return
    fragment, output = convert['operands'][0], convert['results'][0]
    if not fragment.get('matrix_geometry') or not output.get('tensor'):
        return
    source = graph.definitions.get(fragment.get('value_id'))
    if not source or graph.operations[source[0]]['name'] != 'tt.dot':
        return
    uses = graph.uses.get(output['value_id'], ())
    if len(uses) != 1:
        return
    sink, = uses
    store = graph.operations[sink[0]]
    if not global_memory(store) or not any(key == sink for key, _ in role_ports(store, 'store-value')):
        return
    encoding = _fragment_store(fragment, graph.port(*sink), store.get('memory_access', {}))
    if encoding:
        roots = ((convert['id'], 'result', 0, encoding), (*sink, encoding))
        yield Proposal(roots, 'matrix', 'wave-local-store', (source[0],), True, witness=(source, sink))


def _row_parents(tile, axis, grain, span, lanes, waves):
    """Vary surviving-row ownership without growing a vector/lane grid."""
    kept = 1 - axis
    row_lanes = lanes // span
    rows = tile['shape'][kept] // (waves * row_lanes)

    def factors(inner, outer):
        return (inner, outer) if axis == 0 else (outer, inner)

    # Assign consecutive surviving rows to a thread instead of spreading
    # them over successive repetitions of the entire CTA. The inner packet
    # and the number of elements per thread stay fixed.
    parent = BlockedSpec(factors(grain, rows), factors(span, row_lanes),
                         factors(1, waves), (axis, kept))
    yield blocked_encoding(parent), 'wave-local-publication'

    # Keep the native register and wave bases, moving only the row bits
    # to the low lanes. The slice can then publish adjacent results from
    # adjacent lanes without a cross-wave redistribution.
    if not tile.get('physical'):
        return
    _, (reg, lane, wave, block) = ordered_physical_key(tile['shape'], tile['physical'])
    row_bits = tuple(bit for bit in lane if bit[kept] and not bit[axis])
    column_bits = tuple(bit for bit in lane if bit[axis] and not bit[kept])
    if (not row_bits or not column_bits or len(row_bits) + len(column_bits) != len(lane)
            or row_bits + column_bits == lane or any(bit[axis] for bit in wave) or block):
        return
    yield linear_encoding(LinearSpec(reg, row_bits + column_bits, wave, block)), 'row-first-publication'


def reduction_publication(graph, flow, op, axis):
    """Use a common parent for a full payload and its reduced output."""
    inputs = tuple(role_ports(op, 'reduce-input'))
    results = tuple(role_ports(op, 'reduce-result'))
    if len(inputs) != 1 or len(results) != 1 or axis not in (0, 1):
        return
    (key, tile), (_, output) = inputs[0], results[0]
    shape = tile['shape']
    kept = 1 - axis
    layout = parse_blocked(tile.get('encoding'))
    if (len(shape) != 2 or min(shape) < 2 or any(n & (n - 1) for n in shape)
            or tuple(output['shape']) != (shape[kept],) or not layout or layout.extra_fields):
        return

    def payload(node, side, index):
        return global_memory(node) and any(k == (node['id'], side, index) for k, _ in data_ports(node))

    sources = flow.producers(tile['value_id'], payload)
    sinks = flow.consumers(output['value_id'], payload)
    reads, writes, projected = [], [], []
    for ident in (*sources, *sinks):
        for port, value in data_ports(graph.operations[ident]):
            if value['shape'] == shape:
                (reads if port[1] == 'result' else writes).append(port)
            elif value['shape'] == output['shape'] and port[1] == 'operand':
                projected.append(port)
    if not reads or not writes or not projected:
        return
    # Keep both sides of the reduction on one wave. A wider packing
    # must be supported by every bulk endpoint, including narrowing stores.
    waves = graph.catalog['num_warps']
    lanes = graph.catalog.get('wave_size', 64)
    bulk = (*reads, *writes)
    width = min(_vector_width(graph.operations[p[0]].get('memory_access', {}), axis) for p in bulk)
    if width < 2 or waves > shape[kept]:
        return
    grain = 1 << (min(width, shape[axis]).bit_length() - 1)
    while grain > 1 and shape[axis] // grain * shape[kept] < waves * lanes:
        grain //= 2
    span = min(lanes, shape[axis] // grain)
    if grain < 2 or span * shape[kept] < waves * lanes:
        return

    terminals = []
    for pin in projected:
        definition = graph.definitions.get(graph.port(*pin)['value_id'])
        if definition and graph.operations[definition[0]]['name'] == 'ttg.convert_layout':
            terminals.append(definition)
        terminals.append(pin)
    for parent, reason in _row_parents(tile, axis, grain, span, lanes, waves):
        child = f'#ttg.slice<{{dim = {axis}, parent = {parent}}}>'
        pins = [(*pin, parent) for pin in (key, *bulk)]
        pins.extend((*pin, child) for pin in terminals)
        yield Proposal(tuple(dict.fromkeys(pins)), 'collective', reason, isolate=True,
                       contributors=('memory', 'handoff'), witness=(axis, *projected))


def _owner_exchange(port, axis):
    """Keep the covered set and resource sizes. Change the low address bit's owner."""
    if not port.get('physical') or port.get('encoding_kind') not in ('linear', 'blocked'):
        return None
    _, (reg, lane, wave, block) = ordered_physical_key(port['shape'], port['physical'])
    if any(map(any, block)):
        return None
    r, l = list(reg), list(lane)
    for src, dest in ((r, l), (l, r)):
        low = next((i for i, row in enumerate(src) if row[axis] == 1 and sum(row) == 1), None)
        other = next((i for i, row in enumerate(dest) if any(row) and not row[axis]), None)
        if low is not None and other is not None:
            src[low], dest[other] = dest[other], src[low]
            return linear_encoding(LinearSpec(tuple(r), tuple(l), wave, block))
    return None


def _narrow_handoffs(graph, op):
    """Solve a shared parent against actual terminal needs after a cast/convert."""
    if op['name'] not in ('tt.reduce', 'tt.load', 'hcug.buffer_load', 'ttg.convert_layout'):
        return
    for index, port in enumerate(op['results']):
        if not port.get('tensor'):
            continue
        value = port['value_id']
        branches = graph.uses.get(value, ())
        demands = defaultdict(list)
        for name, _, _ in branches:
            user = graph.operations[name]
            if user['name'] not in ('ttg.convert_layout', 'tt.fp_to_fp', 'arith.truncf', 'arith.trunci'):
                continue
            if len(user['results']) != 1 or len(user['operands']) != 1:
                continue
            result = user['results'][0]
            if not result.get('tensor') or result.get('shape') != port.get('shape'):
                continue
            for sink in graph.uses.get(result['value_id'], ()):
                store = graph.operations[sink[0]]
                if not global_memory(store):
                    continue
                for key, dest in role_ports(store, 'store-value'):
                    if key == sink and dest['encoding'] != port['encoding']:
                        demands[dest['encoding']].append((name, sink))
        for layout, consumers in demands.items():
            if len(branches) < 2 and len(consumers) < 2:
                continue
            touched = {name for name, _ in consumers}
            fixed = tuple(sorted({b[0] for b in branches} - touched))
            endpoints = tuple((*sink, layout) for _, sink in sorted(set(consumers)))
            # One target jointly satisfies compatible stores. Keep the rest on
            # their own side of the conversion, including unmodelled users.
            parent = (op['id'], 'result', index, layout)
            yield Proposal((parent, *endpoints), 'handoff', 'joint-consumer-owner', fixed, True, witness=(value,))
            before = tuple((name, 'operand', 0, port['encoding']) for name in sorted(touched))
            yield Proposal((*before, *endpoints), 'handoff', 'deferred-publication',
                           (*fixed, op['id']), True, witness=(value,))


def _compensated(b, k, width, shape, alignment):
    other = 1 - k
    sizes, lanes = list(b.size_per_thread), list(b.threads_per_warp)
    low, high = sorted((sizes[k], width))
    if not low or high % low or len(shape) != 2 or len(alignment) != 2:
        return
    ratio = high // low
    if ratio <= 1 or ratio & (ratio - 1):
        return
    grow, shrink = (k, other) if sizes[k] < width else (other, k)
    if sizes[shrink] % ratio or lanes[grow] % ratio:
        return
    sizes[grow] *= ratio
    sizes[shrink] //= ratio
    lanes[grow] //= ratio
    lanes[shrink] *= ratio
    if any(n < s or n % s for n, s in zip(shape, sizes)) or alignment[grow] % sizes[grow] or alignment[grow] < sizes[grow]:
        return
    return replace(b, size_per_thread=tuple(sizes), threads_per_warp=tuple(lanes))


def _writer_moves(op, readers, graph=None):
    if not readers:
        return
    contracts = {r['encoding'] for _, r in readers}
    if len(contracts) != 1:
        return
    reader = readers[0][1]
    contract = reader.get('instruction_operand')
    if not contract or contract.get('operand_index') not in (0, 1):
        return
    if any(p.get('instruction_operand') != contract or p.get('shape') != reader.get('shape') for _, p in readers):
        return
    k = 1 - contract['operand_index']
    width = contract.get('k_width', 0)
    for i, src in enumerate(op['operands']):
        b = parse_blocked(src.get('encoding'))
        if not b or len(b.order) != 2 or src.get('shape') != reader.get('shape') or width < 1:
            continue
        sizes, lanes = list(b.size_per_thread), list(b.threads_per_warp)
        if sizes[k] == width:
            continue
        fixed = {name for name, _ in readers}
        alignment = op.get('memory_access', {}).get('alignment_elements', ())
        if graph:
            for _, p in readers:
                fixed.update(name for name, _, _ in graph.uses.get(p.get('value_id'), ())
                             if graph.operations[name]['kind'] == 'coupled-compute')
            producer = graph.producer(src['value_id'])
            if producer and not alignment:
                alignment = graph.operations[producer[0]].get('memory_access', {}).get('alignment_elements', ())
        fixed = tuple(sorted(fixed))
        compensated = _compensated(b, k, width, src['shape'], alignment)
        if compensated:
            yield Proposal(((op['id'], 'operand', i, blocked_encoding(compensated)),), 'matrix',
                           'compensated-reader-packing', fixed, True, witness=(k, width, tuple(alignment)))
        a, z = (k, 1 - k) if sizes[k] < width else (1 - k, k)
        if lanes[a] < 2 or (sizes[k] > width and sizes[k] < 2):
            continue
        lanes[a] //= 2
        lanes[z] *= 2
        sizes[k] = sizes[k] * 2 if sizes[k] < width else sizes[k] // 2
        if sizes[k] > src['shape'][k]:
            continue
        changed = replace(b, size_per_thread=tuple(sizes), threads_per_warp=tuple(lanes))
        yield Proposal(((op['id'], 'operand', i, blocked_encoding(changed)),), 'matrix',
                       'reader-driven-packing', fixed, True,
                       witness=(k, width))


def interface_probes(graph, enabled, scheduled, *, catalog=None):
    from .structural_search import AllocationIndex
    segments = defaultdict(dict)
    index = AllocationIndex(catalog or graph.catalog) if scheduled and 'matrix' in enabled else None
    for op in graph.operations.values():
        if not scheduled and 'matrix' in enabled and op['name'] == 'ttg.convert_layout':
            yield from _matrix_publication(graph, op)
        if 'handoff' in enabled and not scheduled:
            yield from _narrow_handoffs(graph, op)
        if index and op['name'] in ('ttg.local_alloc', 'ttg.local_store'):
            yield from _writer_moves(op, index.packing_readers(op['id']), graph)
        if scheduled or not global_memory(op):
            continue
        access = op.get('memory_access', {})
        for key, port in data_ports(op):
            layout = parse_blocked(port.get('encoding'))
            if not layout:
                continue
            axis = layout.order[0]
            runs = access.get('mask_run', ())
            if (not 0 <= axis < len(runs) or axis not in access.get('varying_axes', ())
                    or len(port['shape']) != len(layout.order)):
                continue
            if any(len(access.get(field, ())) != len(port['shape']) for field in ('alignment_elements', 'contiguity')):
                continue
            if 'memory' in enabled and runs[axis] > 1:
                encoding = _owner_exchange(port, axis)
                if encoding:
                    yield Proposal(((*key, encoding),), 'memory', 'low-bit-owner', isolate=True, witness=(axis,))
            argument = access.get('argument_index')
            if ('memory' not in enabled or key[1] != 'result' or argument is None
                    or len(layout.order) < 2 or runs[axis] <= 0):
                continue
            # Compare segments of the same ABI load with distinct mask runs.
            facts = (access.get('alignment_elements', ()), access.get('contiguity', ()))
            if any(len(v) <= axis for v in facts):
                continue
            width = min(runs[axis], access.get('instruction_limit', 1), *(v[axis] for v in facts))
            if width < 1:
                continue
            group = (argument, tuple(port['shape']), port.get('element_type'), layout, tuple(port.get('source_roots', ())))
            segments[group].setdefault(width, key)
    for (arg, shape, _, layout, _), sites in segments.items():
        if len(sites) < 2:
            continue
        tail, bulk = min(sites), max(sites)
        axis = layout.order[0]
        if not tail < layout.size_per_thread[axis] <= bulk:
            continue
        sizes = list(layout.size_per_thread)
        sizes[axis] = 1 << (tail.bit_length() - 1)
        target = blocked_encoding(replace(layout, size_per_thread=tuple(sizes)))
        left, right = (*sites[bulk], target), (*sites[tail], target)
        for roots, role in (((left,), 'main'), ((right,), 'tail'), ((left, right), 'both')):
            yield Proposal(roots, 'memory', 'segment-' + role, isolate=True, witness=(arg, axis, bulk, tail))
