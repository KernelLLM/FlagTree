"""Directed experiments at real handoffs, with one changed decision per control."""
from collections import defaultdict
from dataclasses import replace

from .proposal import Proposal, data_ports, global_memory, role_ports
from .layout_encodings import LinearSpec, blocked_encoding, linear_encoding, parse_blocked
from .physical_layout import ordered_physical_key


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


def interface_probes(graph, enabled, late, *, catalog=None):
    from .structural_search import AllocationIndex
    segments = defaultdict(dict)
    index = AllocationIndex(catalog or graph.catalog) if late and 'matrix' in enabled else None
    for op in graph.operations.values():
        if 'handoff' in enabled and not late:
            yield from _narrow_handoffs(graph, op)
        if index and op['name'] in ('ttg.local_alloc', 'ttg.local_store'):
            yield from _writer_moves(op, index.packing_readers(op['id']), graph)
        if late or not global_memory(op):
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
