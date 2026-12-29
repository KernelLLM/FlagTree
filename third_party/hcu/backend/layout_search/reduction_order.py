"""Preserve the grouping of floating sums whose rounding affects many values.

The HCU reducer folds registers in order before exchanging lane partials.
Redistributing other axes can improve memory ownership without changing
that arithmetic tree. A subplan still needs normal inference, whole-kernel
materialization, the anchor audit and numerical validation.
"""
from collections import defaultdict
from dataclasses import replace

from .coordinates import integer_attribute
from .layout_encodings import BlockedSpec, SliceSpec, blocked_encoding, parse_blocked, slice_encoding
from .operator_dependencies import access_ports
from .propagation import GraphIndex
from .structural_graph import TensorDataflow


def storage_aliases(graph, sources):
    """Keep the union of possible aliases for a shared source."""
    storage = {tensor.name: tensor.storage for tensor in graph.tensors}
    result = defaultdict(set)
    for call in graph.calls:
        seen = defaultdict(list)
        for arg in call.arguments:
            owner = storage.get(arg.tensor)
            if owner and owner != '*':
                seen[owner].append(arg.index)
        for group in seen.values():
            if len(group) > 1:
                result[sources[call.id].id].add(tuple(sorted(group)))
    return {key: sorted(groups) for key, groups in result.items()}


def forwarded_arguments(graph, sources):
    """Which ABI slots may carry partial results into a later call?

    Names can change across views. Use the actual execution order and union
    the requirements of all occurrences of the same specialisation.
    """
    storage = {t.name: t.storage for t in graph.tensors}
    calls = {c.id: c for c in graph.calls}
    later = set()
    forwarded = defaultdict(set)
    for name in reversed(graph.schedule):
        if name not in calls:
            continue
        bindings = [(a.index, storage.get(a.tensor)) for a in calls[name].arguments]
        for index, owner in bindings:
            if owner in later:
                forwarded[sources[name].id].add(index)
        later.update(owner for _, owner in bindings if owner and owner != '*')
    return {key: sorted(indices) for key, indices in forwarded.items()}


def _sums(catalog):
    bodies = defaultdict(list)
    for op in catalog['operations']:
        bodies[op.get('parent_id')].append(op['name'])
    for op in catalog['operations']:
        if (op['name'] == 'tt.reduce' and len(op['operands']) == 1
                and bodies[op['id']] == ['arith.addf', 'tt.reduce.return']):
            port = op['operands'][0]
            yield op, (tuple(port['shape']), integer_attribute(op['attributes']['axis']), port['element_type'])


def _feedback(catalog, aliases):
    """A store updates state if its value depends on a read from that storage."""
    reads = set()
    for index, role, _, port in access_ports(catalog):
        if role == 'load-value':
            reads.add(index)
        else:
            inputs = reads.intersection(port.get('source_roots', ()))
            if index in inputs or any(index in group and inputs.intersection(group) for group in aliases):
                return True
    return False


def _sensitive_sums(catalog, aliases, forwarded):
    sums = dict((op['id'], key) for op, key in _sums(catalog))
    if not sums:
        return {}
    if _feedback(catalog, aliases):
        return sums
    # A sum published by a loop and reduced again can amplify the rounding
    # error of every iteration. Trace actual carried fields, not loop arity.
    graph = GraphIndex(catalog)
    loops = {oid for oid, op in graph.operations.items() if op['name'] == 'scf.for'}
    flow = TensorDataflow(graph)
    sensitive = {}
    # Two more ways to amplify a low bit: publishing a loop result into
    # another launch, and broadcasting a reduced statistic back across
    # its input tile before rounding the output to a narrower float.
    for index, role, _, port in access_ports(catalog):
        if role != 'store-value':
            continue
        narrow = port.get('element_type') in ('f16', 'bf16')
        if not narrow and index not in forwarded:
            continue
        for oid in flow.producers(port.get('value_id'), lambda op, *_: op['id'] in sums):
            shape, _, dtype = sums[oid]
            if ((index in forwarded and graph.operations[oid].get('parent_id') in loops) or
                    (narrow and dtype == 'f32' and tuple(port['shape']) == shape)):
                sensitive[oid] = sums[oid]
    if not loops or len(sums) < 2:
        return sensitive
    for oid, key in sums.items():
        consumer = graph.operations[oid]
        source = consumer['operands'][0]['value_id']
        for producer in flow.producers(source, lambda op, *_: op['id'] in sums):
            loop = graph.operations[producer].get('parent_id')
            if loop in loops and loop != consumer.get('parent_id'):
                sensitive[producer] = sums[producer]
                sensitive[oid] = key
    return sensitive


def _retarget(layout, axis, waves):
    """Keep the complete within-wave order, distribute only independent rows."""
    if not layout or layout.extra_fields or layout.warps_per_cta[axis] != 1:
        return None
    rank = len(layout.order)
    if rank == 1:
        if waves == 1:
            return blocked_encoding(layout)
        # A scalar has no independent output axis. Each wave must see
        # the *whole* input in the same register and lane order.
        parent = BlockedSpec((1, layout.size_per_thread[0]), (1, 64), (waves, 1), (1, 0))
        return slice_encoding(SliceSpec(0, parent))
    if rank == 2:
        split = (waves, 1) if axis == 1 else (1, waves)
        return blocked_encoding(replace(layout, warps_per_cta=split))
    return None


def _register_view(op, definitions):
    """A reorderable full reduction can relabel registers for free.

    ViewOpToLLVM unpacks and repacks in the very same register order.
    For a same-shape scalar fold the physical order entering that view
    therefore determines which logical elements are accumulated together.
    """
    operand = op['operands'][0]
    if len(operand['shape']) != 1:
        return None
    view = definitions.get(operand.get('value_id'))
    if (view and view['name'] == 'tt.reshape' and 'allow_reorder' in view.get('attributes', {})
            and view['operands'][0].get('shape') == operand['shape']):
        return view
    return None


def _definitions(catalog):
    return {v['value_id']: op for op in catalog['operations'] for v in op['results'] if v.get('value_id')}


def reference_requests(compiler, catalog, aliases, forwarded=()):
    """Use only unambiguous reference groups recovered from the same public JIT."""
    required = _sensitive_sums(catalog, aliases, forwarded)
    if not required:
        return []
    from .artifacts import read_verified_variant
    import json

    directory = compiler.source.parent / 'official'
    if not (directory / 'manifest.json').is_file():
        return []
    reference = read_verified_variant(directory)
    if reference.metadata['layout_search_source_sha256'] != compiler.source_identity:
        return []
    mod = compiler.ir.parse_mlir_module(str(directory / 'final.ttgir'), compiler.context)
    mod.context = compiler.context
    originals = json.loads(compiler.hcu.layout.facts(mod))
    layouts = defaultdict(set)
    before = _definitions(originals)
    for op, key in _sums(originals):
        view = _register_view(op, before)
        layouts[key].add((view or op)['operands'][0]['encoding'])
    current = _definitions(catalog)
    operations = {op['id']: op for op in catalog['operations']}
    result = []
    for oid, key in required.items():
        if len(layouts[key]) != 1:
            continue
        target = _retarget(parse_blocked(next(iter(layouts[key]))), key[1], catalog['num_warps'])
        if target:
            view = _register_view(operations[oid], current)
            if view:
                result.append((view['id'], 'operand', 0, target))
            result.append((oid, 'operand', 0, target))
    return result


def same_row_fold(shape, axis, before, after):
    """A register permutation on the surviving axis can leave each sum intact.

    Require exactly one full packet per lane along the reduction dimension.
    Then neither the local operand order nor the low lane IDs participating
    in the shuffle tree can depend on the mapping of independent rows.
    """
    if len(shape) != 2 or axis not in (0, 1):
        return False
    a, b = parse_blocked(before), parse_blocked(after)
    if not a or not b or a.extra_fields or b.extra_fields or a.order != (axis, 1 - axis):
        return False
    if (replace(a, size_per_thread=b.size_per_thread) != b or
            a.size_per_thread[axis] != b.size_per_thread[axis] or
            a.warps_per_cta[axis] != 1 or a.size_per_thread[axis] * a.threads_per_warp[axis] != shape[axis]):
        return False
    row = 1 - axis
    return all(shape[row] % (layout.size_per_thread[row] * layout.threads_per_warp[row]
                             * layout.warps_per_cta[row]) == 0 for layout in (a, b))


def state_row_owners(catalog):
    """Vary whole-row ownership of a read/modify/write tile in one CTA."""
    from .proposal import Proposal

    if catalog.get('structural_mode') != 'identity' or catalog.get('wave_size') != 64:
        return
    order = {tuple(pin[:3]): pin[3] for pin in catalog.get('reduction_order_pins', ())}
    if not order:
        return
    sums = defaultdict(list)
    for op, (shape, axis, _) in _sums(catalog):
        key = (op['id'], 'operand', 0)
        if key in order and len(shape) == 2:
            sums[shape, axis, order[key]].append(key)
    ports = tuple(access_ports(catalog))
    for (shape, axis, reference), reducers in sums.items():
        if len(reducers) < 2 or not same_row_fold(shape, axis, reference, reference):
            continue
        sources = {a for a, role, _, p in ports if role == 'load-value' and tuple(p['shape']) == shape}
        state = {a for a, role, _, p in ports if role == 'store-value' and a in sources and tuple(p['shape']) == shape}
        if not state:
            continue
        endpoints = [k for a, _, k, p in ports if a in state and tuple(p['shape']) == shape]
        layout = parse_blocked(reference)
        row = 1 - axis
        max_rows = shape[row] // (layout.threads_per_warp[row] * layout.warps_per_cta[row])
        group = 1
        while group <= max_rows:
            sizes = list(layout.size_per_thread)
            sizes[row] = group
            proposed = blocked_encoding(replace(layout, size_per_thread=tuple(sizes)))
            group *= 2
            if proposed == reference or not same_row_fold(shape, axis, reference, proposed):
                continue
            roots = tuple((*key, proposed) for key in (*reducers, *endpoints))
            compact = tuple((*k, p['encoding']) for _, kind, k, p in ports
                            if kind == 'load-value' and tuple(p['shape']) == (shape[axis],))
            for context in dict.fromkeys(((), compact)):
                yield Proposal(roots + context, 'collective', 'state-row-owners', isolate=True,
                               contributors=('memory',), witness=(axis, reference, proposed))


def ordered_frontier(graph, specification, requested):
    """Keep an actual independent-row move, preserving all other pins."""
    if not requested:
        return ()
    assignments = {op['id']: op for op in specification['operations']}
    pending = []
    for pin in requested:
        operation, side, index, target = pin
        op = graph.operations[operation]
        if op['name'] == 'tt.reduce' and side == 'operand':
            shape = op['operands'][index]['shape']
            axis = integer_attribute(op['attributes']['axis'])
            actual = assignments[operation]['operands'][index]
            if actual != target and same_row_fold(shape, axis, target, actual):
                continue
        pending.append(pin)
    return tuple(pending)
