"""Joint ownership probes for a complete, directed value corridor.

Only propose the roots. As for a single pin, the native closure must prove
their local relations, the propagator must solve conflicts along actual SSA
edges and the final module must independently pass verification.
"""
from collections import defaultdict
from math import prod

from .coordinates import integer_attribute
from .loop_variants import INDICES, ORDERS
from .layout_encodings import (BlockedSpec, LinearSpec, SliceSpec, blocked_encoding, is_power_of_two,
                               linear_encoding, parse_blocked, parse_linear, parse_slice)
from .physical_layout import ordered_physical_key
from .proposal import Proposal, data_ports, global_memory, role_ports
from .structural_graph import has_role
from .trial_geometry import data_regions


def _packet(access, axis):
    fields = ('alignment_elements', 'contiguity', 'mask_run')
    if axis not in access.get('varying_axes', ()) or not all(len(access.get(k, ())) > axis for k in fields):
        return 1
    return min(access.get('instruction_limit', 1), *(access[k][axis] for k in fields))


def _blocked(size, threads, waves, order):
    return blocked_encoding(BlockedSpec(tuple(size), tuple(threads), tuple(waves), tuple(order)))


def _slice(parent, dim):
    return f'#ttg.slice<{{dim = {dim}, parent = {parent}}}>'


def _packet_layouts(shape, order, width, waves, reduction, line):
    """Distribute disjoint packets, reserving independent outputs for waves first."""
    fast = order[0]
    sizes = [1] * len(shape)
    sizes[fast] = width
    remaining = [n // s for n, s in zip(shape, sizes)]

    def distribute(count, axes):
        factors = [1] * len(shape)
        for axis in axes:
            factors[axis] = min(remaining[axis], count)
            remaining[axis] //= factors[axis]
            count //= factors[axis]
        return factors

    # With no reduction, leave the contiguous axis available for lane coalescing.
    # Otherwise exhaust the surviving coordinates before splitting any sum.
    last = fast if reduction is None else reduction
    wave_order = [d for d in reversed(order) if d != last] + [last]
    warps = distribute(waves, wave_order)
    lanes = distribute(64, order)
    yield _blocked(sizes, lanes, warps, order), 'coordinated-packet'

    # Blocked repeats a CTA tile. Instead assign consecutive rounds to
    # one wave or to the lanes serving one contiguous VMEM line.
    if any(w > 1 and r > 1 for w, r in zip(warps, remaining)):
        yield _local_rounds(order, sizes, lanes, remaining, warps, lanes[fast]), 'wave-local-rounds'
    if not line or width * lanes[fast] <= line:
        return
    group = line // width
    if remaining[fast] > 1:
        yield _local_rounds(order, sizes, lanes, remaining, warps, group), 'line-local-rounds'
    if warps[fast] > 1:
        # Successive lines can go to different waves. A short final run
        # then activates several waves before filling any one of them.
        yield _local_rounds(order, sizes, lanes, remaining, warps, group, stripe=True), 'striped-lines'

    # Give whole line groups to independent results. Trade upper lane
    # bits for register rounds on surviving axes, never for replicas or
    # extra reduction participants. The wave partition stays fixed.
    grouped = lanes.copy()
    for axis in order[1:]:
        if axis == reduction:
            continue
        factor = min(remaining[axis], grouped[fast] // group)
        grouped[fast] //= factor
        grouped[axis] *= factor
    if grouped != lanes:
        yield _blocked(sizes, grouped, warps, order), 'independent-lines'


def _local_rounds(order, sizes, lanes, repeats, waves, adjacent, *, stripe=False):
    """Give the bits just above a contiguous lane group to rounds or waves."""
    strides = [1] * len(order)

    def bases(factors):
        rows = []
        for axis in order:
            for _ in range(factors[axis].bit_length() - 1):
                row = [0] * len(order)
                row[axis] = strides[axis]
                rows.append(tuple(row))
                strides[axis] *= 2
        return tuple(rows)

    inner, outer = list(lanes), [1] * len(order)
    fast = order[0]
    inner[fast], outer[fast] = adjacent, lanes[fast] // adjacent
    register = bases(sizes)
    lane = bases(inner)
    if stripe:
        warp = bases(waves)
        lane += bases(outer)
        register += bases(repeats)
    else:
        register += bases(repeats)
        lane += bases(outer)
        warp = bases(waves)
    return linear_encoding(LinearSpec(register, lane, warp, ()))


def _projected_stores(graph, flow, reductions, shape):
    """Find stores of the surviving coordinates on actual reduction paths."""
    def store(op, side, index):
        return global_memory(op) and has_role(op, 'store-value', side, index)

    pins = {}
    for (oid, _, _), axis in reductions:
        projected = shape[:axis] + shape[axis + 1:]
        for _, result in role_ports(graph.operations[oid], 'reduce-result'):
            if not projected or tuple(result['shape']) != projected or not result.get('value_id'):
                continue
            component = flow.coordinate_component(result['value_id'])
            for target in flow.consumers(result['value_id'], store):
                for key, port in role_ports(graph.operations[target], 'store-value'):
                    value = port.get('value_id')
                    if not value or tuple(port['shape']) != projected or flow.coordinate_component(value) != component:
                        continue
                    source = graph.definitions.get(value)
                    if source and graph.operations[source[0]]['name'] == 'ttg.convert_layout':
                        pins[source] = None
                    pins[key] = None
    return tuple(pins)


def _packet_cohort(graph, flow, ports, reductions, waves):
    """One width decision for all accesses to the same logical coordinates."""
    if not any(key[1] == 'result' for key, _ in ports):
        return
    if not reductions and not any(key[1] == 'operand' for key, _ in ports):
        return
    shape = tuple(ports[0][1]['shape'])
    if not shape or not is_power_of_two(waves) or not all(map(is_power_of_two, shape)):
        return
    axes = {axis for _, axis in reductions}
    if len(axes) > 1 or any(axis is None or not 0 <= axis < len(shape) for axis in axes):
        return
    reduction = next(iter(axes), None)
    order = None
    bits = [p.get('element_bits') for _, p in ports]
    if not all(is_power_of_two(n) and 8 <= n <= 128 for n in bits):
        return
    # A 64-byte group must cover a line even at the narrowest endpoint.
    line = 512 // min(bits)
    limit = prod(shape) // (waves * 64)
    if not limit:
        return
    for key, port in ports:
        layout = parse_blocked(port['encoding'])
        access = graph.operations[key[0]].get('memory_access', {})
        runs = access.get('contiguity', ())
        if (tuple(port['shape']) != shape or not layout or layout.extra_fields or len(layout.order) != len(shape)
                or len(runs) != len(shape) or max(runs) <= 1 or runs.count(max(runs)) != 1):
            return
        fast = runs.index(max(runs))
        if order is None:
            order = (fast, *(d for d in layout.order if d != fast))
        if fast != order[0] or fast not in access.get('varying_axes', ()):
            return
        if runs[fast] < line:
            line = 0
        limit = min(limit, shape[fast], 128 // port['element_bits'], _packet(access, fast))

    # Step through instruction widths, never through independent per-port choices.
    # Smaller packets can expose more independent rounds or more lanes per sum.
    pins = [key for key, _ in ports] + [key for key, _ in reductions]
    projected = _projected_stores(graph, flow, reductions, shape)
    rule = 'collective' if reductions else 'memory'
    # Stop at a register word, or the largest supported subword packet.
    for shift in range(limit.bit_length()):
        width = 1 << shift
        if width * max(bits) < 32 and 2 * width <= limit:
            continue
        for encoding, reason in _packet_layouts(shape, order, width, waves, reduction, line):
            roots = tuple((*key, encoding) for key in pins)
            witness = (order[0], width, reduction)
            if any(graph.port(*key)['encoding'] != encoding for key in pins):
                yield Proposal(roots, rule, reason, isolate=True, contributors=('memory', 'handoff', 'wave'),
                               witness=witness)

            # A wave-local sum can publish directly from its parent. Move
            # all reachable stores together, without a choice per consumer.
            parent = parse_blocked(encoding) if projected else None
            if not parent or parent.warps_per_cta[reduction] != 1:
                continue
            child = _slice(encoding, reduction)
            if any(graph.port(*key)['encoding'] != child for key in projected):
                publication = tuple((*key, child) for key in projected)
                yield Proposal(roots + publication, rule, 'packet-publication', isolate=True,
                               contributors=('memory', 'handoff', 'wave'), witness=witness)


def _coordinated_packets(graph, flow, nodes, waves):
    groups = defaultdict(list)
    reductions = defaultdict(list)
    for op in nodes:
        if global_memory(op):
            for key, port in data_ports(op):
                if port.get('value_id'):
                    groups[flow.coordinate_component(port['value_id'])].append((key, port))
        elif op['name'] == 'tt.reduce':
            # Native inference couples all operands of a variadic reduction.
            for key, port in role_ports(op, 'reduce-input'):
                axis = integer_attribute(op.get('attributes', {}).get('axis'))
                if port.get('value_id'):
                    reductions[flow.coordinate_component(port['value_id'])].append((key, axis))
                break
    for component, ports in groups.items():
        yield from _packet_cohort(graph, flow, ports, reductions[component], waves)


def _project(graph, flow, reduction, waves):
    """Coordinate a 2D reduction with its broadcasts and expansion back to rows."""
    inputs = tuple(role_ports(reduction, 'reduce-input'))
    outputs = tuple(role_ports(reduction, 'reduce-result'))
    axis = integer_attribute(reduction.get('attributes', {}).get('axis'))
    if len(inputs) != 1 or len(outputs) != 1 or axis not in (0, 1):
        return
    (key, tile), (_, result) = inputs[0], outputs[0]
    shape = tuple(tile['shape'])
    layout = parse_blocked(tile['encoding'])
    if not layout or layout.extra_fields or len(shape) != 2 or not all(map(is_power_of_two, shape)):
        return
    kept = 1 - axis
    length, rows = shape[axis], shape[kept]
    if length < 64 or rows <= 1 or tuple(result['shape']) != (rows,):
        return

    def payload(op, side, index):
        return global_memory(op) and any(k == (op['id'], side, index) for k, _ in data_ports(op))

    reads = flow.producers(tile['value_id'], payload)
    stores = flow.consumers(result['value_id'], payload)
    full, vectors, narrow, expanded = [], [], [], []
    for oid in (*reads, *stores):
        op = graph.operations[oid]
        for pin, port in data_ports(op):
            domain = tuple(port['shape'])
            if domain == shape:
                full.append(pin)
            elif domain == (length,) and oid in reads and length != rows:
                vectors.append(pin)
            elif domain == (rows,) and oid in stores:
                narrow.append(pin)
            elif len(domain) == 2 and domain[axis] == 1 and domain[kept] == rows and oid in stores:
                expanded.append(pin)
    if not any(p[1] == 'result' for p in full) or not (narrow or expanded):
        return

    def width(pins, d):
        return min(_packet(graph.operations[p[0]].get('memory_access', {}), d) for p in pins)

    def pair(inner, outer):
        return (inner, outer) if axis == 0 else (outer, inner)

    # A thread can accumulate independent adjacent outputs when the whole
    # reduction lives in one wave. Do not split a reduction to manufacture
    # extra output parallelism. The only loads considered are on its path.
    if waves < rows and rows % waves == 0 and (expanded or vectors):
        grain = min(length // 64, width(full, axis))
        if is_power_of_two(grain):
            order = layout.order
            parent = _blocked(pair(grain, rows // waves), pair(64, 1), pair(1, waves), order)
            roots = [(*pin, parent) for pin in (key, *full, *expanded)]
            roots.extend((*p, _slice(parent, kept)) for p in vectors)
            # Compare a native writer with the projection of this parent.
            if narrow:
                roots.extend((*p, _slice(parent, axis)) for p in narrow)
            yield Proposal(tuple(roots), 'collective', 'row-packet',
                           contributors=('memory', 'handoff'), witness=(axis, grain, rows // waves))

    # A projected strip can run the reduction down registers instead
    # of assigning every remaining row bit to a lane. Keep one or two
    # 16-lane groups on the contiguous survivor, and vary the low row
    # bit when the same CTA would otherwise repeat that row load.
    if (narrow and not vectors and not expanded and layout.order[0] == kept
            and 8 <= prod(shape) // (waves * 64) <= 32):
        limit = width(full, kept)
        for group in (64, 32, 16):
            packet = rows // group
            row_lanes = 64 // group
            if (rows % group or not 1 <= packet <= limit or
                    row_lanes * waves > 16 or length < 2 * row_lanes * waves):
                continue
            rg = 1 if group == 64 else 2
            parent = _blocked(pair(rg, packet), pair(row_lanes, group), pair(waves, 1), layout.order)
            roots = [(*pin, parent) for pin in (key, *full)]
            roots.extend((*p, _slice(parent, axis)) for p in narrow)
            yield Proposal(tuple(roots), 'collective', 'projected-strip',
                           contributors=('memory', 'handoff'), witness=(axis, packet, rg))

    # Pack an independent reduction vector using its own proven alignment.
    # Its payload load and the final projected store normally compete for
    # priority in opposite directions. Lock them before either walk starts.
    if vectors and narrow and layout.order[0] == axis and rows <= waves <= 2*rows:
        grain = width(vectors, 0)
        if not is_power_of_two(grain) or grain <= 1:
            return
        unshared = _blocked((grain,), (64,), (waves,), (0,))
        parent = tile['encoding']
        roots = [(*key, parent), *((*p, unshared) for p in vectors)]
        roots.extend((*p, _slice(parent, axis)) for p in narrow)
        yield Proposal(tuple(roots), 'collective', 'vector-packet',
                       contributors=('memory', 'handoff'), witness=(axis, grain))


def _couple_state(graph, flow, reductions, waves):
    """Keep a full vector reduction in one wave alongside a recurrent tile."""
    groups = {}
    for op in reductions:
        ports = tuple(role_ports(op, 'reduce-input'))
        if len(ports) != 1:
            return
        key, val = ports[0]
        groups.setdefault(tuple(val['shape']), []).append((key, val, op))
    if len(groups) != 2:
        return
    short, full = sorted(groups, key=len)
    if len(short) != 1 or len(full) != 2 or not all(map(is_power_of_two, full)):
        return
    length, = short
    if length <= 64 or full.count(length) != 1:
        return
    axis = full.index(length)
    if len(groups[full]) < 2 or any(integer_attribute(op.get('attributes', {}).get('axis')) != axis
                                    for _, _, op in groups[full]):
        return
    layouts = {p['encoding'] for _, p, _ in groups[full]}
    if len(layouts) != 1:
        return
    parent, = layouts
    layout = parse_blocked(parent)
    if not layout or layout.extra_fields or layout.warps_per_cta[axis] != 1:
        return

    def load(op, side, index):
        return global_memory(op) and any(k == (op['id'], side, index) for k, _ in role_ports(op, 'load-value'))

    def store(op, side, index):
        return global_memory(op) and any(k == (op['id'], side, index) for k, _ in role_ports(op, 'store-value'))

    vector = _blocked((length // 64,), (64,), (waves,), (0,))
    roots = [(*key, parent) for key, _, _ in groups[full]]
    roots.extend((*key, vector) for key, _, _ in groups[short])
    readers = {oid for _, p, _ in groups[short] for oid in flow.producers(p['value_id'], load)}
    owners = [(*k, vector) for oid in sorted(readers)
              for k, p in role_ports(graph.operations[oid], 'load-value') if tuple(p['shape']) == short]
    writers = {oid for _, _, op in groups[full] for _, p in role_ports(op, 'reduce-result')
               for oid in flow.consumers(p['value_id'], store)}
    sinks = [(*k, _slice(parent, axis)) for oid in sorted(writers)
             for k, p in role_ports(graph.operations[oid], 'store-value') if tuple(p['shape']) == (full[1-axis],)]
    if owners and sinks:
        for extra in (owners, sinks, owners + sinks):
            yield Proposal(tuple(roots + extra), 'collective', 'vector-residency',
                           contributors=('handoff', 'memory'), witness=(axis, length, len(owners), len(sinks)))


def _shared_tile(graph, flow, reductions, waves):
    """One memory packet and one surviving-row assignment for all uses of a tile."""
    groups = {}
    for op in reductions:
        site = tuple(role_ports(op, 'reduce-input'))
        dim = integer_attribute(op.get('attributes', {}).get('axis'))
        if len(site) != 1 or dim not in (0, 1):
            continue
        pin, port = site[0]
        shape = tuple(port['shape'])
        if (len(shape) != 2 or not all(map(is_power_of_two, shape)) or shape[1-dim] < 2 or
                prod(shape) < 64 * waves):
            continue

        def shared(op, side, index):
            return global_memory(op) and any(
                k == (op['id'], side, index) and tuple(p['shape']) == shape
                for k, p in role_ports(op, 'load-value'))

        for read in flow.producers(port['value_id'], shared):
            groups.setdefault((read, shape, dim), []).append(pin)
    for (read, shape, dim), pins in groups.items():
        if len(pins) < 2:
            continue
        op = graph.operations[read]
        ports = tuple(role_ports(op, 'load-value'))
        if len(ports) != 1:
            continue
        load, payload = ports[0]
        access = op.get('memory_access') or {}
        width = _packet(access, dim)

        def factors(r, kept):
            return (r, kept) if dim == 0 else (kept, r)

        if width <= 1:
            # The contiguous dimension survives. Share a group of
            # adjacent outputs across lanes while keeping every sum
            # local to its wave. An independently addressed writeback
            # can optionally retain its own memory packet.
            width = _packet(access, 1-dim)
            if width <= 1 or not is_power_of_two(width) or shape[dim] <= 64:
                continue
            sinks = flow.consumers(payload['value_id'], lambda node, *_:
                global_memory(node) and any(tuple(p['shape']) == shape
                                            for _, p in role_ports(node, 'store-value')))
            if not sinks:
                continue
            for size in (width // 2, width):
                per_wave = shape[1-dim] // (waves * size)
                if (not 2 <= per_wave <= 64 or per_wave * waves * size != shape[1-dim]
                        or shape[dim] % (64 // per_wave)):
                    continue
                parent = _blocked(factors(1, size), factors(64//per_wave, per_wave),
                                  factors(1, waves), (1-dim, dim))
                requests = tuple((*p, parent) for p in (load, *pins))
                for fixed in ((), tuple(sinks)):
                    yield Proposal(requests, 'collective', 'surviving-packets', preserve=fixed,
                                   contributors=('memory', 'wave'), witness=(dim, size, per_wave, len(pins)))
            continue
        if shape[1-dim] < 64 or not is_power_of_two(width):
            continue
        for size in (width, width // 2):
            # Two register rounds interleave the same memory stream with
            # the independent sums. No wave-level partial-sum exchange.
            length = shape[dim]
            span = length // (2*size)
            if not 1 <= span <= 64 or span * 2 * size != length or (64 // span) * waves > shape[1-dim]:
                continue

            enc = _blocked(factors(size, 1), factors(span, 64//span),
                           factors(1, waves), (dim, 1-dim))
            roots = tuple((*p, enc) for p in (load, *pins))
            yield Proposal(roots, 'collective', 'shared-reduction-tile',
                           contributors=('memory', 'wave'), witness=(dim, size, span, len(pins)))


def _flattened_reduction(graph, flow, reduction, waves):
    """Coordinate a linear stream and its logical rows on both sides of a reduction.

    The request is applicable at a reshape boundary with an actual full
    payload path and a reduced publication. The native reshape relation
    and physical survival checks remain authoritative for each endpoint.
    """
    inputs, results = tuple(role_ports(reduction, 'reduce-input')), tuple(role_ports(reduction, 'reduce-result'))
    if len(inputs) != 1 or len(results) != 1 or integer_attribute(reduction.get('attributes', {}).get('axis')) != 1:
        return
    (root, tile), (_, out) = inputs[0], results[0]
    shape = tuple(tile['shape'])
    if len(shape) != 2 or not all(map(is_power_of_two, shape)) or tuple(out['shape']) != shape[:1]:
        return
    rows, length = shape
    n = rows * length
    if rows < waves or rows <= 1 or length < 64 or not 4 <= n // (64 * waves) <= 16:
        return
    producer = graph.definitions.get(tile['value_id'])
    if not producer:
        return
    node = graph.operations[producer[0]]
    if (node['name'] != 'tt.reshape' or len(node['operands']) != 1 or
            tuple(node['operands'][0].get('shape', ())) != (n,)):
        return

    def payload(op, side, index):
        return global_memory(op) and any(key == (op['id'], side, index) for key, _ in data_ports(op))

    loads = [key for oid in flow.producers(tile['value_id'], payload)
             for key, port in role_ports(graph.operations[oid], 'load-value') if tuple(port['shape']) == (n,)]
    stores = [(key, tuple(port['shape'])) for oid in flow.consumers(out['value_id'], payload)
              for key, port in role_ports(graph.operations[oid], 'store-value')]
    full = [key for key, extent in stores if extent == (n,)]
    projected = [key for key, extent in stores if extent == (rows,)]
    if not loads or not full or not projected:
        return
    access = [graph.operations[p[0]].get('memory_access') or {} for p in (*loads, *full)]
    width = min(n // (64*waves), max(_packet(a, 0) for a in access))
    # One natural packet, one subgroup width and a scalar gather control.
    for grain in dict.fromkeys((width, length // 64, 1)):
        if not is_power_of_two(grain) or grain > width or length % grain:
            continue
        span = min(64, length // grain)
        if span * grain < length and waves > 1:
            continue
        linear = _blocked((grain,), (64,), (waves,), (0,))
        parent = _blocked((1, grain), (64//span, span), (waves, 1), (1, 0))
        requests = [(*root, parent)]
        requests.extend((*p, linear) for p in (*loads, *full))
        requests.extend((*p, _slice(parent, 1)) for p in projected)
        yield Proposal(tuple(requests), 'collective', 'flattened-reduction',
                       contributors=('memory', 'handoff'), witness=(length, grain, span))


def _strip_bases(seed, shape, *, reduction):
    """Retain a memory segment, move its ownership between physical levels."""
    _, (reg, lane, warp, block) = ordered_physical_key(shape, seed['physical'])
    if len(lane) != 6 or block or any(not any(row) for row in (*reg, *lane, *warp)):
        return
    # One high bit per participating coordinate. Preserve short aligned
    # register packets when the register bits merely number adjacent words.
    candidates = {}
    for i, bit in enumerate(warp):
        axis = tuple(j for j, v in enumerate(bit) if v)
        candidates.setdefault(('warp', axis), i)
    for i, bit in enumerate(reg):
        axis = tuple(j for j, v in enumerate(bit) if v)
        if any(x >= 64 for x in bit) or len(shape) == 1 and not warp or (
                len(shape) == 2 and not any(any(row[j] for j in axis) for row in lane)):
            candidates['register', axis] = i
    # A wide packet still covers at least 128 bytes with eight lanes.
    wide = len(shape) == 2 and max(lane[0]) * seed.get('element_bits', 0) >= 128
    for low in range(3 if wide else 4, 6):
        swaps = [(level, i) for (level, _), i in candidates.items()]
        if reduction and low == 4:
            swaps.append(('lane', 5))
        for level, i in swaps:
            l, r, w = list(lane), list(reg), list(warp)
            peer = {'warp': w, 'register': r, 'lane': l}[level]
            if l[low] == peer[i]:
                continue
            l[low], peer[i] = peer[i], l[low]
            target = linear_encoding(LinearSpec(tuple(r), tuple(l), tuple(w), block))
            yield target, (low, level, i)


def _same_payload(ports):
    # Source roots are supplied by Native. A matching extent alone is
    # insufficient to synchronize two independent memory streams.
    domains = []
    for _, port in ports:
        roots = set(port.get('source_roots', ()))
        if not roots:
            return False
        separate = []
        for domain in domains:
            if roots.isdisjoint(domain):
                separate.append(domain)
            else:
                roots.update(domain)
        domains = [*separate, roots]
    return len(domains) == 1


def _stripe(graph, reductions, waves, operations=None):
    """Co-design a contiguous access at every peer of the same value tile."""
    nodes = graph.operations.values() if operations is None else operations
    ports = [(key, port) for op in nodes if global_memory(op) for key, port in data_ports(op)]
    if len(ports) < 3 or len({tuple(p['shape']) for _, p in ports}) != 1:
        return
    stores = [p for k, p in ports if k[1] == 'operand']
    if not stores or len(stores) == len(ports) or not stores[0].get('physical'):
        return
    store = stores[0]
    shape = tuple(store['shape'])
    seeds = [store]
    if len(shape) == 1:
        if shape[0] < 64*waves:
            return
        if shape[0] > 64 * waves and reductions:
            # Repeated, uniform reductions can compute using one packed
            # 32-bit word at a time instead of the entire transaction.
            bits = store.get('element_bits')
            if (bits not in (8, 16, 32) or any(p.get('element_bits') != bits for _, p in ports)
                    or shape[0] % (waves * 64 * (32 // bits))):
                return
            seeds = [p for p in store.get('candidates', ()) if p.get('physical') and
                     p['family'] == f'memory-register-group-{32 // bits}']
    elif len(shape) == 2:
        if reductions or min(shape) < 2 or prod(shape) < 64 * waves:
            return
        if not any(len(graph.operations[k[0]].get('memory_access', {}).get('varying_axes', ())) == 1
                   for k, _ in ports):
            return
    else:
        return
    for op in reductions:
        reduce = tuple(role_ports(op, 'reduce-input'))
        if len(reduce) != 1 or tuple(reduce[0][1]['shape']) != shape:
            return
        ports.append(reduce[0])
    if not _same_payload(ports):
        return
    for seed in seeds:
        for target, witness in _strip_bases(seed, shape, reduction=bool(reductions)):
            yield Proposal(tuple((*p, target) for p, _ in ports), 'memory', 'segment-ownership',
                           contributors=('handoff',), witness=(shape, *witness))


def merged_readers(graph, reads, sink, encoding):
    """Move a pair of inputs that merge before the remaining fan-in.

    A register repetition can share an ownership change across the first
    merge while leaving both the writer and the other subtrees untouched.
    Both values must reach a common descendant in the dataflow graph.
    """
    from .structural_graph import TensorDataflow
    output = graph.port(*sink)
    shape = tuple(output['shape'])
    base = parse_blocked(output.get('encoding'))
    target = parse_linear(encoding)
    if not base or not target or len(shape) != 1 or len(reads) < 3:
        return
    size = base.size_per_thread[0]
    if (shape[0] <= size * 64 * graph.catalog['num_warps'] or
            not any(row == (size,) for row in target.register)):
        return
    origins = {graph.port(*p)['value_id']: frozenset((p,)) for p in reads}
    merges = set()
    for op in graph.operations.values():
        if not TensorDataflow.transferable(op):
            continue
        sources = [origins[p['value_id']] for p in op['operands'] if p.get('value_id') in origins]
        if not sources:
            continue
        joined = frozenset().union(*sources)
        for result in op['results']:
            if result.get('tensor') and tuple(result['shape']) == shape:
                origins[result['value_id']] = joined
                if len(joined) == 2 and all(len(group) == 1 for group in sources):
                    merges.add(tuple(sorted(joined)))
    if origins.get(output['value_id']) != frozenset(reads):
        return
    for pair in sorted(merges):
        yield Proposal(tuple((*pin, encoding) for pin in pair), 'handoff', 'merge-inputs',
                       isolate=True, witness=(sink, len(reads)))


def _loop_body(graph, op):
    while op.get('parent_id') in graph.operations:
        op = graph.operations[op['parent_id']]
        if op['name'] in ('scf.for', 'scf.while'):
            return op['id']
    return None


def _terminal_read(space, candidate):
    """Cut a widened input at its load rather than moving the full fan-in."""
    if (space.late_pipeline or space.catalog.get('structural_mode') != 'scalar-views'
            or not {'memory', 'handoff'} <= space.enabled):
        return
    pins = candidate.intent.boundary.pins
    if len(pins) != 1 or pins[0][1] != 'result' or pins[0] not in space.inference.cache:
        return
    graph = space.graph
    value = graph.port(*pins[0][:3])
    base = parse_blocked(value['encoding'])
    change = parse_linear(pins[0][3])
    if (not base or not change or len(value['shape']) != 1 or not _loop_body(graph, graph.operations[pins[0][0]])
            or (base.size_per_thread[0],) not in change.register):
        return
    size, = value['shape']
    if size <= base.size_per_thread[0] * 64 * space.catalog['num_warps']:
        return
    outputs = space.dataflow.consumers(value['value_id'], lambda node, side, index: global_memory(node)
        and any(p == (node['id'], side, index) and v['shape'] == value['shape']
                for p, v in role_ports(node, 'store-value')))
    for oid in outputs:
        for _, port in role_ports(graph.operations[oid], 'store-value'):
            if len(set(space._producer_loads(port['value_id']))) >= 3:
                yield space.baseline, 'terminal-input', pins
                return


def coordinated_replays(space, candidate):
    if not space.inference or space.catalog.get('wave_size') != 64:
        return
    strategy = candidate.intent.variant.strategy
    if strategy == 'memory:exchange-register':
        yield from _terminal_read(space, candidate)
    if strategy == 'handoff:producer-owner':
        from .matrix_probes import operand_publications
        for role, requests in operand_publications(space, candidate):
            yield candidate.specification, role, requests
    if strategy in ('memory-profile', 'collective:state-row-owners'):
        for role, requests in vector_replays(space, candidate):
            yield candidate.specification, role, requests


def vector_replays(space, candidate):
    """Perturb a compact vector path before it joins a tiled recurrence.

    Short sums and state ownership stay pinned. Reuse the solved assignment
    to vary loop-invariant loads, or postpone replication past pure unary
    work. Only use relations already present in this discovery snapshot.
    """
    rows = candidate.intent.variant.strategy == 'collective:state-row-owners'
    if ((not rows and candidate.intent.variant.strategy != 'memory-profile') or space.late_pipeline
            or space.catalog.get('structural_mode') not in ('identity', *ORDERS, *INDICES) or not space.inference
            or not {'collective', 'handoff', 'memory'} <= space.enabled):
        return
    graph = space.graph
    pins = candidate.intent.boundary.pins
    if not pins or (not rows and any(graph.port(*pin[:3])['encoding'] != pin[3] for pin in pins)):
        return
    scalar, tiled = set(), set()
    for op in graph.operations.values():
        for _, port in role_ports(op, 'reduce-input'):
            shape = port['shape']
            dim = integer_attribute(op.get('attributes', {}).get('axis'))
            loop = _loop_body(graph, op)
            if dim is None or not 0 <= dim < len(shape):
                continue
            if len(shape) == 1:
                scalar.add((loop, shape[dim]))
            if len(shape) == 2:
                tiled.add((loop, shape[dim]))
    shared = scalar & tiled
    if len(shared) != 1:
        return
    loop, size = next(iter(shared))
    if size <= 64 or size > 64*8 or not is_power_of_two(size) or space.catalog['num_warps'] != space.original_wave:
        return
    values = {pin[:3] for pin in pins if pin[1] == 'result' and
              tuple(graph.port(*pin[:3])['shape']) == (size,)}
    invariant = {key for key in values if not _loop_body(graph, graph.operations[key[0]]) and
                 space.dataflow.consumers(graph.port(*key)['value_id'],
                                          lambda node, *_: node.get('parent_id') == loop)}
    if loop is not None and (not invariant or not values - invariant):
        return
    if loop is None:
        # A straight-line update shares scalar and tiled normalization but
        # has no loop-invariant stream to permute.
        invariant = set()
    fixed = {op['id']: op for op in candidate.specification['operations']}
    delay = []
    for op in graph.operations.values():
        if (_loop_body(graph, op) != loop or op['id'] not in fixed or
                not op['name'].startswith(('arith.', 'math.')) or not op.get('memory_effect_free')):
            continue
        args = [(j, x) for j, x in enumerate(op['operands']) if x.get('tensor')]
        if len(args) != 1 or len(op['results']) != 1 or not op['results'][0].get('tensor'):
            continue
        idx, port = args[0]
        if tuple(port['shape']) != (size,) or port['shape'] != op['results'][0]['shape']:
            continue
        definition = graph.definitions.get(port['value_id'])
        if not definition or definition[0] not in fixed:
            continue
        src = fixed[definition[0]]['results'][definition[2]]
        dst = fixed[op['id']]['operands'][idx]
        projected = parse_slice(dst)
        if not isinstance(projected, SliceSpec) or not isinstance(projected.parent, BlockedSpec):
            continue
        layout = parse_blocked(src)
        parent = projected.parent
        if not layout or parent.threads_per_warp[projected.dim] == 1:
            continue
        request = (op['id'], 'operand', idx, src)
        if request in space.inference.cache:
            delay.append(request)
    if delay:
        yield 'defer-replication', tuple(delay)
        if len(delay) > 1:
            for request in delay:
                yield 'single-vector-replication', (request,)
    alternatives = {}
    for action in space.heuristic_proposals:
        if action.reason not in ('ordered-lane', 'exchange-register') or len(action.roots) != 1:
            continue
        root, = action.roots
        if root[:3] in invariant and root in space.inference.cache:
            alternatives.setdefault(action.reason, {}).setdefault(root[:3], root)
    for changes in alternatives.values():
        requests = tuple(changes.values())
        yield 'invariant-inputs', requests
        if delay:
            yield 'invariant-inputs', requests + tuple(delay)


def cohort_probes(graph, flow, *, collective=True):
    catalog = graph.catalog
    if catalog.get('wave_size') != 64 or catalog.get('structural_mode') != 'identity':
        return
    waves = catalog['num_warps']
    nodes = [op for op in graph.operations.values() if op.get('id')]
    regions = data_regions(nodes)
    components = defaultdict(list)
    for op in nodes:
        components[regions[op['id']]].append(op)
    for component in components.values():
        if any(op['kind'] in ('coupled-compute', 'hard-atomic') or op['name'] == 'tt.scan'
               for op in component):
            continue
        reductions = [op for op in component if op.get('semantic_roles', {}).get('reduce-input')]
        if reductions and not collective:
            continue
        yield from _coordinated_packets(graph, flow, component, waves)
        for reduction in reductions:
            yield from _project(graph, flow, reduction, waves)
            yield from _flattened_reduction(graph, flow, reduction, waves)
        if len(reductions) > 1:
            yield from _shared_tile(graph, flow, reductions, waves)
            yield from _couple_state(graph, flow, reductions, waves)
        yield from _stripe(graph, reductions, waves, component)
