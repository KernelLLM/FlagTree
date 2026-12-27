"""Sub-wave packing and load distribution at proven MMAC inputs."""
from collections import defaultdict
from dataclasses import replace
from math import prod

from .layout_encodings import (LinearSpec, blocked_encoding, is_power_of_two, linear_encoding,
                               mfma_encoding, parse_blocked, parse_mfma)
from .proposal import Proposal, global_memory, role_ports
from .structural_graph import matrix_tile_capacity
from .structural_search import AllocationIndex


def can_change_kpack(catalog, current):
    """Reject alternate MMAC packets that duplicate part of a contraction.

    getInstrShapeForOperand assigns kWidth consecutive elements to each
    K group. With a wider packet than K, MMAC's small-K compensation scales
    the entire accumulator, including any nonzero C or prior loop iterations.
    A global kpack choice must be safe for *all* affected dots.
    """
    if current not in (1, 2):
        return False
    found = False
    for op in catalog['operations']:
        if op['name'] != 'tt.dot' or not any(p.get('instruction_operand') for p in op['operands']):
            continue
        found = True
        shape = op['operands'][0].get('shape', ())
        instruction = (op['results'][0].get('matrix_geometry') or {}).get('instruction_shape', ())
        if not shape or len(instruction) != 3:
            return False
        m, n, k = instruction
        lanes = catalog.get('wave_size', 64)
        width = (op['operands'][0].get('instruction_operand') or {}).get('k_width', 0)
        if min(m, n, k, width) <= 0 or lanes % min(m, n):
            return False
        if width % current:
            return False
        target = 2 if current == 1 else 1
        packet = target * max(k, (width // current) * (lanes // min(m, n)))
        if shape[-1] < packet or shape[-1] % packet:
            return False
    return found


def _widen_strip(layout, shape, lanes):
    """Trade a high lane bit for a wave bit before growing the CTA span."""
    fast, other = layout.order
    current = layout.threads_per_warp[fast]
    if (current >= lanes or not is_power_of_two(current) or not is_power_of_two(lanes)
            or lanes > 64 or layout.warps_per_cta[fast] == 1):
        return
    t, w = list(layout.threads_per_warp), list(layout.warps_per_cta)
    swap = min(w[fast], lanes // current)
    if not is_power_of_two(swap):
        return
    t[fast], t[other] = lanes, 64 // lanes
    w[fast] //= swap
    w[other] *= swap
    if all(n % (l*s) == 0 for n, l, s in zip(shape, t, w)):
        return blocked_encoding(replace(layout, threads_per_warp=tuple(t), warps_per_cta=tuple(w)))


def _direct_input(graph, flow, allocations, value, guided):
    readers = flow.producers(value, lambda op, *_: op['name'] == 'ttg.local_load')
    if len(readers) != 1 or readers[0] in allocations.unknown:
        return
    roots = allocations.by_endpoint.get(readers[0], ())
    if len(roots) != 1:
        return
    write = graph.operations[next(iter(roots))]
    writers = tuple(role_ports(write, 'store-value'))
    if len(writers) != 1 or write['name'] != 'ttg.local_alloc':
        return
    pin, port = writers[0]
    read = graph.producer(port['value_id'])
    if read not in guided or len(guided[read]) != 1:
        return
    layout = parse_blocked(next(iter(guided[read])))
    if (not layout or layout.size_per_thread != (1, 1) or layout.extra_fields or
            tuple(port['shape']) != tuple(graph.port(*read)['shape'])):
        return
    return read, pin, layout, tuple(port['shape'])


def _balanced_neighbors(result, operands):
    """Adjacent MMAC partitions on the same or a smaller operand-read budget."""
    layout = parse_mfma(result['encoding'])
    capacity = matrix_tile_capacity(result)
    if not layout or not capacity or len(operands) != 2:
        return
    a, b = operands
    if (len(a['shape']) != 2 or len(b['shape']) != 2 or a['shape'][1] != b['shape'][0]
            or tuple(result['shape']) != (a['shape'][0], b['shape'][1])):
        return
    left = prod(a['shape']) * a.get('element_bits', 0)
    right = prod(b['shape']) * b.get('element_bits', 0)
    if not left or not right:
        return
    # Each N partition reads the same A tile and each M partition the
    # same B tile. Estimate the corresponding LDS read volume.
    m, n = layout.warps_per_cta
    budget = n * left + m * right
    for x, y in ((2*m, n//2), (m//2, 2*n)):
        if not x or not y or x*y != m*n or capacity[0] % x or capacity[1] % y:
            continue
        traffic = y * left + x * right
        if traffic <= budget:
            yield mfma_encoding(replace(layout, warps_per_cta=(x, y))), (budget, traffic)


def matrix_strips(graph, flow):
    """Coordinate the lane strips on both direct, scalarized LDS suppliers.

    When one accumulator already occupies a large fraction of a wave's
    registers, increasing per-thread load width can induce spills. Instead
    expand contiguous groups up to one wave, maintaining the register
    packet and taking the contiguous direction from the *native* parent.
    """
    catalog = graph.catalog
    waves = catalog['num_warps']
    if catalog.get('wave_size') != 64 or catalog.get('structural_mode') != 'identity':
        return
    guided = defaultdict(set)
    for item in catalog.get('experience_requests', ()):
        request = tuple(item['request'])
        key = request[:3]
        if key[1] != 'result' or not global_memory(graph.operations[key[0]]):
            continue
        natural = (*key, graph.port(*key)['encoding'])
        if any(src.get('family') == 'compute-axis-balanced-lanes' and
               tuple(src.get('parent_request') or ()) == natural for src in item.get('native_sources', ())):
            guided[key].add(request[3])
    if len(guided) < 2:
        return
    allocations = AllocationIndex(catalog)
    for dot in catalog.get('source_ownership', {}).get('matrix_roots', ()):
        op = graph.operations[dot]
        results = tuple(role_ports(op, 'mma-result'))
        if len(results) != 1:
            continue
        operands = [p for r in ('mma-lhs', 'mma-rhs') for _, p in role_ports(op, r)]
        if len(operands) != 2:
            continue
        sides = [_direct_input(graph, flow, allocations, p['value_id'], guided) for p in operands]
        if not all(sides) or sides[0][0] == sides[1][0]:
            continue
        result_pin, result = results[0]
        reuse = tuple(_balanced_neighbors(result, operands))
        # The A/B supply ports are explicit roots. Keep other memory
        # endpoints fixed while any new parent propagates to its readers.
        fixed = tuple(o['id'] for o in graph.operations.values() if global_memory(o)) if reuse else ()
        # Each changed supplier must have a wave split on its own
        # fast axis. The other operand may already have the best
        # available partition, even if both share a contraction axis.
        for width in (16, 32, 64):
            widened = [_widen_strip(layout, shape, width) for _, _, layout, shape in sides]
            for move in ((0,), (1,), (0, 1)):
                if not all(widened[i] for i in move):
                    continue
                requests = []
                exact = []
                for i, (read, write, layout, shape) in enumerate(sides):
                    encoding = widened[i] if i in move else blocked_encoding(layout)
                    requests.extend(((*read, encoding), (*write, encoding)))
                    fast = layout.order[0]
                    if i in move and width * layout.warps_per_cta[fast] == shape[fast]:
                        alt = blocked_encoding(replace(layout,
                            threads_per_warp=parse_blocked(encoding).threads_per_warp))
                    else:
                        alt = encoding
                    exact.extend(((*read, alt), (*write, alt)))
                for pins in dict.fromkeys((tuple(requests), tuple(exact))):
                    yield Proposal(pins, 'matrix', 'supplier-strips', isolate=True,
                                   contributors=('wave', 'shared'), witness=(dot, width, move))
                    for parent, traffic in reuse:
                        yield Proposal(((*result_pin, parent), *pins), 'matrix', 'supply-partition',
                                       preserve=fixed, contributors=('wave', 'shared'),
                                       witness=(dot, width, move, traffic))


def packet_boundary(physical, fragment, axis, k_width):
    """Retain the low K half-packet while moving the first outer K bit.

    At a single-wave input, the shortest memory packet and the instruction
    packet can differ. Search the boundary between the two, preserving all
    coordinates and using only bits witnessed in both actual layouts.
    """
    reg, lanes, warps, block = fragment
    if (warps or block or physical[2] or physical[3] or k_width < 4 or
            not is_power_of_two(k_width) or len(reg) < 2):
        return
    def bit(value):
        return (value, 0) if axis == 0 else (0, value)

    low, high = bit(k_width//2), bit(k_width)
    if low not in reg or high not in lanes or high not in physical[0] or low not in physical[1]:
        return
    if not all(bit(1 << p) in reg for p in range(k_width.bit_length() - 1)):
        return
    r, l = list(reg), list(lanes)
    r[reg.index(low)], l[lanes.index(high)] = high, low
    return linear_encoding(LinearSpec(tuple(r), tuple(l), warps, block))


def operand_publications(space, candidate):
    """Vary exit ownership without unravelling a wave-local fragment chain.

    When a scalar statistic and a matrix result share a producer, the
    consumer's preferred fragment need not be the best store packet.
    Restore the two distinct interfaces separately, only on their actual
    dataflow paths and only with known native relations.
    """
    if (space.late_pipeline or space.original_wave != 1 or space.catalog['num_warps'] != 1
            or space.catalog.get('structural_mode') != 'identity'
            or not {'matrix', 'memory', 'handoff'} <= space.enabled):
        return
    owned = space.ownership
    matrices = set(owned['matrix_roots'])
    if len(matrices) < 2 or not owned['owned_reductions']:
        return
    pins = candidate.intent.boundary.pins
    if len(pins) != 1 or not pins[0][3].startswith('#ttg.dot_op<'):
        return
    port = space.graph.port(*pins[0][:3])
    value = port['value_id']
    sources = space.dataflow.producers(value, lambda node, *_: node['id'] in matrices)
    users = space.dataflow.consumers(value, lambda node, *_: node['id'] in matrices)
    if not sources or not users or not space.dataflow.producers(
            value, lambda node, *_: node['id'] in owned['owned_reductions']):
        return
    terminals = owned['matrix_terminals']
    direct = {k for op in users for k in terminals.get(op, ())}
    previous = {k for op in sources for k in terminals.get(op, ())}
    if not previous.intersection(direct) or not previous - direct:
        return
    fixed = {r['id']: r for r in candidate.specification['operations']}
    for keys, role in ((direct, 'publish-fragment'), (previous - direct, 'publish-statistics')):
        restore = []
        for oid in sorted(keys):
            for key, val in role_ports(space.graph.operations[oid], 'store-value'):
                request = (*key, val['encoding'])
                if (oid in fixed and fixed[oid]['operands'][key[2]] != val['encoding']
                        and request in space.inference.cache):
                    restore.append(request)
        if restore:
            yield role, tuple(restore)


def masked_publications(catalog):
    """Return coalesced store interfaces for masked wave-level matrix results.

    On gfx936 the backend can sink the last MMACs into the partial EXEC of
    a predicated global store when it consumes the accumulator layout directly.
    End that dependence with an explicit distribution to ordinary store owners.
    Keep unmasked stores and the buffer OOB protocol unchanged.
    """
    if not catalog.get('source_ownership', {}).get('matrix_roots'):
        return
    for op in catalog['operations']:
        if op['name'] != 'tt.store' or not global_memory(op) or len(op['operands']) < 3:
            continue
        for key, port in role_ports(op, 'store-value'):
            if len(port['shape']) != 2:
                continue
            for target in dict.fromkeys((port['encoding'], port.get('terminal_canonical'))):
                if parse_blocked(target):
                    yield (*key, target)


def publication_repairs(specification, interfaces):
    """Keep each matrix supply/compute plan. Change only its unsafe terminal."""
    if not interfaces:
        return ()
    assigned = {op['id']: op for op in specification['operations']}
    needed = {}
    for request in interfaces:
        op, _, index, target = request
        if op not in needed and parse_mfma(assigned[op]['operands'][index]):
            needed[op] = tuple(request)
    return tuple(needed.values())
