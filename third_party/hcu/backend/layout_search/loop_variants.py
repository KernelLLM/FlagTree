"""TTIR alternatives on the same launch-specialized input as CTA tiling."""
from .contracts import ContractError, identity
from . import cta_partition

# (number of stages, combine consecutive K strips)
FEEDS = {
    'matrix-synchronous': (1, False),
    'matrix-single-buffer': (2, False),
    'matrix-wide-synchronous': (1, True),
    'matrix-wide-single-buffer': (2, True),
}
FORWARD = 'private-stores'
EARLY_ROTATE = 'early-reads-rotate'
INDICES = ('index-scalar', 'index-early', 'early-reads', EARLY_ROTATE)
READ_GROUPS = {f'read-group-{n}': n for n in range(1, 17)}
# Preserve locality across the outer batch dimensions.
ORDERS = {'grid-transpose': False, 'grid-rotate': True}
ORDERED_TTIR = (*FEEDS, *READ_GROUPS)
ISOLATED = (*ORDERED_TTIR, *INDICES, FORWARD, *cta_partition.WORK_MODES, *ORDERS)
MATRIX_MODES = ('matrix-kpack', cta_partition.MODE, *FEEDS)
CONTROLS = frozenset((*ISOLATED, *MATRIX_MODES))
FIELD_MODES = ('inputs', 'outputs', 'all', 'chains')
USE_MODES = ('use-ownership', 'scalar-views')
EARLY_MODES = CONTROLS.difference(('matrix-kpack',)).union(FIELD_MODES, USE_MODES)


def select(modes, rules, wave, original, compact):
    """Keep the owner and the compatible topologies beside each transform."""
    adjacent = max(wave, original) <= 2 * min(wave, original)
    if 'matrix' in rules:
        for mode in modes:
            if mode == cta_partition.MODE or (mode in FEEDS and adjacent):
                yield mode
    if 'wave' in rules:
        for mode in modes:
            if mode in cta_partition.WORK_MODES or (mode in ORDERS and adjacent):
                yield mode
    if 'memory' in rules:
        for mode in modes:
            if mode == EARLY_ROTATE:
                if 'wave' in rules and wave == original:
                    yield mode
            elif mode in (*READ_GROUPS, *INDICES) and adjacent:
                yield mode
    for mode in modes:
        if mode in USE_MODES:
            if 'handoff' in rules:
                yield mode
        elif mode in (*FIELD_MODES, FORWARD) and 'record' in rules:
            if wave == original or mode == 'chains' or (mode == 'all' and compact):
                yield mode


def _order(native, module, facts, rotate, apply):
    grid = (facts or {}).get('grid', ())
    if len(grid) != 3 or not all(grid) or facts.get('preserve_iteration'):
        return None
    live = [i for i, size in enumerate(grid) if size > 1]
    if len(live) < 2:
        return None
    fast, slow = live[:2]
    if native.remap_programs(module, grid, fast, slow, rotate, apply):
        return dict(fast=fast, slow=slow, rotate=rotate)
    return None


def _indices(native, module, facts, mode, apply):
    """Pair a delayed index with its independent read stream, within one CTA."""
    if not facts or facts.get('preserve_iteration') or not facts.get('distinct_arguments'):
        return None
    distinct = facts['distinct_arguments']
    if mode in ('early-reads', EARLY_ROTATE):
        ports = native.early_read_packets(module, distinct, apply)
    else:
        ports = native.schedule_index_packets(module, distinct, mode == 'index-early', apply)
    if not ports:
        return None
    detail = dict(read_arguments=ports[0], write_arguments=ports[1])
    if mode == EARLY_ROTATE:
        # When an index crosses a publication, different logical rows can
        # issue the next read at the same time. Also try distributing those
        # streams across the second coordinate, without mixing outer batches.
        if not ports[1] or not (order := _order(native, module, facts, True, apply)):
            return None
        detail['program_order'] = order
    return detail


def _scheduling_allowed(options):
    from triton import knobs
    return (options.schedule_hint == 'none'
            and not knobs.hcu.use_async_copy and not getattr(knobs.hcu, 'global_prefetch', 0)
            and not getattr(knobs.hcu, 'local_prefetch', 0))


def _private_extents(native, module, facts, apply):
    grid = (facts or {}).get('grid', ())
    if len(grid) != 3 or grid[1:] != [1, 1] or not grid[0]:
        return []
    return [list(pair) for pair in native.forward_private_stores(module, grid[0], apply)]


def discover(native, module, options, facts):
    preserve = (facts or {}).get('preserve_iteration')
    if not preserve and cta_partition.propose(native, module, options, facts, apply=False):
        yield cta_partition.MODE
    yield from cta_partition.alternatives(native, module, options, facts)
    if _order(native, module, facts, False, False):
        yield from ORDERS
    for name in INDICES:
        if _indices(native, module, facts, name, False):
            yield name
    if not preserve and facts and _scheduling_allowed(options):
        for factor in native.group_read_iterations(module, options.num_warps, 0):
            yield f'read-group-{factor}'
    if _private_extents(native, module, facts, False):
        yield FORWARD
    if options.num_stages > 1 and _scheduling_allowed(options):
        for widen in (False, True):
            if widen and preserve:
                continue
            if native.plan_matrix_feed(module, options.num_stages, 0, widen):
                for name, (depth, paired) in FEEDS.items():
                    if paired == widen and (widen or depth < options.num_stages):
                        yield name


def transform(compiler, module):
    """Reprove a single variant and seal the actual pre/post IR for audit."""
    mode = compiler.structural_mode
    native = compiler.hcu.layout
    facts = compiler.launch_facts
    options = compiler.options
    if (facts or {}).get('preserve_iteration') and (mode == cta_partition.MODE or
                                                   mode in FEEDS and FEEDS[mode][1]):
        raise ContractError('Cannot change the unit of a sustained iteration')
    before = module.str()
    if mode == cta_partition.MODE:
        detail = cta_partition.propose(native, module, options, facts, apply=True)
        proof = {'schema': 'hcu-layout-cta-tiles.v2', 'partition': detail}
    elif mode in cta_partition.WORK_MODES:
        detail = cta_partition.reproduce(native, module, options, facts, mode)
        proof = {'schema': 'hcu-layout-work-partition.v1', 'partition': detail}
    elif mode in ORDERS:
        detail = _order(native, module, facts, ORDERS[mode], True)
        proof = {'schema': 'hcu-layout-program-order.v1', 'order': detail}
    elif mode in INDICES:
        detail = _indices(native, module, facts, mode, True)
        proof = {'schema': 'hcu-layout-index-packets.v1', 'index_packets': detail}
    elif mode in READ_GROUPS:
        if not facts or facts.get('preserve_iteration') or not _scheduling_allowed(options):
            raise ContractError('Read group requires an unconstrained specialized loop')
        # An inert program suffix stays inert when the read window changes.
        # Apply its bound first, then let canonicalization see the active grid.
        compact = cta_partition.reproduce(native, module, options, facts, cta_partition.ACTIVE)
        factor = READ_GROUPS[mode]
        detail = factor if factor in native.group_read_iterations(module, options.num_warps, factor) else 0
        proof = {'schema': 'hcu-layout-read-group.v1', 'read_group': detail}
        if compact:
            proof['partition'] = compact
    elif mode == FORWARD:
        detail = _private_extents(native, module, facts, True)
        proof = {'schema': 'hcu-layout-private-stores.v1', 'private_store_spans': detail}
    else:
        depth, widen = FEEDS[mode]
        if options.num_stages <= 1 or not _scheduling_allowed(options):
            raise ContractError('Matrix feed conflicts with explicit scheduling')
        detail = native.plan_matrix_feed(module, options.num_stages, depth, widen)
        proof = {'schema': 'hcu-layout-matrix-feed.v1', 'matrix_feed': mode, 'loops': detail}
    if not detail or not module.verify():
        raise ContractError(f'Cannot reproduce verified TTIR transform {mode}')
    compiler.structural_source_ir = before
    compiler.structural_ttir = module.str()
    proof['transformed_fingerprint'] = identity((detail, compiler.structural_ttir))
    compiler.structural_proof = proof
