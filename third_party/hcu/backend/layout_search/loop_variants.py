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
ISOLATED = (*FEEDS, FORWARD)
MATRIX_MODES = ('matrix-kpack', cta_partition.MODE, *FEEDS)


def _scheduling_allowed(options):
    from triton import knobs
    return (options.num_stages > 1 and options.schedule_hint == 'none'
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
    if _private_extents(native, module, facts, False):
        yield FORWARD
    if _scheduling_allowed(options):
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
    elif mode == FORWARD:
        detail = _private_extents(native, module, facts, True)
        proof = {'schema': 'hcu-layout-private-stores.v1', 'private_store_spans': detail}
    else:
        depth, widen = FEEDS[mode]
        if not _scheduling_allowed(options):
            raise ContractError('Matrix feed conflicts with explicit scheduling')
        detail = native.plan_matrix_feed(module, options.num_stages, depth, widen)
        proof = {'schema': 'hcu-layout-matrix-feed.v1', 'matrix_feed': mode, 'loops': detail}
    if not detail or not module.verify():
        raise ContractError(f'Cannot reproduce verified TTIR transform {mode}')
    compiler.structural_source_ir = before
    compiler.structural_ttir = module.str()
    proof['transformed_fingerprint'] = identity((detail, compiler.structural_ttir))
    compiler.structural_proof = proof
