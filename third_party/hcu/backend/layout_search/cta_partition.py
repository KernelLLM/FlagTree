"""Map logical programs to physical CTAs while preserving the caller ABI.

A split consumes an unused axis. A group combines complete independent
programs, or an active prefix eliminates a proven inert suffix. The final
TTGIR, model and checked launch all bind the same physical grid.
"""
from collections import Counter
import json
from math import prod

from .contracts import ContractError


# Fill up to one CTA per gfx936 CU. Limit operand replication when
# populating a sparse launch would otherwise split a tile too far.
COMPUTE_UNITS = 80
MAX_TILES = 8
MODE = 'cta-tiles'
AXIS = 'hcu.layout.grid_axis'
TILES = 'hcu.layout.grid_tiles'
LOGICAL = 'hcu.layout.logical_extent'
PHYSICAL = 'hcu.layout.physical_extent'
ACTIVE = 'active-prefix'
WAVE_SIZE = 64
# The gfx936 measurements put a long grid near 3.35 ns per CTA and a
# streaming launch near 1.2 TB/s. Their product is roughly four KiB. Use
# adjacent powers of two around this crossover, not a timing prediction.
DISPATCH_BYTES = 4096
GROUP_SIZES = tuple(1 << bit for bit in range(1, WAVE_SIZE.bit_length()))
GROUPS = {f'program-{kind}-{size}': (mapping, size)
          for kind, mapping in (('group', 'serial'), ('pair', 'paired'), ('rows', 'rows'))
          for size in GROUP_SIZES}
BRANCH_PAIR = 'program-branches'
GROUPS[BRANCH_PAIR] = ('paired', 2)
FOLDS = {f'program-{kind}-{axis}': (kind, axis) for axis in range(3) for kind in ('dense', 'segments')}
WORK_TILES = {f'work-tiles-{n}{order}': (n, order) for n in (2, 4, 8)
              for order in ('', '-transpose', '-rotate', '-tile-transpose', '-tile-rotate')}
WORK_MODES = (*GROUPS, *WORK_TILES, *FOLDS, ACTIVE)


def active_proposals(native, module, options, facts, *, mode=None):
    if (not facts or facts.get('preserve_iteration') or not all(facts['grid'])
            or options.num_warps > 4):
        return
    grid = facts['grid']
    result = native.active_program_prefix(module, grid, mode is not None)
    if result:
        axis, keep = result
        yield ACTIVE, dict(kind=ACTIVE, grid_axis=axis, active_extent=keep, logical_grid=grid,
                           waves=options.num_warps, read_arguments=[], write_arguments=[])


def work_axis(grid):
    from .trial_frontier import WAVES_PER_CU

    if len(grid) == 3 and 1 in grid and all(grid) and prod(grid) < COMPUTE_UNITS * WAVES_PER_CU:
        return max(i for i, size in enumerate(grid) if size == 1)
    return None


def work_proposals(native, module, options, facts, *, mode=None):
    if not facts or facts.get('preserve_iteration') or not facts.get('distinct_arguments'):
        return
    grid = facts['grid']
    axis = work_axis(grid)
    if axis is None or options.num_warps > 4:
        return
    live = [i for i, size in enumerate(grid) if size > 1]
    seen = {}
    for name, (factor, order) in WORK_TILES.items():
        if mode is not None and name != mode:
            continue
        if factor not in seen:
            seen[factor] = json.loads(native.partition_work(module, axis, factor, facts['distinct_arguments'],
                                                             options.num_warps, mode is not None))
        detail = seen[factor]
        if not detail:
            continue
        if order:
            # Dividing a grid-stride loop changes its temporal page reuse.
            # Cover the old worker coordinates and the new iteration residue
            # separately. Both traversals are bijections on the physical grid.
            if len(live) != 2:
                continue
            # A row split already exposes independent stores. Compare
            # adjacent rows with adjacent column strips, preserving the
            # native packet on the alternative traversal.
            if detail['kind'] != 'iterations' and order != '-transpose':
                continue
            shape, pair = list(grid), live
            if order.startswith('-tile-'):
                if mode is not None:
                    # The tile ID is created by partition_work. During the
                    # read-only probe only the two original IDs exist.
                    shape[axis] = factor
                    pair = sorted((live[-1], axis))
                if grid[live[-1]] * factor >= 1 << 31:
                    continue
            if not native.remap_programs(module, shape, *pair, order.endswith('rotate'), mode is not None):
                continue
            detail = dict(detail, program_order=order[1:])
        yield name, dict(detail, logical_grid=grid)


def fold_proposals(native, module, options, facts, *, mode=None):
    """Share invariant scalar reads across a short, fully covered dimension."""
    if (not facts or facts.get('preserve_iteration') or not facts.get('distinct_arguments')
            or options.num_warps > 8):
        return
    grid = facts['grid']
    for name, (kind, axis) in FOLDS.items():
        if mode is not None and mode != name:
            continue
        count = grid[axis]
        if not 2 <= count <= MAX_TILES or prod(grid) // count < COMPUTE_UNITS:
            continue
        detail = json.loads(native.group_programs(module, axis, count, count, facts['distinct_arguments'],
                                                 kind, mode is not None))
        if detail and options.num_warps * WAVE_SIZE <= detail['largest_tile']:
            yield name, dict(detail, logical_grid=grid, waves=options.num_warps)


def grouping_axis(grid):
    # Consider grids with at least one CTA per hardware wave slot. Prefer
    # consecutive program coordinates along the fast launch axis.
    from .trial_frontier import WAVES_PER_CU

    if len(grid) == 3 and all(grid) and prod(grid) >= COMPUTE_UNITS * WAVES_PER_CU:
        return next((i for i, size in enumerate(grid) if size % 2 == 0), None)
    return None


def _group_shapes(detail, grid, axis, waves):
    # A branched program needs a separate return for each instance. A
    # single wave can concatenate two complete CFGs without CTA barriers.
    if detail.get('branched'):
        if waves == 1 and detail['largest_tile'] <= 8 * WAVE_SIZE:
            yield BRANCH_PAIR
            # A common scalar backedge avoids copies of a large CFG.
            # Bound the group by the number of independent wave slots.
            from .trial_frontier import WAVES_PER_CU

            traffic = max(detail['transfer_bytes'], 1)
            limit = max(2, min(MAX_TILES, 1 << ((DISPATCH_BYTES - 1) // traffic).bit_length()))
            for size in GROUP_SIZES:
                if size > limit or prod(grid) // size < COMPUTE_UNITS * WAVES_PER_CU:
                    break
                if grid[axis] % size == 0:
                    yield f'program-group-{size}'
        return
    # Do not sacrifice whole-device occupancy to amortize CTA dispatch.
    traffic = detail['transfer_bytes']
    if not 0 < traffic < DISPATCH_BYTES:
        return
    target = min(WAVE_SIZE, 1 << ((DISPATCH_BYTES - 1) // traffic).bit_length())
    # A group may issue multiple independent loads per lane. Permit that
    # tradeoff down to one active wave on each of four SIMDs per CU.
    limit = prod(grid) * waves // (COMPUTE_UNITS * 4)
    tile = detail['largest_tile']
    threads = WAVE_SIZE * waves
    for size in GROUP_SIZES:
        if grid[axis] % size or size > limit or not target // 2 <= size <= target * 4:
            continue
        # A serial loop beyond the dispatch crossover only postpones
        # the next independent block. Larger row groups still expose
        # concurrent requests to different lanes and waves.
        if size <= target and (waves == 1 or threads <= tile):
            yield f'program-group-{size}'
            # Compare one adjacent pair with the serial dispatch. For
            # longer groups, pair only at the dispatch crossover.
            if size in (2, target):
                yield f'program-pair-{size}'
        # Keep one to two full vector packs of narrow elements per thread
        # in the row view. Each row still has its original reduction axis.
        if detail['can_lift'] and threads <= size * tile <= 16 * threads:
            yield f'program-rows-{size}'


def group_proposals(native, module, options, facts, *, mode=None):
    if not facts or facts.get('preserve_iteration') or not facts.get('distinct_arguments'):
        return
    grid = facts['grid']
    axis = grouping_axis(grid)
    if axis is None:
        return

    def probe(mapping, size, apply):
        return json.loads(native.group_programs(module, axis, grid[axis], size,
                                               facts['distinct_arguments'], mapping, apply))

    detail = probe('serial', 2, False)
    if not detail:
        return
    for name in _group_shapes(detail, grid, axis, options.num_warps):
        mapping, count = GROUPS[name]
        if mode is not None:
            if name != mode:
                continue
            detail = probe(mapping, count, True)
            if not detail:
                return
        yield name, dict(detail, logical_grid=grid, waves=options.num_warps,
                         programs_per_cta=count, mapping=mapping)
        if mode is not None:
            return


_FAMILIES = ((GROUPS, group_proposals), (FOLDS, fold_proposals), (WORK_TILES, work_proposals),
             ((ACTIVE,), active_proposals))


def alternatives(native, module, options, facts):
    for _, propose in _FAMILIES:
        for name, _ in propose(native, module, options, facts):
            yield name


def reproduce(native, module, options, facts, mode):
    for names, propose in _FAMILIES:
        if mode in names:
            return dict(propose(native, module, options, facts, mode=mode)).get(mode)
    raise ContractError('Unregistered grid transformation')


def distinct_arguments(calls, tensors):
    """Potential output ports distinct from all other pointer arguments."""
    by_name = {t.name: t.storage for t in tensors}
    common = None
    for call in calls:
        if any(a.null_pointer for a in call.arguments):
            return []
        bound = {a.index: by_name.get(a.tensor) for a in call.arguments if a.tensor is not None}
        if len(bound) < 2 or any(not v or v == '*' for v in bound.values()):
            return []
        counts = Counter(bound.values())
        distinct = {i for i, v in bound.items() if counts[v] == 1}
        common = distinct if common is None else common & distinct
    return sorted(common or ())


def request(grid):
    if len(grid) != 3 or 1 not in grid or not all(grid) or prod(grid) >= COMPUTE_UNITS:
        return None
    axis = max(index for index, size in enumerate(grid) if size == 1)
    factor = 2
    while prod(grid) * factor < COMPUTE_UNITS and factor < MAX_TILES:
        factor *= 2
    return axis, factor


def propose(native, module, options, facts, *, apply):
    if not facts or not facts.get('distinct_arguments'):
        return None
    grid = facts['grid']
    plan = request(grid)
    if plan is None or options.num_warps > 4:
        return None
    detail = json.loads(native.partition_cta(module, *plan, options.matrix_instr_nonkdim,
                                            facts['distinct_arguments'], options.num_warps, apply))
    if not detail or detail['waves'] != options.num_warps:
        return None
    return dict(detail, logical_grid=grid)


def physical_grid(proof, grid):
    grid = tuple(grid) + (1,) * (3 - len(grid))
    if grid != tuple(proof['logical_grid']):
        raise ContractError('CTA partition requires the exact logical grid')
    result = list(grid)
    axis = proof['grid_axis']
    if 'programs_per_cta' in proof:
        result[axis] //= proof['programs_per_cta']
    elif 'active_extent' in proof:
        result[axis] = proof['active_extent']
    else:
        result[axis] *= proof['tiles']
    return tuple(result)


def mapping(proof):
    """Describe the physical issue domain independently of the TTIR recipe."""
    axis = proof['grid_axis']
    origin = proof['logical_grid']
    if origin[axis] == 1 and 'tiles' in proof:
        return {'axis': axis, 'tiles': proof['tiles']}
    return {'axis': axis, 'logical_extent': origin[axis],
            'physical_extent': physical_grid(proof, origin)[axis]}


_FIELDS = {AXIS: 'axis', TILES: 'tiles', LOGICAL: 'logical_extent', PHYSICAL: 'physical_extent'}


def annotate(compiler, module, metadata, certificate):
    proof = compiler.structural_proof['partition']
    builder = compiler.ir.builder(module.context)
    fields = mapping(proof)
    for attr, key in _FIELDS.items():
        if key in fields:
            module.set_attr(attr, builder.get_int32_attr(fields[key]))
    metadata['layout_partition'] = certificate['layout_partition'] = proof


def _validate_proof(proof, metadata, facts, grid):
    origin, axis = proof.get('logical_grid'), proof.get('grid_axis')
    if (not origin or len(origin) != 3 or origin != facts.get('grid') or facts.get('preserve_iteration')
            or any(type(n) is not int or not 0 < n < 1 << 31 for n in origin)
            or (grid is not None and list(grid) != origin)
            or type(axis) is not int or not 0 <= axis < 3
            or type(proof.get('waves')) is not int or proof['waves'] not in (1, 2, 4, 8, 16)
            or metadata.get('num_warps') != proof['waves']
            or len({'tiles', 'programs_per_cta', 'active_extent'} & proof.keys()) != 1):
        raise ContractError('CTA partition has no matching launch proof')
    reads, writes = proof.get('read_arguments'), proof.get('write_arguments')
    if 'active_extent' in proof:
        # Nothing is replicated or reordered when a suffix is provably inert.
        keep = proof['active_extent']
        if (proof.get('kind') != ACTIVE or type(keep) is not int or not 0 < keep < origin[axis]
                or reads != [] or writes != []):
            raise ContractError('Active extent is not a strict prefix')
        return
    if (not reads or not writes or set(reads).intersection(writes)
            or any(type(i) is not int or i < 0 for i in (*reads, *writes))
            or len(set(writes)) != len(writes) or not set(writes) <= set(facts.get('distinct_arguments', ()))
            or not set(proof.get('updated_arguments', ())) <= set(writes)):
        raise ContractError('CTA partition has no matching storage proof')
    if 'programs_per_cta' in proof:
        factor = proof['programs_per_cta']
        kind = proof.get('mapping')
        if type(factor) is not int or factor < 2 or origin[axis] % factor:
            raise ContractError('Program group does not cover the logical grid')
        if kind in ('dense', 'segments'):
            if factor != origin[axis] or not proof.get('shared_reads') or factor > MAX_TILES:
                raise ContractError('Scalar sharing must consume a complete program axis')
        elif (kind, factor) not in GROUPS.values():
            raise ContractError('Unknown program grouping')
        if proof.get('branched'):
            if proof['waves'] != 1 or not (kind == 'paired' and factor == 2
                                           or kind == 'serial' and factor <= MAX_TILES):
                raise ContractError('Unsupported multi-block program group')
    elif type(proof['tiles']) is not int or proof['tiles'] not in (2, 4, 8):
        raise ContractError('Invalid CTA split factor')
    elif origin[axis] != 1:
        raise ContractError('CTA split requires an unused grid axis')


def validated(artifact, grid, *, module=None):
    proof = artifact.certificate.get('layout_partition')
    if proof != artifact.metadata.get('layout_partition'):
        raise ContractError('Inconsistent CTA partition certificate')
    if proof is not None:
        _validate_proof(proof, artifact.metadata, artifact.certificate.get('launch_facts', {}), grid)
    if module is not None:
        expected = mapping(proof) if proof is not None else {}
        if any(module.get_int_attr(attr) != expected.get(key) for attr, key in _FIELDS.items()):
            raise ContractError('CTA partition disagrees with the final TTGIR')
    return proof


def check_storage(proof, args):
    """Check actual allocation ranges, even for distinct aliasing handles."""
    def interval(index):
        try:
            storage = args[index].untyped_storage()
            begin = storage.data_ptr()
            size = storage.nbytes()
        except (IndexError, AttributeError, TypeError) as error:
            raise ContractError('CTA partition requires storage-backed pointers') from error
        if not begin or size <= 0:
            raise ContractError('CTA partition needs nonempty allocations')
        return begin, begin + size

    accesses = [interval(index) for index in proof['read_arguments']]
    for index in proof['write_arguments']:
        lo, hi = interval(index)
        if any(lo < stop and start < hi for start, stop in accesses):
            raise ContractError('CTA partition requires disjoint output allocations')
        accesses.append((lo, hi))
