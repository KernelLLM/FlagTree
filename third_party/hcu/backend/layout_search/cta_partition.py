"""Partition independent matrix outputs on underfilled launches.

Keep the original grid in the caller contract. A tile index may use only an
axis whose logical extent is one. The scored TTGIR, lowering certificate and
selected launch must all name the same physical extent.
"""
from collections import Counter
import json
from math import prod

from .contracts import ContractError, identity


# Fill up to one CTA per gfx936 CU. Limit operand replication when
# populating a sparse launch would otherwise split a tile too far.
COMPUTE_UNITS = 80
MAX_TILES = 8
MODE = 'cta-tiles'
AXIS = 'hcu.layout.grid_axis'
TILES = 'hcu.layout.grid_tiles'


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


def record(compiler, module, proof, before):
    compiler.structural_source_ir = before
    compiler.structural_ttir = module.str()
    compiler.structural_proof = {
        'schema': 'hcu-layout-cta-tiles.v2', 'partition': proof,
        'transformed_fingerprint': identity((proof, compiler.structural_ttir)),
    }


def annotate(compiler, module, metadata, certificate):
    proof = compiler.structural_proof['partition']
    builder = compiler.ir.builder(module.context)
    module.set_attr(AXIS, builder.get_int32_attr(proof['grid_axis']))
    module.set_attr(TILES, builder.get_int32_attr(proof['tiles']))
    metadata['layout_partition'] = certificate['layout_partition'] = proof


def validated(artifact, grid, *, module=None):
    proof = artifact.certificate.get('layout_partition')
    if proof != artifact.metadata.get('layout_partition'):
        raise ContractError('Inconsistent CTA partition certificate')
    if module is not None:
        stored = (module.get_int_attr(AXIS), module.get_int_attr(TILES))
        if stored != ((proof['grid_axis'], proof['tiles']) if proof else (None, None)):
            raise ContractError('CTA partition disagrees with the final TTGIR')
    if proof is None:
        return None
    axis, count = proof['grid_axis'], proof['tiles']
    origin = proof['logical_grid']
    facts = artifact.certificate.get('launch_facts', {})
    writes, reads = proof['write_arguments'], proof['read_arguments']
    if (origin != facts.get('grid') or (grid is not None and list(grid) != origin)
            or type(axis) is not int or not 0 <= axis < 3 or origin[axis] != 1
            or type(count) is not int or count not in (2, 4, 8)
            or artifact.metadata.get('num_warps') != proof['waves']
            or not reads or not writes or set(reads).intersection(writes)
            or len(set(writes)) != len(writes) or not set(writes) <= set(facts.get('distinct_arguments', ()))):
        raise ContractError('CTA partition has no matching launch proof')
    return proof


def physical_grid(proof, grid):
    grid = tuple(grid) + (1,) * (3 - len(grid))
    if grid != tuple(proof['logical_grid']):
        raise ContractError('CTA partition requires the exact logical grid')
    result = list(grid)
    result[proof['grid_axis']] = proof['tiles']
    return tuple(result)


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
