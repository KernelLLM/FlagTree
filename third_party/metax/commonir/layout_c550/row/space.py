"""Enumerate layouts from a canonical TTGIR header and the main tensor type."""
from dataclasses import dataclass, replace
from math import prod
import re

from . import parser

# Geometry is an invariant of a single search. Changing the launch width
# requires a new TTGIR and a new search, even for the same logical tensor.
WARP_COUNTS = (1, 2, 4, 8)
LANE_SPLITS = (1, 2, 4, 8, 16, 32, 64)
VECTORS = (1, 2, 4)
HALF_VECTORS = (*VECTORS, 8)


@dataclass(frozen=True, order=True)
class Layout:
    v: int
    l: int
    u: int
    stats: str = 'none'


@dataclass(frozen=True)
class Space:
    tile: tuple
    second: str
    seed: Layout
    choices: tuple
    body: str
    newline: str
    warps: int = 4

    def render(self, choice):
        if choice not in self.choices:
            raise ValueError('layout outside the legal pool')
        return header(choice, self.second, len(self.tile), self.newline, self.warps) + self.body


def blocked(alias, size, threads, warps, order):
    fields = ('sizePerThread', 'threadsPerWarp', 'warpsPerCTA', 'order')
    values = (size, threads, warps, order)
    attrs = ', '.join(f'{k} = {v}' for k, v in zip(fields, values, strict=True))
    return alias + ' = #ttg.blocked<{' + attrs + '}>'


def _check_geometry(rank, second, warps):
    if type(warps) is not int or warps not in WARP_COUNTS:
        raise ValueError('expected 1, 2, 4 or 8 Wave64 warps')
    if rank not in (1, 2) or second not in ('none', 'row', 'column') or (rank == 1 and second != 'none'):
        raise ValueError('unsupported layout rank or auxiliary encoding')


def header(x, second, rank, nl, warps=4):
    """Render the blocked parent and optional statistic for a fixed CTA."""
    _check_geometry(rank, second, warps)
    if (type(x.v) is not int or x.v not in HALF_VECTORS or type(x.l) is not int or x.l not in LANE_SPLITS
            or type(x.u) is not int or x.u not in WARP_COUNTS or warps % x.u or (rank == 1 and (x.l, x.u) != (64, 1))
            or x.stats not in (('none', ) if second == 'none' else ('linear', 'slice'))):
        raise ValueError('invalid layout for the requested CTA')
    if rank == 1:
        return blocked('#blocked', [x.v], [64], [warps], [0]) + nl
    main = blocked('#blocked', [1, x.v], [64 // x.l, x.l], [warps // x.u, x.u], [1, 0])
    if second == 'none':
        return main + nl
    if second == 'row':
        aux = (blocked('#blocked1', [1], [64], [warps], [0])
               if x.stats == 'linear' else '#blocked1 = #ttg.slice<{dim = 1, parent = #blocked}>')
    else:
        aux = (blocked('#blocked1', [1, 1], [16, 4], [1, warps], [0, 1]) if x.stats == 'linear' else main.replace(
            '#blocked =', '#blocked1 ='))
    return main + nl + aux + nl


def layouts(tile, second='none', warps=4, *, item_bytes=4):
    """Enumerate full, unreplicated tiles in the input's warp geometry."""
    _check_geometry(len(tile), second, warps)
    if any(type(x) is not int or x < 1 for x in tile):
        raise ValueError('expected positive integer tile extents')
    if type(item_bytes) is not int or item_bytes not in (2, 4):
        raise ValueError('expected 2- or 4-byte elements')
    widths = HALF_VECTORS if item_bytes == 2 else VECTORS
    if len(tile) == 1:
        return tuple(Layout(v, 64, 1) for v in widths if tile[0] % (64 * warps * v) == 0)
    rows, cols = tile
    suffixes = ('none', ) if second == 'none' else ('linear', 'slice')
    return tuple(
        Layout(v, l, u, stats) for v in widths for l in LANE_SPLITS for u in WARP_COUNTS
        if warps % u == 0 and rows % ((64 // l) * (warps // u)) == 0 and cols % (v * l * u) == 0 for stats in suffixes)


def _fixed_column_reads(program, tile, main, aux):
    """A 1-D input keeps its own encoding up to a conversion into a column slice."""
    if len(tile) != 2 or aux.dim is not None or aux.threads != (64, ):
        return False
    reads = {
        op.result
        for op in program.ops
        if op.name == 'tt.load' and op.type.layout == aux and op.type.shape == (tile[1], )
    }
    if not reads:
        return False
    target = replace(main, dim=0)
    converted = set()
    for op in program.ops:
        if op.name in ('tt.store', 'ttg.convert_layout') and op.type.layout == aux:
            return False
        if op.name == 'tt.load' and op.type.layout == aux and op.result not in reads:
            return False
        if reads.intersection(op.args):
            if op.name != 'ttg.convert_layout' or op.type.layout != target:
                return False
            converted.add(op.args[0])
    return reads == converted


def from_ir(ir, *, shape, grid, scalars=None):
    if not isinstance(ir, str) or not ir.startswith('#blocked = '):
        raise ValueError('expected canonical #blocked as the first declaration')
    if (type(grid) is not int or grid < 1 or not isinstance(shape, (list, tuple)) or not shape
            or any(type(d) is not int or d < 1 for d in shape) or prod(shape) != grid * 1024):
        raise ValueError('expected one full 1024-element tile per CTA')
    program = parser.parse(ir, scalars=scalars)
    if program.lanes != 64 or program.warps not in WARP_COUNTS:
        raise ValueError('require 1, 2, 4 or 8 Wave64 warps')
    aliases = parser._header(ir)[2]
    if set(aliases) not in ({'#blocked'}, {'#blocked', '#blocked1'}):
        raise ValueError('additional encodings outside search domain')
    main = aliases['#blocked']
    loads = [op for op in program.ops if op.name == 'tt.load' and prod(op.type.shape) == 1024]
    if not loads or any(op.type.layout != main for op in loads):
        raise ValueError('cannot identify a unique primary load encoding')
    tile = loads[0].type.shape
    if any(op.type.shape != tile
           for op in loads) or tile not in ((1024, ), (4, 256), (8, 128), (16, 64), (32, 32), (64, 16)):
        raise ValueError('unsupported primary tile')
    if len(tile) == 2 and (len(shape) < 2 or shape[-1] != tile[1]):
        raise ValueError('require complete reduction rows')
    nl = '\r\n' if ir.split('\n', 1)[0].endswith('\r') else '\n'
    second = 'none'
    if '#blocked1' in aliases and not _fixed_column_reads(program, tile, main, aliases['#blocked1']):
        if tile != (16, 64):
            raise ValueError('unsupported secondary encoding tile')
        uses = ir.split(nl, 2)[-1]
        # Restrict auxiliary writes to rank-one row statistics or a projected
        # singleton column. Each case needs a different change of parent.
        if not re.search(r'ttg\.convert_layout .*#blocked1', uses):
            raise ValueError('unidentified auxiliary conversion')
        if re.search(r'tt\.store .*tensor<16x1x[^\n]*#blocked1>', uses):
            second = 'column'
        elif re.search(r'tt\.store .*tensor<16x![^\n]*#blocked1>', uses):
            second = 'row'
        else:
            raise ValueError('unidentified auxiliary write')
    # A 16-byte vector may contain eight elements only for a half-width
    # main transfer. Wider intermediates can use separate register groups.
    transfers = [op for op in program.ops if op.name in ('tt.load', 'tt.store') and op.type.layout == main]
    width = 2 if all(op.type.dtype in ('f16', 'bf16') for op in transfers) else 4
    choices = layouts(tile, second, program.warps, item_bytes=width)
    matches = [(x, header(x, second, len(tile), nl, program.warps)) for x in choices]
    found = [(x, h) for x, h in matches if ir.startswith(h)]
    if len(found) != 1:
        raise ValueError('header not in the canonical layout space')
    seed, prefix = found[0]
    return Space(tile, second, seed, choices, ir[len(prefix):], nl, program.warps)
