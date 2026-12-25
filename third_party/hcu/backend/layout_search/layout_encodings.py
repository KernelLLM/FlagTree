"""Strict printers and parsers for the native layout-encoding grammar.

The Python side never interprets layout semantics; it only composes and
decomposes the textual attribute forms the native engine already validates.
Every parser returns ``None`` for a non-matching string instead of guessing,
so unknown encodings stay opaque everywhere else in the search.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


def _ints(text):
    return tuple(int(value) for value in re.findall(r'-?\d+', text))


def scalar_shared_order(encoding):
    """Return the address order only for a plain two-dimensional LDS tile."""
    if not isinstance(encoding, str):
        return
    match = re.fullmatch(r'#ttg\.swizzled_shared<\{vec = 1, perPhase = 1, maxPhase = 1, '
                         r'order = \[([01]), ([01])\]\}>', encoding)
    if match and match[1] != match[2]:
        return int(match[1]), int(match[2])


@dataclass(frozen=True)
class BlockedSpec:
    size_per_thread: tuple[int, ...]
    threads_per_warp: tuple[int, ...]
    warps_per_cta: tuple[int, ...]
    order: tuple[int, ...]
    extra_fields: str = ''


@dataclass(frozen=True)
class LinearSpec:
    register: tuple[tuple[int, ...], ...]
    lane: tuple[tuple[int, ...], ...]
    warp: tuple[tuple[int, ...], ...]
    block: tuple[tuple[int, ...], ...]


@dataclass(frozen=True)
class MfmaSpec:
    version: int
    warps_per_cta: tuple[int, ...]
    instr_shape: tuple[int, ...]
    transposed: bool
    mmac_layout: int
    extra_fields: str = ''


@dataclass(frozen=True)
class DotOperandSpec:
    op_idx: int
    parent: MfmaSpec
    k_width: int


@dataclass(frozen=True)
class SliceSpec:
    dim: int
    parent: BlockedSpec | LinearSpec | MfmaSpec | SliceSpec


def blocked_encoding(spec: BlockedSpec) -> str:
    rank = len(spec.size_per_thread)
    if not (len(spec.threads_per_warp) == len(spec.warps_per_cta) ==
            len(spec.order) == rank) or rank < 1:
        raise ValueError('Blocked layout requires one entry per axis')
    if sorted(spec.order) != list(range(rank)):
        raise ValueError('Blocked order must be an axis permutation')
    def vectors(values):
        return '[' + ', '.join(str(value) for value in values) + ']'
    return (f'#ttg.blocked<{{sizePerThread = {vectors(spec.size_per_thread)}, '
            f'threadsPerWarp = {vectors(spec.threads_per_warp)}, '
            f'warpsPerCTA = {vectors(spec.warps_per_cta)}, '
            f'order = {vectors(spec.order)}{spec.extra_fields}}}>')


def parse_blocked(encoding):
    if not isinstance(encoding, str) or not encoding.startswith('#ttg.blocked<{'):
        return None
    end = re.search(r'\border = \[[^]]*\]', encoding)
    if end is None or not encoding.endswith('}>'):
        return None
    fields = dict(re.findall(r'(\w+) = (\[[^]]*\])', encoding[:end.end()]))
    try:
        spec = BlockedSpec(_ints(fields['sizePerThread']), _ints(fields['threadsPerWarp']),
                           _ints(fields['warpsPerCTA']), _ints(fields['order']), encoding[end.end():-2])
    except KeyError:
        return None
    rank = len(spec.size_per_thread)
    if not rank or len(spec.threads_per_warp) != rank or len(spec.warps_per_cta) != rank \
            or len(spec.order) != rank or sorted(spec.order) != list(range(rank)):
        return None
    return spec


def linear_encoding(spec: LinearSpec) -> str:
    def matrix(vectors):
        if not vectors:
            return '[]'
        return '[' + ', '.join('[' + ', '.join(str(v) for v in vector) + ']'
                               for vector in vectors) + ']'
    return (f'#ttg.linear<{{register = {matrix(spec.register)}, '
            f'lane = {matrix(spec.lane)}, warp = {matrix(spec.warp)}, '
            f'block = {matrix(spec.block)}}}>')


def parse_linear(encoding):
    if not isinstance(encoding, str) or not encoding.startswith('#ttg.linear<{'):
        return None
    def vectors(name):
        rows = re.search(name + r' = \[(.*?)\]\s*(?:,\s*\w+ =|\}\s*>\s*$)', encoding, re.S)
        if not rows or not rows.group(1).strip():
            return ()
        return tuple(tuple(_ints(row)) for row in re.findall(r'\[([^]]*)\]', rows.group(1)))
    try:
        spec = LinearSpec(vectors('register'), vectors('lane'), vectors('warp'), vectors('block'))
    except ValueError:
        return None
    if any(len(set(len(vector) for vector in level)) > 1 for level in
           (spec.register, spec.lane, spec.warp, spec.block) if level):
        return None
    return spec


def mfma_encoding(spec: MfmaSpec) -> str:
    if len(spec.warps_per_cta) != 2:
        raise ValueError('MFMA warp factorizations are two-dimensional')
    return (f'#ttg.amd_mfma<{{version = {spec.version}, '
            f'warpsPerCTA = [{spec.warps_per_cta[0]}, {spec.warps_per_cta[1]}], '
            f'instrShape = [' + ', '.join(str(n) for n in spec.instr_shape) + f'], '
            f'isTransposed = {"true" if spec.transposed else "false"}, '
            f'mmacLayout = {spec.mmac_layout}{spec.extra_fields}}}>')


def parse_mfma(encoding):
    if not isinstance(encoding, str) or not encoding.startswith('#ttg.amd_mfma<{'):
        return None
    version = re.search(r'version = (\d+)', encoding)
    warps = re.search(r'warpsPerCTA = \[([^]]*)\]', encoding)
    shape = re.search(r'instrShape = \[([^]]*)\]', encoding)
    transposed = re.search(r'isTransposed = (true|false)', encoding)
    mmac = re.search(r'mmacLayout = (\d+)', encoding)
    if not (version and warps and shape and transposed and mmac):
        return None
    try:
        return MfmaSpec(int(version.group(1)), _ints(warps.group(1)), _ints(shape.group(1)),
                        transposed.group(1) == 'true', int(mmac.group(1)), encoding[mmac.end():-2])
    except ValueError:
        return None


def dot_operand_encoding(spec: DotOperandSpec) -> str:
    return (f'#ttg.dot_op<{{opIdx = {spec.op_idx}, parent = {mfma_encoding(spec.parent)}, '
            f'kWidth = {spec.k_width}}}>')


def parse_dot_operand(encoding):
    if not isinstance(encoding, str) or not encoding.startswith('#ttg.dot_op<{'):
        return None
    op_idx = re.search(r'opIdx = (\d+)', encoding)
    k_width = re.search(r'kWidth = (\d+)', encoding)
    parent = re.search(r'parent = (#ttg\.amd_mfma<\{.*?\}>)', encoding, re.S)
    if not (op_idx and k_width and parent):
        return None
    parsed = parse_mfma(parent.group(1))
    if parsed is None:
        return None
    return DotOperandSpec(int(op_idx.group(1)), parsed, int(k_width.group(1)))


def slice_encoding(spec: SliceSpec) -> str:
    printers = {BlockedSpec: blocked_encoding, LinearSpec: linear_encoding, MfmaSpec: mfma_encoding,
                SliceSpec: slice_encoding}
    parent = printers[type(spec.parent)](spec.parent)
    return f'#ttg.slice<{{dim = {spec.dim}, parent = {parent}}}>'


def parse_slice(encoding):
    if not isinstance(encoding, str) or not encoding.startswith('#ttg.slice<{'):
        return None
    dim = re.search(r'dim = (\d+)', encoding)
    parent = re.search(r'parent = (#ttg\.\w+<\{.*?\}>)\}>\s*$', encoding, re.S)
    if not (dim and parent):
        return None
    parsed = (parse_blocked(parent.group(1)) or parse_linear(parent.group(1)) or
              parse_mfma(parent.group(1)) or parse_slice(parent.group(1)))
    if parsed is None:
        return None
    return SliceSpec(int(dim.group(1)), parsed)


def is_power_of_two(n):
    return type(n) is int and n > 0 and n & (n - 1) == 0


def axis_bits(extent) -> int:
    """Bits of the power-of-two padded coverage of one axis extent."""
    if not isinstance(extent, int) or extent < 1:
        raise ValueError('Axis extents must be positive integers')
    bits = max(extent - 1, 0).bit_length()
    return bits


def log2_exact(value) -> int:
    if not isinstance(value, int) or value < 1 or value & (value - 1):
        raise ValueError('Expected a positive power of two')
    return value.bit_length() - 1
