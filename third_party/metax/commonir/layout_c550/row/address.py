"""Interpret the integer SSA slice feeding TTGIR memory addresses and masks.

The interpreter deals in logical row-major coordinates. Warp and packet
ownership are applied later. Offsets are relative to distinct buffer arguments,
so no runtime base address is needed.
"""
from dataclasses import dataclass
from math import prod
import operator
import re

from .layout import broadcast


@dataclass(frozen=True, slots=True)
class Access:
    base: str
    offsets: tuple[int | None, ...]  # CTA-relative index order, buffer-relative bytes


@dataclass(frozen=True, slots=True)
class _Value:
    base: str | None
    data: tuple[int, ...]  # integer bits, or displacement in elements for pointers


_SIZE = {'f16': 2, 'bf16': 2, 'f32': 4, 'f64': 8, 'i8': 1, 'i16': 2, 'i32': 4, 'i64': 8}
_BINARY = {
    'arith.addi': operator.add, 'arith.subi': operator.sub, 'arith.muli': operator.mul, 'arith.andi': operator.and_,
    'arith.ori': operator.or_, 'arith.xori': operator.xor
}
_COMPARE = {
    'eq': operator.eq, 'ne': operator.ne, 'lt': operator.lt, 'le': operator.le, 'gt': operator.gt, 'ge': operator.ge
}


def _bits(dtype):
    if dtype not in {'i1', 'i8', 'i16', 'i32', 'i64'}:
        raise ValueError(f'expected integer address operand, got {dtype}')
    return int(dtype[1:])


def _signed(x, width):
    sign = 1 << (width - 1)
    return (x ^ sign) - sign


def _bindings(program, shape, scalars, *, infer_shape=True):
    """Default launch ABI: one flattened length, or ordered (rows, columns).

    A different scalar ABI (e.g. extra strides) requires explicit bindings.
    With infer_shape=False, even a lone integer is left unknown unless supplied.
    Positions start at zero and count pointers too. Names include the '%' sign.
    """
    names = tuple(program.args)
    ints = [k for k, t in program.args.items() if not t.pointer and t.dtype.startswith('i')]
    result = {}
    if infer_shape and len(ints) == 1:
        result[ints[0]] = prod(shape)
    elif infer_shape and len(ints) == 2 and len(shape) == 2:
        result.update(zip(ints, shape))
    if scalars is not None:
        if not hasattr(scalars, 'items'):
            raise ValueError('scalar bindings must be a mapping')
        supplied = set()
        for key, value in scalars.items():
            if type(key) is int and 0 <= key < len(names):
                key = names[key]
            if key not in ints or type(value) is not int or key in supplied:
                raise ValueError(f'invalid or duplicate integer binding {key!r}')
            result[key] = value
            supplied.add(key)
    for key, x in result.items():
        width = _bits(program.args[key].dtype)
        if not -(1 << (width - 1)) <= x < (1 << width):
            raise ValueError(f'argument {key} exceeds its integer width')
    return result


def _match(pattern, text):
    item = re.search(pattern, text)
    if not item:
        raise ValueError(f'unsupported address syntax: {text[:100]}')
    return item[1]


def _binary(op, left, right, width):
    pairs = zip(left, right, strict=True)
    name = op.name
    if name in _BINARY:
        return map(_BINARY[name], left, right)
    if name == 'arith.cmpi':
        predicate = _match(r'\bcmpi\s+(eq|ne|[su](?:lt|le|gt|ge))\s*,', op.text)
        compare = _COMPARE[predicate[-2:]]
        if predicate[0] == 's':
            return (compare(_signed(a, width), _signed(b, width)) for a, b in pairs)
        return (compare(a, b) for a, b in pairs)
    if name in ('arith.shli', 'arith.shrui', 'arith.shrsi'):
        if any(b >= width for b in right):
            raise ValueError('shift amount exceeds operand width')
        if name == 'arith.shrsi':
            return (_signed(a, width) >> b for a, b in pairs)
        return map(operator.lshift if name == 'arith.shli' else operator.rshift, left, right)
    if name in ('arith.divui', 'arith.remsi'):
        if not all(right):
            raise ValueError('zero divisor in address expression')
        if name == 'arith.divui':
            return map(operator.floordiv, left, right)

        def remainder(a, b):
            x, y = _signed(a, width), _signed(b, width)
            return (abs(x) % abs(y)) * (-1 if x < 0 else 1)

        return map(remainder, left, right)
    raise ValueError(f'unsupported integer operation {name}')


def _evaluate(op, types, values, pid):
    name, t = op.name, op.type
    args = [values[key] for key in op.args]
    inputs = [types[key] for key in op.args]
    n = prod(t.shape)
    if name == 'tt.splat':
        if inputs[0].shape:
            raise ValueError('expected scalar splat source')
        return _Value(args[0].base, args[0].data * n)
    if name == 'tt.broadcast':
        source = args[0]
        indices = broadcast(inputs[0].shape, t.shape)
        return _Value(source.base, tuple(source.data[i] for i in indices))
    if name in ('tt.expand_dims', 'ttg.convert_layout'):
        return args[0]
    if any(x.shape != t.shape for x in inputs):
        raise ValueError(f'shape mismatch in {name}')
    if name == 'tt.addptr':
        base, delta = args
        if base.base is None or delta.base is not None:
            raise ValueError('expected tt.addptr(pointer, integer)')
        width = _bits(inputs[1].dtype)
        return _Value(base.base, tuple(a + _signed(b, width) for a, b in zip(base.data, delta.data, strict=True)))
    if t.pointer or any(a.base is not None for a in args):
        raise ValueError(f'unsupported pointer operation {name}')
    mask = (1 << _bits(t.dtype)) - 1
    if name == 'arith.constant':
        raw = _match(r'\bconstant\s+(?:dense<)?([+-]?(?:0[xX][\da-fA-F]+|\d+)|true|false)(?=>?\s*:)', op.text)
        x = int(raw == 'true') if raw in ('true', 'false') else int(raw, 16 if 'x' in raw.lower() else 10)
        return _Value(None, (x & mask, ) * n)
    if name == 'tt.get_program_id':
        if not re.search(r'\bget_program_id\s+x\b', op.text):
            raise ValueError('only a one-dimensional x grid is supported')
        return _Value(None, (pid, ))
    if name == 'tt.make_range':
        first, last = (int(_match(rf'\b{k}\s*=\s*(-?\d+)', op.text)) for k in ('start', 'end'))
        if last - first != n:
            raise ValueError('range length differs from tensor size')
        data = range(first, last)
    elif name in ('arith.extsi', 'arith.extui', 'arith.trunci'):
        width = _bits(inputs[0].dtype)
        data = (_signed(x, width) for x in args[0].data) if name == 'arith.extsi' else args[0].data
    elif name == 'arith.select':
        data = (x if c else y for c, x, y in zip(*(a.data for a in args), strict=True))
    elif len(args) == 2:
        data = _binary(op, args[0].data, args[1].data, _bits(inputs[0].dtype))
    else:
        raise ValueError(f'unsupported data-dependent address or mask via {name}')
    return _Value(None, tuple(x & mask for x in data))


def _keys(op):
    """Only the address and optional mask, never the payload or masked-out fill."""
    i = 1 if op.name == 'tt.load' else 2
    return op.args[:1] + op.args[i:i + 1]


def addresses(program, *, shape, grid, pid=0, scalars=None):
    """Return one Access per static load/store in the specified CTA.

    An inactive element is None, including for partially masked vectors.
    No guess is made for values depending on data read from memory.
    """
    if (type(grid) is not int or type(pid) is not int or not 0 <= pid < grid or not isinstance(shape, (tuple, list))
            or not shape or any(type(d) is not int or d < 1 for d in shape)):
        raise ValueError('expected positive extents and a valid x-axis program ID')
    bindings = _bindings(program, shape, scalars)
    needed = set()
    for op in reversed(program.ops):
        if op.name in ('tt.load', 'tt.store'):
            if op.result in needed:
                raise ValueError(f'data-dependent address or mask via {op.result}')
            needed.update(_keys(op))
        elif op.result in needed:
            needed.update(op.args)
    values = {}
    for key, t in program.args.items():
        if key not in needed:
            continue
        if t.pointer:
            values[key] = _Value(key, (0, ))
        elif key in bindings:
            values[key] = _Value(None, (bindings[key] & ((1 << _bits(t.dtype)) - 1), ))
        else:
            raise ValueError(f'provide an integer launch binding for {key}')
    result = {}
    for op in program.ops:
        if op.name in ('tt.load', 'tt.store'):
            key, *mask = _keys(op)
            p = values[key]
            t = program.types[key]
            if p.base is None or t.dtype not in _SIZE:
                raise ValueError(f'unsupported memory operand {key}')
            scale = _SIZE[t.dtype]
            valid = values[mask[0]].data if mask else (1, ) * len(p.data)
            if mask and (program.types[mask[0]].dtype != 'i1' or program.types[mask[0]].shape != t.shape):
                raise ValueError('memory predicate must be a matching i1 mask')
            result[op.index] = Access(p.base,
                                      tuple(a * scale if keep else None for a, keep in zip(p.data, valid, strict=True)))
        elif op.result in needed:
            v = _evaluate(op, program.types, values, pid)
            if len(v.data) != prod(op.type.shape) or op.type.pointer != (v.base is not None):
                raise ValueError(f'inconsistent address type at {op.result}')
            values[op.result] = v
    return result
