"""Typed SSA for the single-function C550 TTGIR subset.

This reader consumes canonical TTGIR assembly directly. It checks the types
needed for dataflow, including shape changes, masks, and reduction regions.
It is not a general MLIR verifier. Unrecognized operations are errors.
"""
from dataclasses import dataclass, replace
from functools import lru_cache
from math import prod
import re


@dataclass(frozen=True)
class Layout:
    size: tuple[int, ...]
    threads: tuple[int, ...]
    warps: tuple[int, ...]
    order: tuple[int, ...]
    dim: int | None = None  # retained vectors describe the original blocked parent


@dataclass(frozen=True)
class Type:
    shape: tuple[int, ...]
    dtype: str
    pointer: bool = False
    layout: Layout | None = None


@dataclass(frozen=True)
class Op:
    index: int
    name: str
    result: str | None
    args: tuple[str, ...]
    type: Type | None
    axis: int | None
    combiner: str | None
    text: str


@dataclass(frozen=True)
class Program:
    warps: int
    lanes: int
    args: dict[str, Type]
    ops: tuple[Op, ...]
    types: dict[str, Type]


_ID = r'[\w.$-]+'
_SSA = '%' + _ID
_ALIAS = '#' + _ID
_DT = r'(?:f32|f16|bf16|i1|i8|i16|i32|i64)'
_ELEM = rf'(?:{_DT}|!tt\.ptr<{_DT}>)'
_ENC = rf'(?:{_ALIAS}|#ttg\.slice<\{{dim=(\d+),parent=({_ALIAS})\}}>)'
_TY = re.compile(rf'tensor<((?:\d+x)+)({_ELEM}),({_ENC})>')
_COMBINE = {'arith.addf', 'arith.mulf', 'arith.maximumf', 'arith.maxnumf', 'arith.minimumf', 'arith.minnumf'}
_BINARY = _COMBINE | {
    'arith.subf', 'arith.divf', 'arith.addi', 'arith.muli', 'arith.subi', 'arith.divui', 'arith.remsi', 'arith.andi',
    'arith.ori', 'arith.xori', 'arith.shli', 'arith.shrui', 'arith.shrsi'
}
_UNARY = {
    'math.exp', 'math.log', 'math.rsqrt', 'math.sqrt', 'math.absf', 'tt.rcpf', 'arith.negf', 'math.exp2', 'math.log2',
    'math.tanh'
}
_CAST = {'arith.extsi', 'arith.extui', 'arith.trunci', 'arith.sitofp', 'arith.extf', 'arith.truncf'}


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _match(pattern, text):
    m = re.fullmatch(pattern, text, flags=re.S)
    if not m:
        raise ValueError('unsupported TTGIR syntax: ' + text[:110])
    return m.groups()


def _clean(ir):
    _require(isinstance(ir, str), 'expected TTGIR text')
    # Discard location aliases and inline loc(...) with nested callsites.
    # Strings may themselves contain parentheses, comment markers or SSA names.
    ir = re.sub(r'(?m)^\s*#[\w.$-]+\s*=\s*loc\(.*$', '', ir)
    loc = r'(?<!\S)loc\s*\('
    token = r'"(?:[^"\\]|\\.)*"|//[^\n]*|' + loc + r'|[()]'
    chunks = []
    pos = depth = 0
    for m in re.finditer(token, ir):
        s = m[0]
        if depth:
            depth += (s == '(' or s.startswith('loc')) - (s == ')')
            if not depth:
                pos = m.end()
        elif s.startswith('loc') or s.startswith('//'):
            chunks.append(ir[pos:m.start()])
            pos = m.end()
            depth = int(s.startswith('loc'))
    _require(not depth, 'unterminated location')
    chunks.append(ir[pos:])
    return ''.join(chunks).strip()


def _elem(text):
    _require(re.fullmatch(_ELEM, text), 'unsupported scalar type: ' + text)
    return Type((), text[8:-1], True) if text.startswith('!tt.ptr<') else Type((), text)


def _header(ir):
    aliases, attrs, params, body = _match(
        rf'(.*?)\bmodule\s+attributes\s*\{{([^{{}}]*)\}}\s*\{{\s*'
        rf'tt\.func\s+(?:public\s+)?@{_ID}\s*\(([^()]*)\)\s*'
        rf'(?:attributes\s*\{{[^{{}}]*\}}\s*)?\{{(.*)\}}\s*\}}', _clean(ir))

    def attr(key):
        values = re.findall(rf'"?ttg\.{key}"?\s*=\s*(\d+)\s*:\s*i32\b', attrs)
        _require(len(values) == 1 and int(values[0]) > 0, 'missing or invalid ttg.' + key)
        return int(values[0])

    warps, lanes = attr('num-warps'), attr('threads-per-warp')
    _require(attr('num-ctas') == 1, 'multi-CTA layout')
    layouts = {}
    while aliases.strip():
        name, kind, fields, aliases = _match(
            rf'\s*({_ALIAS})\s*=\s*#ttg\.(blocked|slice)\s*<\s*\{{([^{{}}]*)\}}\s*>(.*)', aliases)
        _require(name not in layouts, 'duplicate layout ' + name)
        if kind == 'slice':
            dim, parent = _match(rf'\s*dim\s*=\s*(\d+)\s*,\s*parent\s*=\s*({_ALIAS})\s*', fields)
            source = layouts.get(parent)
            _require(source and source.dim is None and int(dim) < len(source.size), 'invalid slice parent')
            layouts[name] = replace(source, dim=int(dim))
            continue
        keys = ('sizePerThread', 'threadsPerWarp', 'warpsPerCTA', 'order')
        vectors = {}
        for item in re.split(r',\s*(?=[a-zA-Z])', fields.strip()):
            key, values = _match(r'(\w+)\s*=\s*\[\s*(\d+(?:\s*,\s*\d+)*)\s*\]', item.strip())
            _require(key in keys and key not in vectors, 'unknown or duplicate layout field')
            vectors[key] = tuple(map(int, values.split(',')))
        _require(len(vectors) == 4, 'incomplete blocked layout')
        layout = Layout(*(vectors[k] for k in keys))
        rank = len(layout.size)
        _require(
            rank in (1, 2) and all(len(v) == rank for v in vectors.values())
            and sorted(layout.order) == list(range(rank)) and all(n > 0 and not n & (n - 1)
                                                                  for n in layout.size + layout.threads + layout.warps)
            and prod(layout.threads) == lanes and prod(layout.warps) == warps, 'invalid blocked layout ' + name)
        layouts[name] = layout
    args = {}
    for item in re.split(r',\s*(?=%)', params.strip()) if params.strip() else ():
        name, typ = _match(rf'({_SSA})\s*:\s*({_ELEM})\s*(?:\{{[^{{}}]*\}})?', item.strip())
        _require(name not in args, 'duplicate parameter ' + name)
        args[name] = _elem(typ)
    return warps, lanes, layouts, args, body


def signature(ir):
    return _header(ir)[3]


def _type(text, layouts):
    if not text.startswith('tensor<'):
        return _elem(text)
    m = _TY.fullmatch(text)
    _require(m, 'unsupported tensor type: ' + text[:120])
    dims, dtype, alias, dim, parent = m.groups()
    shape = tuple(map(int, dims[:-1].split('x')))
    layout = layouts.get(parent or alias)
    _require(layout is not None, 'unknown layout ' + alias)
    if dim is not None:
        _require(layout.dim is None and int(dim) < len(layout.size), 'invalid slice dimension')
        layout = replace(layout, dim=int(dim))
    _require(min(shape) > 0 and len(shape) == len(layout.size) - (layout.dim is not None), 'layout rank mismatch')
    return replace(_elem(dtype), shape=shape, layout=layout)


def _reduce(text, types, ty):
    # A binary, side-effect-free reduction with two block-local SSA parameters.
    # Verify the yield, then represent the region by its combiner on the parent.
    # Legacy MLIR prints the axis attribute after the region.
    text = re.sub(rf'^\(\s*({_SSA})\s*\)\s*(\(\s*\{{.*?\}}\s*\))\s*(\{{\s*axis\s*=[^}}]*\}})', r'(\1) <\3> \2', text)
    src, axis, a, adt, b, bdt, c, kind, x, y, ct, ret, rt, inp, out = _match(
        rf'\(\s*({_SSA})\s*\)\s*<\s*\{{\s*axis\s*=\s*(\d+)\s*:\s*i32\s*\}}\s*>\s*'
        rf'\(\s*\{{\s*\^{_ID}\s*\(\s*({_SSA})\s*:\s*({_DT})\s*,\s*({_SSA})\s*:\s*({_DT})\s*\)\s*:\s*'
        rf'({_SSA})\s*=\s*([\w.]+)\s+({_SSA})\s*,\s*({_SSA})\s*:\s*({_DT})\s+'
        rf'tt\.reduce\.return\s+({_SSA})\s*:\s*({_DT})\s*\}}\s*\)\s*:\s*\((.*?)\)\s*->\s*(.+)', text)
    arg, result, axis = ty(inp), ty(out), int(axis)
    _require(types.get(src) == arg and not arg.pointer and axis < len(arg.shape), 'invalid reduction input or axis')
    _require(
        kind in _COMBINE and len({a, b, c}) == 3 and {a, b} == {x, y} and ret == c
        and adt == bdt == ct == rt == arg.dtype and not {a, b, c}.intersection(types), 'unsupported reduction body')
    dims = arg.shape[:axis] + arg.shape[axis + 1:]
    layout = replace(arg.layout, dim=axis) if dims else None
    _require(result == Type(dims, arg.dtype, layout=layout), 'invalid reduction type')
    return (src, ), result, axis, kind


def _ordinary(name, text, types, ty):
    """Return operands, result type and optional expanded dimension."""
    lhs, sep, rhs = text.rpartition(':')
    _require(sep, 'missing type on ' + name)
    lhs, rhs = lhs.strip(), rhs.strip()
    if name == 'arith.constant':
        typ = ty(rhs)
        value = _match(r'dense<([^<>]*)>', lhs)[0] if typ.shape else lhs
        _require(
            not typ.pointer
            and re.fullmatch(r'[-+]?(?:0x[\dA-Fa-f]+|\d+(?:\.\d*)?(?:[eE][-+]?\d+)?|true|false)', value),
            'invalid or non-splat constant')
        return (), typ, None
    if name == 'tt.get_program_id':
        _require(lhs == 'x' and ty(rhs) == Type((), 'i32'), 'only grid.x is supported')
        return (), ty(rhs), None
    if name == 'tt.make_range':
        bound = r'(?:start|end)\s*=\s*-?\d+\s*:\s*i32'
        _match(rf'\{{\s*{bound}\s*,\s*{bound}\s*\}}', lhs)
        bounds = dict(re.findall(r'(start|end)\s*=\s*(-?\d+)\s*:\s*i32', lhs))
        result = ty(rhs)
        _require(
            len(bounds) == 2 and result.dtype == 'i32'
            and result.shape == (int(bounds['end']) - int(bounds['start']), ), 'invalid range')
        return (), result, None
    axis = None
    if name == 'tt.expand_dims':
        lhs, axis = _match(rf'({_SSA})\s*\{{\s*axis\s*=\s*(\d+)\s*:\s*i32\s*\}}', lhs)
        axis = int(axis)
    if name in ('arith.cmpi', 'arith.cmpf'):
        pred, _, lhs = lhs.partition(',')
        allowed = ('eq ne slt sle sgt sge ult ule ugt uge'
                   if name == 'arith.cmpi' else 'oeq ogt oge olt ole one ord ueq ugt uge ult ule une uno')
        _require(pred.strip() in allowed.split(), 'unknown predicate')
    if name == 'tt.rcpf':
        lhs, = _match(r'\((.*?)\)', lhs)
    args = tuple(x.strip() for x in lhs.split(','))
    _require(all(a in types for a in args), 'invalid or undefined operand in ' + text[:90])
    inputs = tuple(types[a] for a in args)
    first = inputs[0]
    if name in _CAST or name in ('tt.splat', 'tt.broadcast', 'tt.expand_dims', 'ttg.convert_layout', 'tt.rcpf'):
        src, _, dst = rhs.partition(' to ' if name in _CAST else '->')
        if name == 'tt.rcpf':
            src, = _match(r'\((.*?)\)', src.strip())
        _require(inputs == (ty(src), ), 'source type mismatch on ' + name)
        result = ty(dst)
        same = result.dtype == first.dtype and result.pointer == first.pointer
        if name in _CAST:
            ok = not first.pointer and not result.pointer and replace(first, dtype=result.dtype) == result
            src_int, dst_int = first.dtype.startswith('i'), result.dtype.startswith('i')
            if name == 'arith.sitofp':
                ok = ok and src_int and not dst_int
            else:
                before, after = (int(t.dtype.lstrip('ibf')) for t in (first, result))
                ok = (ok and src_int == dst_int == (name not in ('arith.extf', 'arith.truncf'))
                      and (before > after if 'trunc' in name else before < after))
        elif name == 'tt.splat':
            ok = same and not first.shape and result.shape
        elif name == 'tt.broadcast':
            ok = same and first.layout == result.layout and len(first.shape) == len(result.shape) and all(
                d in (1, n) for d, n in zip(first.shape, result.shape))
        elif name == 'tt.expand_dims':
            ok = same and axis <= len(
                first.shape) and result.shape == first.shape[:axis] + (1, ) + first.shape[axis:] and (
                    first.layout == replace(result.layout, dim=axis))
        elif name == 'ttg.convert_layout':
            ok = same and result.shape == first.shape
        else:
            ok = first == result and not result.pointer
    elif name in ('tt.load', 'tt.store'):
        data = replace(first, pointer=False)
        mask = replace(data, dtype='i1')
        tails = ((data, ), (data, mask)) if name == 'tt.store' else ((), (mask, ), (mask, data))
        ok = first.pointer and ty(rhs) == first and inputs[1:] in tails
        result = first if name == 'tt.store' else data
    elif name in ('tt.addptr', 'arith.select'):
        # A second type follows the comma at the top level, outside tensor<>.
        pair = re.split(r',\s*(?=tensor<|!tt\.ptr<|(?:i\d+|bf16|f\d+)\s*$)', rhs)
        pair = tuple(map(ty, pair))
        if name == 'tt.addptr':
            ok = (len(inputs) == 2 and inputs == pair and first.pointer and inputs[1].dtype in ('i32', 'i64')
                  and inputs[1] == replace(first, dtype=inputs[1].dtype, pointer=False))
            result = first
        else:
            ok = (len(pair) == 2 and inputs == (*pair, pair[1]) and first == replace(pair[1], dtype='i1'))
            result = pair[-1]
    else:
        compare = name in ('arith.cmpi', 'arith.cmpf')
        arity = 1 if name in _UNARY else 2 if name in _BINARY or compare else 3 if name == 'math.fma' else 0
        _require(arity, 'unknown operation ' + name)
        integer = name.startswith('arith.') and name.endswith('i')
        ok = (not first.pointer and inputs == (ty(rhs), ) * arity and first.dtype.startswith('i') == integer)
        result = replace(first, dtype='i1') if compare else first
    _require(ok, 'operand or shape mismatch on ' + name)
    return args, result, axis


def _inline_once(body, types, ty, known):
    """Lower one typed, single-carried-value loop only if its trip count is one."""
    output, iv, lo, hi, step, acc, init, carry, index, region, yielded, yt = _match(
        rf'({_SSA})\s*=\s*scf\.for\s+({_SSA})\s*=\s*({_SSA})\s+to\s+({_SSA})\s+step\s+({_SSA})'
        rf'\s+iter_args\s*\(\s*({_SSA})\s*=\s*({_SSA})\s*\)\s*->\s*\((.*?)\)\s*:\s*({_DT})\s*\{{'
        rf'(.*?)\s*scf\.yield\s+({_SSA})\s*:\s*(.*?)\s*\}}\s*', body)
    _require(
        all(s in known and types.get(s) == ty(index) for s in (lo, hi, step))
        and 0 < known[hi] - known[lo] <= known[step], 'loop requires proven trip count one')
    _require(
        types.get(init) == ty(carry) == ty(yt) and len({iv, acc, output, yielded}) == 4
        and all(x not in types for x in (iv, acc, output, yielded)) and output not in re.findall(_SSA, region),
        'invalid loop arguments')
    mapping = {iv: lo, acc: init, yielded: output}
    return re.sub(_SSA, lambda m: mapping.get(m[0], m[0]), region), ty(carry)


def parse(ir, *, scalars=None):
    """Return checked top-level operations. Known integer actuals use %name or zero-based index."""
    warps, lanes, layouts, args, body = _header(ir)
    types, ops, known = args.copy(), [], {}
    _require(scalars is None or hasattr(scalars, 'get'), 'expected scalar bindings')
    supplied = scalars or {}
    for i, (arg, t) in enumerate(args.items()):
        value = supplied.get(arg, supplied.get(i))
        if type(value) is int and not t.pointer and t.dtype.startswith('i'):
            known[arg] = value

    @lru_cache(None)
    def ty(token):
        return _type(re.sub(r'\s+', '', token), layouts)

    def consume(body, nested=False):
        lines = body.splitlines()
        it = iter(enumerate(lines))
        for start, raw in it:
            line = raw.strip()
            if not line:
                continue
            _require(not ops or ops[-1].name != 'tt.return', 'operation after return')
            lhs, name, text = _match(rf'(?:({_SSA})\s*=\s*)?("[\w.]+"|[\w.]+)\s*(.*)', line)
            name = name.strip('"')
            _require((lhs is None) == (name in ('tt.store', 'tt.return', 'gpu.barrier')) and lhs not in types,
                     'invalid or duplicate result on ' + line[:80])
            axis = combiner = None
            if name == 'scf.for':
                _require(not nested, 'nested loop')
                region = [line]
                for _, part in it:
                    region.append(part)
                    if part.strip() == '}':
                        break
                original = set(types)
                inline, expected = _inline_once('\n'.join(region), types, ty, known)
                consume(inline, True)
                _require(types.get(lhs) == expected and ops[-1].result == lhs, 'invalid loop yield')
                outside = '\n'.join(lines[start + len(region):])
                _require(not (set(types) - original - {lhs}) & set(re.findall(_SSA, outside)),
                         'loop-local value escapes')
                continue
            if name == 'tt.reduce':
                parts = [text]
                if '->' not in text:
                    for _, part in it:
                        parts.append(part.strip())
                        if '->' in part:
                            break
                text = ' '.join(parts)
                line = lhs + ' = "tt.reduce"' + text
                operands, result, axis, combiner = _reduce(text, types, ty)
            elif name in ('gpu.barrier', 'tt.return'):
                _require(not text and not nested, 'unexpected terminator or barrier')
                operands, result = (), None
            else:
                operands, result, axis = _ordinary(name, text, types, ty)
            ops.append(Op(len(ops), name, lhs, operands, result, axis, combiner, line))
            if lhs is not None:
                types[lhs] = result
                if name == 'arith.constant' and not result.shape and result.dtype.startswith('i'):
                    known[lhs] = int(text.partition(':')[0].strip(), 0)

    consume(body)
    _require(ops and ops[-1].name == 'tt.return', 'expected final tt.return')
    return Program(warps, lanes, args, tuple(ops), types)
