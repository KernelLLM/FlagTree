"""Lower typed TTGIR operations to a single graph of SIMD events and windows."""
from collections import defaultdict
from dataclasses import dataclass
from math import prod

from .engine import Event
from . import prices
from .address import addresses
from .layout import broadcast, bundles, geometry, masks, slots
from .parser import parse

_WIDTH = {'f32': 4, 'f16': 2, 'bf16': 2}
_ALU = {
    'arith.addf': 'add', 'arith.subf': 'sub', 'arith.mulf': 'mul', 'arith.divf': 'div', 'arith.extf': 'extf',
    'arith.truncf': 'truncf', 'arith.sitofp': 'sitofp', 'arith.select': 'select', 'arith.cmpf': 'cmp', 'arith.negf':
    'neg', 'arith.maxnumf': 'max', 'arith.maximumf': 'max', 'arith.minimumf': 'min', 'arith.minnumf': 'min', 'math.fma':
    'fma', 'math.absf': 'abs', 'math.exp': 'exp', 'math.exp2': 'exp', 'math.log': 'log', 'math.log2': 'log',
    'math.sqrt': 'sqrt', 'math.rsqrt': 'rsqrt', 'tt.rcpf': 'div', 'math.tanh': 'tanh'
}


@dataclass(frozen=True)
class Packet:
    direction: str
    base: str
    dtype: str
    warp: int
    vector: int
    indices: tuple
    masks64: tuple
    masks128: tuple


@dataclass
class Graph:
    program: object
    grid: int
    accesses: dict
    # Operation-level SSA includes address, predicate, view and value edges.
    parents: tuple
    events: tuple
    origin: tuple  # event -> defining op.index
    packets: dict  # event -> Packet
    windows: dict  # (op, buffer, scale, index) -> coverage event
    split: bool
    reductions: int


def dependencies(program):
    defs, parents = {}, []
    gate = None
    for op in program.ops:
        incoming = [defs[a] for a in op.args if a in defs]
        if gate is not None:
            incoming.append(gate)
        if op.name == 'gpu.barrier':
            incoming.extend(range(0 if gate is None else gate, op.index))
            gate = op.index
        if op.result:
            defs[op.result] = op.index
        parents.append(tuple(dict.fromkeys(incoming)))
    return tuple(parents)


class Builder:

    def __init__(self, program, grid, access, *, width_limits=None):
        self.program, self.grid, self.access = program, grid, access
        # The normal graph still uses runtime offsets. An optional, tighter
        # per-op compile-time bound must also split dependencies and windows.
        self.width_limits = {} if width_limits is None else dict(width_limits)
        if self.width_limits.keys() - access.keys():
            raise ValueError('width limit on a non-memory operation')
        if any(type(v) is not int or v not in (1, 2, 4, 8) for v in self.width_limits.values()):
            raise ValueError('invalid packet width limit')
        self.warps = tuple(range(program.warps))
        self.events, self.origin = [], []
        self.values, self.packets = {}, {}
        self.gate, self.reuse = (), ()
        self.written = set()
        self.read = {a.base for i, a in access.items() if program.ops[i].name == 'tt.load'}

    def emit(self, kind, port, w, parents, price):
        idx = len(self.events)
        src = tuple(dict.fromkeys((*parents, *self.gate)))
        self.events.append(Event(kind, port, (w, ) if type(w) is int else w, src, *price))
        self.origin.append(self.op.index)
        return idx

    def alu(self, kind, w, parents):
        return self.emit(kind, 'alu', w, parents, prices.alu(kind))

    def values_for(self, arg, ids, w):
        # Each logical value may be replicated on several warps. A use in
        # the same warp takes the local copy. Never join unrelated replicas.
        if arg not in self.values:
            return ()
        values = self.values[arg]
        src = {}
        for i in ids:
            choices = values[i]
            if choices:
                if w not in choices:
                    raise ValueError(f'operand {arg} requires a layout conversion')
                src[choices[w]] = None
        return tuple(src)

    def memory(self, op):
        store = op.name == 'tt.store'
        t = self.program.types[op.args[0]]
        width = _WIDTH.get(t.dtype)
        if not width:
            raise ValueError(f'unsupported storage {t.dtype}')
        access = self.access[op.index]
        if store and access.base in self.read:
            raise ValueError('read/write alias on the same pointer')
        values = [{} for _ in access.offsets]
        _, threads, _, order = geometry(t)
        for w, ids, vector in bundles(t, len(self.warps), access.offsets, width, store,
                                      width_limit=self.width_limits.get(op.index)):
            active = tuple(i for i in ids if access.offsets[i] is not None)
            if not active:
                continue
            locations = tuple(access.offsets[i] for i in active)
            if store:
                for offset in locations:
                    key = access.base, offset
                    if key in self.written:
                        raise ValueError('overlapping output writes')
                    self.written.add(key)
            span = vector * width * (threads[order[0]] if order else 1)
            price = prices.memory(len(set(locations)) * width, vector, span)
            incoming = self.values_for(op.args[1], active, w) if store else ()
            idx = self.emit('y' if store else 'x', 'memory', w, incoming, (price, price))
            self.packets[idx] = Packet('store' if store else 'load', access.base, t.dtype, w, vector, active,
                                       masks(locations, width, 64), masks(locations, width, 128))
            if not store:
                for i in active:
                    values[i][w] = idx
        if not store:
            if len(op.args) == 3 and op.args[2] in self.values:
                for i, offset in enumerate(access.offsets):
                    if offset is None:
                        values[i] = self.values[op.args[2]][i]
            self.values[op.result] = values

    def convert(self, op):
        arg, = op.args
        t = self.program.types[arg]
        if arg not in self.values:
            return
        if t.layout == op.type.layout:
            self.values[op.result] = self.values[arg]
            return
        source = self.values[arg]
        out = [{} for _ in source]
        moves, shared = [], {}
        for slot in slots(op.type, len(self.warps)):
            w = slot.warp
            local, remote = set(), set()
            for i in slot.ids:
                if not source[i]:
                    continue
                if w in source[i]:
                    local.add(source[i][w])
                else:
                    owner = min(source[i])
                    key = owner, source[i][owner]
                    if key not in shared:
                        shared[key] = self.emit('layout_st', 'exchange', owner, [key[1]], prices.SCRATCH)
                    remote.add(shared[key])
            moves.append((slot, local, remote))
        if shared:
            fence = self.emit('barrier', 'sync', self.warps, shared.values(), (0., 0.))
        for slot, local, remote in moves:
            if remote:
                node = self.emit('layout_ld', 'exchange', slot.warp, [*local, *remote, fence], prices.SCRATCH)
            else:
                node = self.emit('shuffle', 'exchange', slot.warp, sorted(local), prices.PERM)
            for i in slot.ids:
                out[i][slot.warp] = node
        self.values[op.result] = out

    def reduce(self, op):
        arg, = op.args
        t = self.program.types[arg]
        a = op.axis
        size, threads, _, _ = geometry(t)
        count = t.shape[a]
        block = prod(t.shape[a + 1:])
        lanes = min(threads[a], (count + size[a] - 1) // size[a])
        kind = _ALU[op.combiner]
        groups = defaultdict(lambda: defaultdict(list))
        for slot in slots(t, len(self.warps)):
            # SIMD lanes reducing the same set of outputs share a tree.
            ids = tuple(sorted({i // (block * count) * block + i % block for i in slot.ids}))
            groups[ids][slot.warp].append(slot)
        out = [{} for _ in range(prod(op.type.shape))]
        merge = []
        for ids, by_warp in groups.items():
            unique = {}
            for w, parts in by_warp.items():
                inputs = [self.values_for(arg, p.ids, w) for p in parts]
                parents = inputs[0]
                for other in inputs[1:]:
                    parents = (self.alu('local_' + kind, w, (*parents, *other)), )
                for _ in range((lanes - 1).bit_length()):
                    perm = self.emit('permute', 'exchange', w, parents, prices.PERM)
                    parents = (self.alu(kind, w, (*parents, perm)), )
                if not parents:
                    parents = (self.emit('identity', 'view', w, (), (0., 0.)), )
                if len(parents) != 1:
                    raise ValueError('ambiguous reduction input')
                indices = frozenset(i for p in parts for i in p.ids)
                unique.setdefault(indices, []).append((w, parents[0]))
            # Identical inputs in different warps are copies, not extra terms.
            if len(unique) == 1:
                for i in ids:
                    out[i].update(next(iter(unique.values())))
                continue
            if len({len(v) for v in unique.values()}) != 1:
                raise ValueError('asymmetric reduction replication')
            merge.extend((ids, peers) for peers in zip(*unique.values()))
        if merge:
            self.merge(merge, kind, out)
        if any(not sources for sources in out):
            raise ValueError('missing reduction outputs')
        self.values[op.result] = out

    def merge(self, merge, kind, out):
        partial = []
        if self.reuse:
            self.reuse = (self.emit('barrier', 'sync', self.warps, self.reuse, (0., 0.)), )
        for _, peers in merge:
            for w, src in peers:
                partial.append(self.emit('partial_st', 'exchange', w, (src, *self.reuse), prices.SCRATCH))
        gate = self.emit('barrier', 'sync', self.warps, partial, (0., 0.))
        # Retain the packed inter-warp exchange model for multiple local rows.
        work = {}
        for _, peers in merge:
            for w, _ in peers:
                if w not in work:
                    work[w] = self.emit('packed_ld', 'exchange', w, [gate], prices.SCRATCH)
        for _ in range((max(len(p) for _, p in merge) - 1).bit_length()):
            for w, src in work.items():
                perm = self.emit('packed_perm', 'exchange', w, [src], prices.PERM)
                work[w] = self.alu('merge_' + kind, w, [src, perm])
        done = [self.emit('packed_st', 'exchange', w, [i], prices.SCRATCH) for w, i in work.items()]
        gate = self.emit('barrier', 'sync', self.warps, done, (0., 0.))
        reuse = []
        for ids, peers in merge:
            for w, _ in peers:
                idx = self.emit('result_ld', 'exchange', w, [gate], prices.SCRATCH)
                reuse.append(idx)
                for i in ids:
                    out[i][w] = idx
        self.reuse = tuple(reuse)

    def lower(self, op):
        name, t = op.name, op.type
        if name in ('tt.load', 'tt.store'):
            self.memory(op)
        elif name == 'gpu.barrier':
            start = self.gate[0] + 1 if self.gate else 0
            self.gate = (self.emit('barrier', 'sync', self.warps, range(start, len(self.events)), (0., 0.)), )
        elif name == 'tt.reduce':
            self.reduce(op)
        elif name == 'ttg.convert_layout':
            self.convert(op)
        elif name in ('tt.splat', 'tt.expand_dims', 'tt.broadcast'):
            arg, = op.args
            if arg in self.values:
                src = self.values[arg]
                if name == 'tt.expand_dims':
                    self.values[op.result] = src
                else:
                    self.values[op.result] = [src[i] for i in broadcast(self.program.types[arg].shape, t.shape)]
        elif name in _ALU:
            out = [{} for _ in range(prod(t.shape))]
            for slot in slots(t, len(self.warps)):
                args = [j for arg in op.args for j in self.values_for(arg, slot.ids, slot.warp)]
                idx = self.alu(_ALU[name], slot.warp, args)
                for i in slot.ids:
                    out[i][slot.warp] = idx
            self.values[op.result] = out
        elif any(arg in self.values for arg in op.args):
            raise ValueError(f'unmodeled data dependency in {name}')

    def finish(self):
        for op in self.program.ops:
            self.op = op
            self.lower(op)
        reads, stores = [], []
        parents = defaultdict(list)
        for i, p in self.packets.items():
            op = self.origin[i]
            (reads if p.direction == 'load' else stores).append(op)
            for scale, views in ((64, p.masks64), (128, p.masks128)):
                for window, _ in views:
                    parents[op, p.base, scale, window].append(i)
        if not stores:
            raise ValueError('no active global stores')
        windows = {}
        self.gate = ()
        for key, ids in parents.items():
            self.op = self.program.ops[key[0]]
            warps = tuple(sorted({self.packets[i].warp for i in ids}))
            windows[key] = self.emit('covered', 'observe', warps, ids, (0., 0.))
        split = bool(reads) and any(op.name == 'gpu.barrier' and max(reads) < op.index < min(stores)
                                    for op in self.program.ops)
        return Graph(self.program, self.grid, self.access, dependencies(self.program), tuple(self.events),
                     tuple(self.origin), self.packets, windows, split,
                     sum(op.name == 'tt.reduce' for op in self.program.ops))


def prepare(ir, *, shape, grid, device='C550', alignment=128, disjoint=True, scalars=None, pid=0):
    """Check the launch and typed SSA before requiring concrete addresses."""
    if (device != 'C550' or type(alignment) is not int or alignment <= 0 or alignment % 128 or disjoint is not True
            or type(grid) is not int or grid < 1 or not isinstance(shape, (list, tuple)) or not shape
            or any(type(d) is not int or d < 1 for d in shape) or type(pid) is not int or not 0 <= pid < grid):
        raise ValueError('require C550, positive shape/grid, disjoint and 128 B aligned buffers')
    if scalars is not None and not isinstance(scalars, dict):
        raise ValueError('scalars must be a dictionary')
    program = parse(ir, scalars=scalars)
    if program.lanes != 64 or not 1 <= program.warps <= 16:
        raise ValueError('require 64 lanes per warp and 1 to 16 warps')
    if any(prod(t.shape) > 65536 for t in program.types.values()):
        raise ValueError('CTA tensor too large')
    return program


def build(ir, *, shape, grid, device='C550', alignment=128, disjoint=True, scalars=None, pid=0):
    program = prepare(ir, shape=shape, grid=grid, device=device, alignment=alignment, disjoint=disjoint,
                      scalars=scalars, pid=pid)
    access = addresses(program, shape=shape, grid=grid, pid=pid, scalars=scalars)
    return Builder(program, grid, access).finish()
