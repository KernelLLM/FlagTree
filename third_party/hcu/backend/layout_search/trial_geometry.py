"""Read-only geometry of verified trials, independent of code generation.

A site denotes a *value* port. Address/mask retagging and folded edge converts
should not be counted as new tensor movements. Equivalence, resource legality
and numerical agreement each require independent checks.
"""
from dataclasses import dataclass
from functools import cached_property, lru_cache
from math import prod

from .coordinates import integer_attribute
from .layout_encodings import parse_blocked, parse_linear, scalar_shared_order
from .physical_layout import PhysicalLayoutIndex
from .proposal import global_memory, role_ports
from .structural_graph import matrix_tile_capacity


@lru_cache(maxsize=4096)
def _blocked(encoding):
    return parse_blocked(encoding)


@lru_cache(maxsize=4096)
def _linear(encoding):
    return parse_linear(encoding)


@dataclass(frozen=True)
class Site:
    role: str
    shape: tuple
    bits: int
    axis: int | None
    vector: int
    broadcast: bool
    natural: str
    tiles: tuple
    terminal: bool
    from_matrix: bool | None = None
    argument: int | None = None
    region: tuple = ()
    contiguous: int = 0

    @property
    def size(self):
        return prod(self.shape)


def _site(op, role, port, terminal, from_matrix=None, region=()):
    shape = tuple(port['shape'])
    axis = integer_attribute(op.get('attributes', {}).get('axis'))
    access = op.get('memory_access') or {}
    contiguity = access.get('contiguity', ())
    width = 1
    run = 0
    broadcast = False
    if role in ('load-value', 'store-value') and len(contiguity) == len(shape):
        axis = max(range(len(shape)), key=lambda d: contiguity[d])
        limits = [access.get('instruction_limit', 1), contiguity[axis]]
        for name in ('alignment_elements', 'mask_run'):
            factors = access.get(name, ())
            if len(factors) == len(shape):
                limits.append(factors[axis])
        width = max(1, min(limits))
        varying = access.get('varying_axes', range(len(shape)))
        broadcast = any(n > 1 and i not in varying for i, n in enumerate(shape))
        if axis in varying:
            run = min(shape[axis], contiguity[axis])
    if axis is not None and not 0 <= axis < len(shape):
        axis = None
    return Site(role, shape, port.get('element_bits', 0), axis, width, broadcast,
                port['encoding'], matrix_tile_capacity(port), terminal, from_matrix,
                access.get('argument_index'), region, run)


@dataclass(frozen=True)
class Binding:
    site: Site
    encoding: str

    @property
    def layout(self):
        return _blocked(self.encoding)

    @property
    def changed(self):
        return self.encoding != self.site.natural

    @property
    def grain(self):
        """Length of the low, contiguous register prefix on the fast axis."""
        axis = self.site.axis
        if axis is None:
            return 1
        if layout := self.layout:
            if layout.order[0] == axis:
                return min(layout.size_per_thread[axis], self.site.shape[axis])
        elif linear := _linear(self.encoding):
            width = 1
            for row in linear.register:
                if len(row) != len(self.site.shape) or row[axis] != width or sum(row) != width:
                    break
                width *= 2
            return width
        return 1

    @cached_property
    def packet_span(self):
        """Contiguous elements from the low lane bits of a single instruction."""
        axis = self.site.axis
        if axis is None or not self.site.contiguous:
            return 0
        width = self.grain
        if width > self.site.vector:
            # The instruction splits before the next lane's first element.
            return self.site.vector
        if layout := self.layout:
            if layout.order[0] == axis:
                width *= layout.threads_per_warp[axis]
        elif linear := _linear(self.encoding):
            for bit in linear.lane:
                if len(bit) != len(self.site.shape) or bit[axis] != width or sum(bit) != width:
                    break
                width *= 2
        return min(width, self.site.contiguous)

    @property
    def replicas(self):
        """Nominal CTA overcoverage. Unknown layouts have no such estimate."""
        layout = self.layout
        if not layout:
            linear = _linear(self.encoding)
            if not linear:
                return None
            return 1 << sum(not any(bit) for bit in (*linear.register, *linear.lane, *linear.warp))
        return prod(max(1, (s*t*w + n - 1) // n) for n, s, t, w in zip(
            self.site.shape, layout.size_per_thread, layout.threads_per_warp, layout.warps_per_cta))

    @property
    def reduction(self):
        """Effective register, lane and wave extents on a reduction axis."""
        layout, dim = self.layout, self.site.axis
        if layout is None or dim is None:
            return None
        length = self.site.shape[dim]
        s = min(length, layout.size_per_thread[dim])
        t = min((length + s - 1) // s, layout.threads_per_warp[dim])
        w = min((length + s*t - 1) // (s*t), layout.warps_per_cta[dim])
        return s, t, w

    @cached_property
    def reduction_groups(self):
        """Parallel reduction participants for blocked or separable linear owners."""
        if blocked := self.reduction:
            return blocked[1:]
        axis = self.site.axis
        linear = _linear(self.encoding)
        if axis is None or not linear or linear.block:
            return None
        # Only independent coordinate bits admit a direct participant count.
        # Preserve unknown participation for XOR and overlapping axis bits.
        extent = self.site.shape[axis]
        seen = 0
        counts = []
        for level in (linear.register, linear.lane, linear.warp):
            count = 1
            for row in level:
                if len(row) != len(self.site.shape):
                    return None
                bit = row[axis]
                if not bit:
                    continue
                if bit < 0 or bit & (bit - 1) or row.count(0) != len(row) - 1 or seen & bit:
                    return None
                seen |= bit
                count *= 2
            counts.append(count)
        if seen + 1 == extent == prod(counts):
            return counts[1], counts[2]
        return None


@dataclass(frozen=True)
class Geometry:
    memory: tuple
    reductions: tuple
    matrices: tuple
    cuts: tuple
    replicated_transfer: int = 0
    strided_writes: tuple = ()
    accumulator_exchange: bool = False

    boundaries: tuple = ()
    protocols: tuple = ()

    @cached_property
    def feedback_sums(self):
        """Match a narrow read/update with sums on the same data path."""
        reads = {(b.site.argument, b.site.shape, b.site.region) for b in self.memory
                 if b.site.role == 'load-value' and b.site.argument is not None}
        writes = [b.site for b in self.memory if b.site.role == 'store-value'
                  and (b.site.argument, b.site.shape, b.site.region) in reads]
        axes = {(t.site.region, t.site.shape[t.site.axis]) for t in self.reductions
                if t.site.axis is not None and len(t.site.shape) > 1
                and any(w.region == t.site.region and w.shape == t.site.shape
                        and 0 < w.bits < t.site.bits for w in writes)}
        return tuple((b.reduction, b.replicas) for b in self.reductions
                     if len(b.site.shape) == 1 and (b.site.region, b.site.size) in axes)


def data_regions(operations):
    """Connect tensor data, keeping addresses and masks out of payload components."""
    parent = {op['id']: op['id'] for op in operations}

    def root(key):
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    owners = {}
    for op in operations:
        roles = op.get('semantic_roles', {})
        skip = {(r['side'], r['index']) for role in ('address', 'mask') for r in roles.get(role, ())}
        for side in ('operand', 'result'):
            for i, port in enumerate(op.get(side + 's', ())):
                value = port.get('value_id')
                if not value or not port.get('tensor') or (side, i) in skip:
                    continue
                first = owners.setdefault(value, op['id'])
                a, b = root(first), root(op['id'])
                if a != b:
                    parent[max(a, b)] = min(a, b)
    return {key: root(key) for key in parent}


def _exchange(source, target):
    """Classify proved ownership changes by the widest moving resource."""
    if source[0] != 'physical' or target[0] != 'physical' or source[1][0] != target[1][0]:
        return 'unknown'
    left, right = source[1][1], target[1][1]
    for idx, name in reversed(tuple(enumerate(('register', 'lane', 'wave', 'block')))):
        if left[idx] != right[idx]:
            return name
    return 'same'


def _terminal_loads(operations, definitions):
    """Trace a direct store backward, stopping at a collective or a region."""
    roots = [p['value_id'] for op in operations if global_memory(op)
             for _, p in role_ports(op, 'store-value')]
    index = {op['id']: op for op in operations}
    visited, loads = set(), set()
    while roots:
        value = roots.pop()
        if value in visited or value not in definitions:
            continue
        visited.add(value)
        op = index[definitions[value][0]]
        if global_memory(op):
            loads.add(op['id'])
        elif op['kind'] not in ('coupled-compute', 'reduction-input', 'hard-atomic') and not (
                op['name'].startswith('scf.') or op.get('semantic_roles', {}).get('scan-input')):
            roots.extend(p['value_id'] for p in op['operands'] if p.get('tensor'))
    return loads


def _loop_accumulators(operations, definitions):
    """Match a matrix result to its actual loop yield across an optional conversion."""
    index = {op['id']: op for op in operations}
    for op in operations:
        if op['name'] != 'scf.yield' or index.get(op.get('parent_id'), {}).get('name') != 'scf.for':
            continue
        for i, p in enumerate(op['operands']):
            src = definitions.get(p.get('value_id'))
            if not src:
                continue
            origin = index[src[0]]
            if origin['name'] == 'ttg.convert_layout' and len(origin['operands']) == 1:
                src = definitions.get(origin['operands'][0].get('value_id'))
                if not src:
                    continue
                origin = index[src[0]]
            if (origin.get('parent_id') == op['parent_id'] and
                    any(k[2] == src[2] for k, _ in role_ports(origin, 'mma-result'))):
                yield src, (op['id'], 'operands', i)


class Snapshot:
    """Index the immutable planning catalog once, before traversing trials."""

    def __init__(self, catalog, physical=None):
        self.physical = physical or PhysicalLayoutIndex(catalog)
        self.regions = data_regions(catalog['operations'])
        self.protocols = set()
        self.defaults = {(op['id'], side, index): port.get('encoding')
                         for op in catalog['operations'] for side in ('operands', 'results')
                         for index, port in enumerate(op[side])}
        self.sites = []
        self.edges = []
        self.plain_tiles = []
        self.loop = False
        definitions = {}
        for op in catalog['operations']:
            for i, port in enumerate(op['results']):
                if port.get('tensor'):
                    definitions[port['value_id']] = (op['id'], 'results', i)
        direct = _terminal_loads(catalog['operations'], definitions)
        self.carries = tuple(_loop_accumulators(catalog['operations'], definitions))
        owned = catalog.get('source_ownership', {}).get('owned_reductions')
        for op in catalog['operations']:
            region = self.regions[op['id']]
            if op['kind'] == 'hard-atomic' or op.get('semantic_roles', {}).get('scan-input'):
                self.protocols.add(region)
            self.loop |= op['name'] in ('scf.for', 'scf.while')
            if op['name'] == 'ttg.local_alloc' and len(op['results']) == 1:
                # Treat a transposed scalar writer with lane addresses
                # spaced a multiple of 128 bytes apart as a conflict risk.
                desc = op['results'][0]
                order = scalar_shared_order(desc.get('shared_encoding'))
                for (oid, side, i), port in role_ports(op, 'store-value'):
                    shape = port['shape']
                    if not order or len(shape) != 2 or shape != desc.get('shape'):
                        continue
                    pitch = shape[order[0]] * port.get('element_bits', 0)
                    if pitch and pitch % (128*8) == 0:
                        self.plain_tiles.append(((oid, side + 's', i), order[1]))
            roles = ('load-value', 'store-value') if global_memory(op) else ('reduce-input', 'mma-result')
            for role in roles:
                for (oid, side, index), port in role_ports(op, role):
                    if port.get('shape'):
                        terminal = role == 'store-value' or oid in direct
                        from_matrix = oid in owned if role == 'reduce-input' and owned is not None else None
                        site = _site(op, role, port, terminal, from_matrix, (region,))
                        self.sites.append((site, (oid, side + 's', index)))
                    # Coupled reduction operands have one ownership decision.
                    if role == 'reduce-input':
                        break
            skip = {r['index'] for role in ('address', 'mask') for r in
                    op.get('semantic_roles', {}).get(role, ()) if r['side'] == 'operand'}
            for i, port in enumerate(op['operands']):
                if i in skip or not port.get('tensor'):
                    continue
                src = definitions.get(port.get('value_id'))
                dst = (op['id'], 'operands', i)
                size = prod(port['shape'])
                if src:
                    self.edges.append((size, src, dst, port))
                if op['name'] == 'ttg.convert_layout':
                    self.edges.append((size, dst, (op['id'], 'results', 0), port))

    @cached_property
    def natural(self):
        return self.geometry()

    def geometry(self, specification=None):
        memory, reductions, matrices = [], [], []
        assignments = {row['id']: row for row in specification['operations']} if specification is not None else {}

        def encoding(ref):
            key, side, index = ref
            row = assignments.get(key)
            return row[side][index] if row is not None else self.defaults.get(ref)

        for site, ref in self.sites:
            port = Binding(site, encoding(ref) or site.natural)
            if site.role == 'reduce-input':
                reductions.append(port)
            elif site.role == 'mma-result':
                matrices.append(port)
            else:
                memory.append(port)
        cuts, boundaries = [], []
        replicated = 0
        for size, src, dst, port in self.edges:
            before, after = encoding(src), encoding(dst)
            if before == after:
                continue
            level = _exchange(self.physical.port_key(port, before), self.physical.port_key(port, after))
            if level == 'same':
                continue
            cuts.append(size)
            boundaries.append((src, dst, level, size * (port.get('element_bits') or 1)))
            # A zero wave basis replicates an intermediate across that
            # coordinate, even if there is just one conversion operation.
            for value in (before, after):
                linear = _linear(value)
                if linear and any(not any(bit) for bit in linear.warp):
                    replicated += size
                    break
        strided = []
        for ref, slow in self.plain_tiles:
            layout = _blocked(encoding(ref))
            if (layout and not layout.extra_fields and len(layout.order) == 2
                    and layout.order[0] == slow and layout.threads_per_warp[slow] >= 8):
                strided.append(ref[0])
        exchange = any(encoding(src) != encoding(dst) for src, dst in self.carries)
        return Geometry(tuple(memory), tuple(reductions), tuple(matrices), tuple(cuts), replicated,
                        tuple(strided), exchange, tuple(boundaries), tuple(sorted(self.protocols)))
