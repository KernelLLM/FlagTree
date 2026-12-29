"""Physical objectives for choosing roots within one planning snapshot.

These are search preferences. Unknown transfers and pressure estimates cannot
certify equivalence, resource legality, or numerical validity.
"""
from dataclasses import dataclass
from functools import cached_property
from math import prod

from .layout_encodings import parse_mfma
from .loop_variants import MATRIX_MODES
from .trial_geometry import Binding, Geometry

OBJECTIVES = ('transactions', 'parallelism', 'exchange', 'registers')
GOALS = ('control', 'memory', 'record', 'collective', 'matrix', 'handoff', 'shared', 'state')
VGPR_WORDS_PER_CU = 196608
WAVES_PER_CU = 40


def _ceil(n, d):
    return (n + d - 1) // d


def _matrix_copies(binding):
    layout = parse_mfma(binding.encoding)
    if not layout or not binding.site.tiles:
        return 1
    return prod(_ceil(w, n) for w, n in zip(layout.warps_per_cta, binding.site.tiles))


def _cover(n, width):
    """Smallest supported power-of-two cover of n independent coordinates."""
    return min(16, 1 << (max(1, _ceil(n, width)) - 1).bit_length())


def accumulator_pressure(g, waves, wave_size):
    """Compare per-lane accumulator words against the gfx936 register file.

    Four SIMDs share 196608 VGPR words. The fullest SIMD hosts ceil(W/4)
    waves. This is a pressure signal, never a prediction of codegen success.
    """
    capacity = min(256, VGPR_WORDS_PER_CU // (4 * _ceil(waves, 4) * wave_size))
    words = max((_ceil(b.site.size * b.site.bits * _matrix_copies(b), 32 * waves * wave_size)
                 for b in g.matrices), default=0)
    return words, capacity


def _hardware_costs(g, waves, wave_size):
    """One pass over every value site, including non-maximal independent tiles."""
    transactions = redundant = registers = 0
    threads = waves * wave_size
    for b in g.memory:
        site = b.site
        if site.broadcast:
            continue
        width = max(1, min(site.vector, b.grain))
        transactions += _ceil(site.size, width) * (b.replicas or 1)
    for b in (*g.memory, *g.reductions, *g.matrices):
        site = b.site
        if site.broadcast:
            continue
        copies = _matrix_copies(b) if site.tiles else (b.replicas or 1)
        bits = (site.bits or 1) * site.size
        redundant += bits * (copies - 1)
        # Lower bound for the tile per lane, with register-grain rounding.
        grain = prod(b.layout.size_per_thread) if b.layout else 1
        registers = max(registers, _ceil(site.size * copies, threads * grain) * grain * (site.bits or 1))
    exchange = dict.fromkeys(('block', 'wave', 'unknown', 'lane', 'register'), 0)
    for _, _, level, bits in g.boundaries:
        exchange[level] += bits
    for b in g.reductions:
        if b.reduction_groups:
            lanes, owners = b.reduction_groups
            extent = b.site.size // b.site.shape[b.site.axis]
            exchange['wave'] += extent * (owners - 1) * b.site.bits
            exchange['lane'] += extent * owners * (lanes - 1) * b.site.bits
    # Compare copies before asking more waves to hide latency. A launch
    # with more threads than useful work gets no credit for idle threads.
    useful = max((b.site.size for b in (*g.memory, *g.reductions, *g.matrices)
                  if not b.site.broadcast), default=1)
    parallel = (redundant, _ceil(useful, threads), max(0, threads - useful))
    movement = (g.accumulator_exchange, g.replicated_transfer, *exchange.values())
    return (transactions, parallel, movement, registers)


def _goal(geometry, mode, rule):
    if mode.startswith('shared-'):
        return 'shared'
    if mode in MATRIX_MODES or any(b.changed for b in geometry.matrices):
        return 'matrix'
    if mode in ('inputs', 'outputs', 'all', 'chains'):
        return 'record'
    if mode in ('scalar-views', 'use-ownership'):
        return 'handoff'
    changed = [b for b in (*geometry.memory, *geometry.reductions) if b.changed]
    if any(b.site.region and b.site.region[0] in geometry.protocols for b in changed):
        return 'state'
    if rule in ('natural', 'planning', 'original') or (not changed and rule == 'wave'):
        return 'control'
    if any(b.changed for b in geometry.reductions):
        return 'collective'
    if rule in GOALS:
        return rule
    return 'memory' if changed else 'handoff'


@dataclass(frozen=True)
class Edit:
    """One prospective physical edit, before joining it to other calls."""
    waves: int
    scheduled: bool
    mode: str
    geometry: Geometry
    rule: str
    wave_size: int
    order: str
    original_waves: int = 0
    baseline: bool = False

    @cached_property
    def reordered(self):
        return any(b.changed and b.encoding.startswith('#ttg.linear') for b in self.geometry.memory)

    @cached_property
    def direct(self):
        return self.rule == 'natural' or self.baseline

    @cached_property
    def goal(self):
        return _goal(self.geometry, self.mode, self.rule)

    @cached_property
    def costs(self):
        return _hardware_costs(self.geometry, self.waves, self.wave_size)

    @cached_property
    def changes(self):
        g = self.geometry
        return tuple(b for b in (*g.memory, *g.reductions, *g.matrices) if b.changed)

    @cached_property
    def regions(self):
        # Local copies of the same computation can share a search objective
        # without becoming aliases in the verified compilation domain.
        return tuple(sorted({(b.site.region, b.site.role, b.site.shape, b.site.bits,
                              b.site.broadcast, b.site.terminal) for b in self.changes}))

    @cached_property
    def packets(self):
        return tuple((b.site.role, min(b.grain, b.site.vector), b.reduction if b.site.role == 'reduce-input'
                      else None, b.replicas) for b in self.changes)

    @cached_property
    def owners(self):
        return tuple((b.site.role, b.encoding) for b in self.changes)

    @cached_property
    def direction(self):
        roles = {b.site.role for b in self.changes}
        reads = 'load-value' in roles
        writes = 'store-value' in roles
        if reads and writes:
            return 'joint'
        if reads:
            return 'producer'
        if writes:
            return 'consumer'
        return 'interior'

    @cached_property
    def cross_wave(self):
        return any(b.reduction_groups and b.reduction_groups[1] > 1 for b in self.geometry.reductions)

    @cached_property
    def payload(self):
        """Use full data tiles to estimate joint work, independent of broadcast size."""
        memory = [b for b in self.geometry.memory if not b.site.broadcast]
        size = max((b.site.size for b in memory), default=0)
        return tuple(b for b in memory if b.site.size == size)

    @cached_property
    def packet_local(self):
        """A complete useful packet can move through the tile without a full exchange."""
        g = self.geometry
        if not self.payload or g.matrices or g.protocols or self.cross_wave:
            return False
        size = self.payload[0].site.size
        per_lane = size // (self.waves * self.wave_size)
        if not per_lane or sum(g.cuts) >= size or not any(b.changed for b in self.payload):
            return False
        if any(b.site.size == size and not b.reduction_groups for b in g.reductions):
            return False
        # A common packet may be narrower than the widest port. Require a
        # register word (when possible) and a coalesced line or full short run.
        for b in self.payload:
            bits = b.site.bits
            if not bits or b.replicas != 1 or b.site.contiguous <= 1:
                return False
            if b.grain < min(per_lane, b.site.vector, _ceil(32, bits)):
                return False
            if b.packet_span < min(b.site.contiguous, _ceil(512, bits)):
                return False
        return True

    @cached_property
    def packet_handoff(self):
        """An aligned read/write path can use a narrower packet than its peers."""
        if self.direction != 'joint' or self.geometry.matrices:
            return False
        owners = set()
        roles = set()
        for b in self.payload:
            if not b.changed:
                continue
            site = b.site
            if (not site.region or not site.bits or b.replicas != 1 or b.grain > site.vector
                    or b.grain * site.bits < 32 or b.packet_span < _ceil(512, site.bits)):
                return False
            owners.add((site.region, site.shape, site.axis, b.encoding))
            roles.add(site.role)
        return len(owners) == 1 and roles == {'load-value', 'store-value'}

    @cached_property
    def transfer_resources(self):
        transactions, parallel, movement, registers = self.costs
        # Keep coalescing opportunities separate for each payload site.
        spans = tuple(-b.packet_span for b in self.payload)
        return transactions, *parallel, *movement, registers, *spans

    @cached_property
    def transfer_bits(self):
        """Potential inter-thread traffic, including unresolved conversions."""
        return sum(bits for _, _, level, bits in self.geometry.boundaries if level != 'register')

    def control_pressure(self, control):
        """Compare a full-tile transfer with its own planning baseline."""
        size = self.payload[0].site.size
        if (self.wave_size != 64 or size < self.wave_size * self.waves or self.packet_local or self.packet_handoff
                or any(b.changed for b in self.geometry.reductions)):
            return None
        bits = min(b.site.bits for b in self.payload)
        if not bits or self.transfer_bits - control.transfer_bits < size * bits:
            return None
        # If both owners are live, even the two tile footprints alone
        # would exceed the VGPR budget at full wave residency.
        transactions, _, _, registers = self.costs
        if 2 * registers * self.wave_size * WAVES_PER_CU > VGPR_WORDS_PER_CU * 32:
            reason = 'tile-residency'
        elif transactions > control.costs[0] and any(
                b.reduction_groups and b.reduction_groups[1] > 1 and (b.replicas or 1) > 1
                for b in self.geometry.reductions):
            # More VMEM issues while the same partial sums are already
            # replicated and require communication across waves.
            reason = 'replicated-reduction'
        else:
            return None
        if any(a > b for a, b in zip(control.transfer_resources, self.transfer_resources)):
            return None
        for before, after in zip(control.payload, self.payload):
            if not after.changed:
                continue
            if (not before.replicas or not after.replicas or after.replicas < before.replicas or
                    min(after.grain, after.site.vector) > min(before.grain, before.site.vector)):
                return None
        return reason

    @cached_property
    def transfer_pressure(self):
        """Identify costly experiments worth comparing within their own region."""
        if self.direct or self.geometry.matrices or not self.payload or self.packet_local or self.packet_handoff:
            return None
        # Beyond four 128-bit packets per lane, a second ownership of the
        # tile compounds register pressure. More waves can instead introduce
        # a shared-memory round trip for partial reductions.
        if self.waves != self.original_waves and self.geometry.cuts:
            if self.costs[3] > 4 * 128:
                return 'register-footprint'
            if self.cross_wave and (self.waves > self.original_waves or self.waves not in self.issue_waves):
                return 'inter-wave-reduction'
        for b in self.payload:
            if not b.changed or b.site.size < self.waves * self.wave_size:
                continue
            before = Binding(b.site, b.site.natural)
            if not b.replicas or not before.replicas:
                continue
            width = min(b.site.vector, b.grain)
            previous = min(b.site.vector, before.grain)
            if b.replicas > before.replicas and width <= previous:
                return 'replicated-payload'
        return None

    @cached_property
    def row_tiles(self):
        """Independent instruction tiles along a proved surviving axis."""
        g = self.geometry
        return min((m.site.tiles[1-r.site.axis] for m in g.matrices for r in g.reductions
                    if len(m.site.tiles) == 2 and r.site.axis in (0, 1) and r.site.from_matrix is not False
                    and m.site.shape == r.site.shape and m.site.region == r.site.region), default=0)

    @cached_property
    def issue_waves(self):
        """Launch points for detailed sweeps, independent of the proposed root."""
        g = self.geometry
        base = self.original_waves or self.waves
        if g.matrices:
            if self.row_tiles:
                return {min(base, _cover(self.row_tiles, 1))}
            # Expose one or two independent 128-bit accumulator packets.
            bits = max(b.site.size * b.site.bits for b in g.matrices)
            cover = _cover(bits, self.wave_size * 256)
            if g.reductions:
                return {base, cover, max(1, cover // 2)}
            # Multiple products can reuse one supplier. Keep its original
            # partition. With too few output tiles, also try half a CTA.
            capacity = max((prod(b.site.tiles) for b in g.matrices), default=1)
            if capacity <= base:
                return {base, max(1, base // 2)}
            return {base, min(_cover(capacity, 1), cover * 2, 16)} if len(g.matrices) == 1 else {base}
        n = max((b.site.size for b in self.payload), default=1)
        if g.protocols:
            return {_cover(n, self.wave_size)}
        if g.reductions:
            rows = max((b.site.size // b.site.shape[b.site.axis] for b in g.reductions
                        if b.site.axis is not None), default=1)
            return {_cover(rows, 1), _cover(n, self.wave_size)}
        # Compare streams at two and four packet depths. Short streams
        # can also issue two waves without repeating a full register word.
        bits = max((b.site.bits for b in self.payload if b.site.bits), default=32)
        levels = {_cover(n * bits, self.wave_size * packet) for packet in (256, 512)}
        if min(levels) == 1 and n >= 2 * self.wave_size:
            levels.add(2)
        return levels

    @cached_property
    def frontier(self):
        """Which local directions warrant independently moving another call?"""
        g = self.geometry
        if self.packet_local and (self.waves == self.original_waves or self.waves in self.issue_waves):
            return True
        if self.waves not in self.issue_waves:
            return False
        if g.protocols:
            return True
        if g.matrices:
            # Study supplier-side edits before unrolling. On a real
            # matrix/collective boundary, keep the post-pipeline exchanges
            # and LDS variants that fit within one pass over the inputs.
            if self.row_tiles:
                if not self.scheduled:
                    return self.baseline
                if self.mode == 'identity':
                    return not g.accumulator_exchange or self.direct
                reads = [b for b in g.memory if b.site.role == 'load-value']
                return sum(g.cuts) <= sum(b.site.size for b in reads) and sum(b.changed for b in reads) <= 1
            if self.scheduled:
                return self.mode == 'identity' and self.direct and not g.accumulator_exchange
            if self.direct:
                return True
            if g.reductions and self.waves == self.original_waves:
                return self.direction in ('producer', 'consumer')
            if all(prod(b.site.tiles) <= self.waves for b in g.matrices):
                return self.direction == 'joint'
            return not g.accumulator_exchange and (not g.replicated_transfer or self.mode == 'matrix-kpack') and (
                self.direction in ('producer', 'consumer') or self.mode == 'matrix-kpack' or bool(g.reductions))
        if g.reductions:
            return self.direct or not self.cross_wave and self.waves == 1
        return (not g.cuts and len({b.encoding for b in self.payload}) <= 1 and
                all((b.replicas or 1) == 1 for b in self.payload))

    @cached_property
    def interface_priority(self):
        """Prefer full useful coverage and the fewest complete tile moves."""
        g = self.geometry
        rounds = 1
        streaming = not (g.matrices or g.reductions)
        vectors = {b.site.size for b in g.memory if len(b.site.shape) == 1 and b.site.role == 'load-value'}
        for b in self.payload:
            axis = b.site.axis
            if streaming and b.layout and axis is not None and len(b.site.shape) == 2 and b.site.shape[1-axis] in vectors:
                width = min(b.grain, b.site.vector) * b.layout.threads_per_warp[axis]
                rounds = max(rounds, _ceil(b.site.shape[axis], width))
        copies = max((b.replicas or 1 for b in self.payload), default=1)
        size = max((b.site.size for b in self.payload), default=1)
        load = max((b.site.size * b.site.bits for b in self.payload), default=0)
        extra = max(0, load // (self.wave_size * self.waves) - 128) if streaming or g.matrices else 0
        return (copies, extra, rounds, sum(g.cuts) // size, self.rule != 'natural',
                len(g.cuts), sum(g.cuts), self.order)

    @cached_property
    def rank(self):
        # A descriptor targeting a strided allocation addresses a different
        # conflict from one changing only its peer. Reward a direct witness.
        recipe, _, allocation = self.mode.partition('@')
        corrected = (allocation in self.geometry.strided_writes and
                     recipe in ('shared-linear', 'shared-padded'))
        return (not corrected, self.mode.startswith('shared-'), not self.direct, not self.baseline,
                len(self.changes), self.mode, self.order)

    def preference(self, objective):
        return self.costs[objective], self.costs, self.rank



def dominated_transfer(edit, natural):
    """Elide an isolated regression only with a comparable, unchanged boundary.

    Keep repartitions, linked edits, descriptor studies and new ordered bases.
    The original pipeline is always constructed independently.
    """
    if edit.mode != 'identity' or len(edit.changes) != 1:
        return False
    changed, = edit.changes
    if changed.site.role not in ('load-value', 'store-value') or changed.site.broadcast:
        return False
    base = Binding(changed.site, changed.site.natural)
    left, right = base.layout, changed.layout
    if not left or not right or left.extra_fields or right.extra_fields:
        return False
    if (left.order, left.warps_per_cta) != (right.order, right.warps_per_cta):
        return False
    if changed.replicas <= base.replicas or min(changed.grain, changed.site.vector) > min(base.grain, base.site.vector):
        return False
    return (edit.geometry.boundaries == natural.boundaries and
            prod(right.size_per_thread) >= prod(left.size_per_thread))


def local_reason(edit, natural):
    """Classify unproductive interactions without identifying the algorithm."""
    if edit.baseline and edit.mode == 'identity' and not edit.scheduled:
        return None
    if dominated_transfer(edit, natural):
        return 'replicated-transfer'
    if not natural.matrices:
        # A fully covered stream gains no new independent data lanes.
        if natural.memory and not natural.reductions and edit.waves != edit.original_waves and edit.waves > _cover(
                max(b.site.size for b in natural.memory), edit.wave_size):
            return 'idle-waves'
        return None
    original = edit.waves == edit.original_waves
    words, capacity = accumulator_pressure(natural, edit.waves, edit.wave_size)
    current, _ = accumulator_pressure(edit.geometry, edit.waves, edit.wave_size)
    # At a footprint that exhausts even one CTA the first experiment is to
    # distribute accumulators, before varying unrelated addresses or stores.
    if not original and words >= capacity and current >= words:
        return 'accumulator-capacity'
    if edit.direct:
        return None
    if not original and edit.waves not in edit.issue_waves and edit.scheduled and not edit.geometry.strided_writes:
        return 'secondary-late'
    if not original and current > words and current >= capacity:
        return 'replicated-accumulator'
    if (edit.mode.startswith('shared-') and not edit.geometry.strided_writes
            and edit.waves not in edit.issue_waves and not any(
                b.changed and b.site.role == 'load-value' for b in edit.geometry.memory)):
        return 'independent-address'
    return None
