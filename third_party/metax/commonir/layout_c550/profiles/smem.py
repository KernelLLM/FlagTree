"""Paired H/V mappings for a fixed 16-step recurrent block.

Compile-time counts below are folded from the invariant body. The five
reductions per step still depend on the proposed warp/lane mapping.
"""
from dataclasses import dataclass
from math import ceil, log2
import re
from .body import statements, signature

# Per-operation nanoseconds for Wave64 on the C550.
PERM_LATENCY, PERM_ISSUE = 37.91770820195476, 4.375260444552017
BARRIER, HANDOFF = 5.833333367869876, 75.8166735370954
SHARED, ALU = 2.007197181228547, 0.7746744813630357
ISSUE_WEIGHT, PACKET_PRICE = 0.3860114298698445, 21.305359711750164
BATCHES = (3, 20, 26, 27, 52, 53, 78, 79, 104, 130, 156, 157, 182, 208, 234, 235, 260, 286, 312, 313, 338, 364)
BODY = "37d6a760231912119560fd04a1bc77d6528083b9e76bd18877481714ca6fd9a2"
ALIASES = ("#blocked", "#blocked3")


@dataclass(frozen=True)
class Layout:
    lanes: int
    warps: int
    reverse: bool = False

    def __post_init__(self):
        a, b = self.lanes, self.warps
        if (type(a) is not int or type(b) is not int or type(self.reverse) is not bool or b not in (1, 2, 4)
                or a * b not in (2, 4, 8, 16) or a < 1):
            raise ValueError("unsupported recurrent layout")

    @property
    def tag(self):
        return f"body_{self.lanes:02}_{self.warps}_" + ("r" if self.reverse else "o")

    def aliases(self):
        a, b = self.lanes, self.warps
        for transpose, key in enumerate(ALIASES):

            def pair(x, y):
                return [y, x] if transpose else [x, y]

            order = pair(0, 1) if self.reverse else pair(1, 0)
            fields = (f"sizePerThread = [1, 1], threadsPerWarp = {pair(a,64//a)}, "
                      f"warpsPerCTA = {pair(b,4//b)}, order = {order}")
            yield key + " = #ttg.blocked<{" + fields + "}>"


LAYOUTS = tuple(Layout(a, b, r) for a in (1, 2, 4, 8, 16) for b in (1, 2, 4) if 2 <= a * b <= 16 for r in (False, True))
ORIGINAL = Layout(1, 2)


def extract(ir):
    """Accept only the checked CommonIR body, ignoring source locations."""
    if not isinstance(ir, str):
        raise ValueError("expected TTGIR text")
    text = statements(ir)
    headers = tuple(q for q in text if q.startswith(("#blocked =", "#blocked3 =")))
    if signature(q for q in text if q not in headers) != BODY:
        raise ValueError("unrecognized recurrent body")
    for item in LAYOUTS:
        if tuple(item.aliases()) == headers:
            return item
    raise ValueError("expected a verified pair of transposed H/V definitions")


def generate(ir):
    """Retain all source locations. Only the two linked layout definitions vary."""
    current = extract(ir)
    for target in (current, ) + tuple(item for item in LAYOUTS if item != current):
        out = ir
        for before, after in zip(current.aliases(), target.aliases()):
            out, changed = re.subn(r"(?m)^" + re.escape(before) + r"(?=\r?$)", lambda _: after, out)
            if changed != 1:
                raise ValueError("expected exactly one canonical layout definition")
        yield target, out


@dataclass(frozen=True)
class Reduction:
    groups: int
    local: int
    out: int
    warps: int
    steps: int
    packets: int

    @property
    def latency_ns(self):
        chain = self.steps * PERM_LATENCY
        if self.warps == 1:
            return chain
        # Only overlap the two demands belonging to this particular reduction.
        return max(chain + 2 * HANDOFF, self.steps * 4 * PERM_ISSUE + self.packets * HANDOFF)


def reductions(layout):
    a, b = layout.lanes, layout.warps
    # K and Q row selectors, V row selector, state update, output.
    for length, out, threads, warps in ((16, 128, a, b), (16, 128, a, b), (16, 32, 64 // a, 4 // b),
                                        (128, 32, 64 // a, 4 // b), (128, 32, 64 // a, 4 // b)):
        lanes = min(length, threads)
        used = min(warps, ceil(length / lanes))
        groups = ceil(out / (256 // (threads * warps)))
        merges = ceil(out * used / 256)
        steps = groups * int(log2(lanes)) + merges * int(log2(used))
        yield Reduction(groups, ceil(length / (lanes * used)), out, used, steps, groups + merges if used > 1 else 0)


def explain(layout, batch, length):
    """Return the local-max time and two alternate ranking scenarios."""
    if type(batch) is not int or type(length) is not int or batch not in BATCHES or length not in (48, 96):
        raise ValueError("requires a validated full-chunk launch")
    if not isinstance(layout, Layout):
        raise TypeError("expected a Layout")
    nodes = tuple(reductions(layout))
    cross = [x for x in nodes if x.warps > 1]
    slots = nodes[-1].groups
    convert = ceil(slots / 4)
    p = sum(x.steps for x in nodes)
    sync = (16 * (3 * len(cross) + 2) - 1) * BARRIER / 16
    local = sum(x.latency_ns for x in nodes) + sync + (convert - 1) * 8 * SHARED + HANDOFF
    chunks = length // 16
    # Prologue plus repeated instruction counts after folding the fixed graph.
    # Each chunk has 36 copy units, 8 fence units, three reads and 16 steps.
    reads = sum(x.local * x.groups for x in nodes[:3])
    exchanges = slots + sum(x.groups for x in cross)
    scratch_ns = (8 + chunks * (36 + 8 + 4 * reads + 16 * 8 * exchanges)) * SHARED
    arithmetic_ns = (21 + 8 * slots + chunks * (2187 + 17 * slots)) * 4 * ALU
    packet_units = 92 * chunks / (4 * (131072 / (1000 * 104)))
    issue_ns = ISSUE_WEIGHT * 4 * PERM_ISSUE * p * length + scratch_ns + arithmetic_ns + PACKET_PRICE * packet_units
    # On this restricted grid the event and global-memory floors never exceed
    # issue demand. Do not reuse this simplification on unvalidated shapes.
    fixed_ns = max(issue_ns, p * PERM_LATENCY * length + scratch_ns)
    shared_bytes = 18432 + max(4 * x.out * x.warps for x in cross)
    split = layout.lanes * layout.warps
    live = 63 + split + 304 // split
    capacity = min(65536 // shared_bytes, 131072 // (256 * live))
    waves = ceil(4 * batch / 104)
    starts = ceil(waves / capacity)

    def total(other_ns):
        return 1.0 + (starts * max(other_ns, fixed_ns) + (waves - starts) * issue_ns) / 1000

    def serial(count):
        return total(length * (p * PERM_LATENCY + sync + HANDOFF * count))

    return dict(time_us=total(local * length), baseline_us=serial(2 * len(cross) + 1),
                packet_us=serial(sum(x.packets for x in cross) + convert), capacity=capacity, wave_count=waves,
                exchange_steps=p, issue_us=issue_ns / 1000, first_us=max(local * length, fixed_ns) / 1000)


def score(ir, batch, length):
    return explain(extract(ir), batch, length)["time_us"]
