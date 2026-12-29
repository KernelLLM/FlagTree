"""Predict the KDA state panel from layout geometry and a fixed instruction graph."""
from collections import Counter
from hashlib import sha256
from math import ceil
import re

from .graph import GRAPH

LENGTHS = (16, 64, 128, 256, 512, 1024, 2048)
WARPS = ((4, 1), (2, 2), (1, 4))
# Contiguous elements per lane for the V/beta and Kg regions, respectively.
SEEDS = {"v4": (1, 1), "vb2": (2, 1), "vb4": (4, 1), "kg2": (1, 2), "kg4": (1, 4)}
NATIVE = "v4_m4n1"
SKELETON = "fba8e80ebb18cfd3118b68e025856410c5ebc592a03eced9cc72bae8a4db2518"
ALIASES = ("#blocked2", "#blocked4", "#mma")


def _headers(seed, wm, wn):

    def blocked(alias, width, warps):
        return (f"{alias} = #ttg.blocked<{{sizePerThread = [1, {width}], "
                f"threadsPerWarp = [{width}, {64 // width}], warpsPerCTA = {warps}, order = [1, 0]}}>")

    vb, kg = SEEDS[seed]
    mma = (f"#mma = #ttg.maca_mma<{{versionMajor = 2, versionMinor = 0, warpsPerCTA = [{wm}, {wn}], "
           "elementsMNK = [1, 1, 4], colMajor = 0, isATrans = false, isBTrans = false, elementsStride = [1, 1]}>")
    return blocked("#blocked2", vb, "[4, 1]"), blocked("#blocked4", kg, "[2, 2]"), mma


_PANEL = {f"{s}_m{m}n{n}": (s, m, n) for s in SEEDS for m, n in WARPS}


def _identify(ir):
    """Bind only a known body to this graph. Ignore compiler debug locations."""
    lines = ir.splitlines()
    prefixes = tuple(a + " = " for a in ALIASES)
    headers = tuple(line for line in lines if line.startswith(prefixes))
    body = "\n".join(
        re.sub(r' loc\((?:#loc\d*|"\w+"\(#loc\d*\))\)', '', line)
        for line in lines
        if line not in headers and not re.fullmatch(r"#loc\d* = loc\(.*\)", line))
    if sha256(body.encode()).hexdigest() == SKELETON:
        for tag, layout in _PANEL.items():
            if headers == _headers(*layout):
                return tag
    raise ValueError("unrecognized KDA state TTGIR or layout")


# C550 model parameters. Latencies and issue intervals are in ns.
SCALAR = (3.098437446169555, 0.7746744813630357)
ALU = {"math.exp": (17.414583635400053, 3.7604166285139704), "arith.divf": (44.29791539829846, 10.413541652572652)}
SCRATCH = 2.007197181228547
REF_SCALE = 131072 / (1000 * 104)
# Fixed global packets by tile. Entries are byte-service ns, Q64+Q128, SIMD packets.
TRANSFER = {(16, 128): (287.6648875090015, 96, 4), (16, 16): (35.89912262002957, 32, 4), (16, 64):
            (144.71294826738628, 48, 4), (128, 0): (35.539439268399704, 12, 2)}


def _replicas(role, m, n, wm, wn):
    if not role:
        return 1
    rm = wm / min(wm, ceil(m / 16))
    rn = wn / min(wn, ceil(n / 16))
    factors = {"left": rm * wn, "right": wm * rn, "out": rm * rn, "plain": 1}
    sides = role.split("+")
    return sum(factors[s] for s in sides) / len(sides)


def _price(node, vb, wm, wn, physical):
    op, role = node.op, node.role
    m, n, k = node.m, node.n, node.k
    groups = node.groups
    work = Counter()
    if role == "beta":
        # Projecting the V layout onto rows changes the number of scalar groups.
        groups = 4 // vb
        role = ""
    ratio = _replicas(role, m, n, wm, wn) if physical else 1
    if op in ("tt.load", "tt.store", "ttg.async_copy_global_to_local"):
        if (m, n) == (16, 0):
            transfer = (2.2436951637518483, {1: 32, 2: 16, 4: 12}[vb], 16 // vb)
        else:
            transfer = TRANSFER[m, n]
        work["memory"], work["windows"], work["packets"] = transfer
        if op == "ttg.async_copy_global_to_local":
            work["scratch"] = ceil(m * n * 2 / 256) * SCRATCH
        delay = 0 if op == "tt.store" else 310
    elif op == "tt.dot":
        work["macs"] = m * n * k * ratio
        work["matrix"] = work["macs"] * SCALAR[1] / (64 * 8)
        delay = SCALAR[0] + work["matrix"] / 4
    elif op in ("ttg.barrier_shared", "ttg.local_alloc", "ttg.local_load", "ttg.convert_layout"):
        copies = 2 if op in ("ttg.convert_layout", "ttg.barrier_shared") else 1
        work["scratch"] = copies * 4 * groups * SCRATCH * ratio
        delay = work["scratch"] / 4
    elif op.startswith(("arith.", "math.")):
        latency, interval = ALU.get(op, SCALAR)
        work["alu"] = 4 * groups * interval * ratio
        delay = latency + (groups * ratio - 1) * interval
    else:
        raise ValueError(f"unsupported graph node {op}")
    return delay, work


def estimate(tag, length, *, physical=True):
    """Score a layout on the packaged graph, using a fixed grid of 2 x 16 CTAs."""
    if tag not in _PANEL or type(length) is not int or length not in LENGTHS:
        raise ValueError("unsupported layout or length")
    seed, wm, wn = _PANEL[tag]
    vb, _ = SEEDS[seed]
    steps = length // 16
    graph = []
    demand = Counter()
    for node in GRAPH:
        delay, work = _price(node, vb, wm, wn, physical)
        visits = {"start": 1, "step": steps, "next": steps - 1}[node.when]
        for key, value in work.items():
            demand[key] += visits * value
        graph.append((node.id, node.when, node.deps, node.op, delay))

    ready = {"state": 0.0}
    peak = 0.0
    for step in range(steps):
        for idx, when, deps, op, delay in graph:
            if (when == "start" and step) or (when == "next" and step + 1 == steps):
                continue
            # This graph pairs the async wait with a shared barrier before all local loads.
            start = peak if op == "ttg.barrier_shared" else max((ready[d] for d in deps), default=0.0)
            ready[idx] = start + delay
            peak = max(peak, ready[idx])
        ready["state"] = ready["226"]  # scf.yield

    packets = demand["packets"] / (4 * REF_SCALE)
    issue = demand["scratch"] + demand["alu"] + 21.305359711750164 * packets
    request = 402.4384021759033 * demand["windows"] / (256 * REF_SCALE)
    terms = dict(memory=demand["memory"], request=request, chain=peak, issue=issue, matrix=demand["matrix"],
                 exchange=demand["scratch"])
    terms = {name: value / 1000 for name, value in terms.items()}
    return dict(tag=tag, length=length, time_us=1.0 + max(terms.values()), terms_us=terms,
                mma_per_warp_step=demand["macs"] / (4 * 16**3 * steps))


def explain(ir, length):
    return estimate(_identify(ir), length)


def score(ir, length):
    return explain(ir, length)["time_us"]


def generate(ir=None, length=2048, *, physical=True):
    """Rank the panel. Supplying the native TTGIR also returns complete rewritten modules."""
    if ir is not None and _identify(ir) != NATIVE:
        raise ValueError("expected the native v4_m4n1 seed")
    rows = []
    for tag, layout in _PANEL.items():
        row = estimate(tag, length, physical=physical)
        if ir is not None:
            candidate = ir
            for src, dst in zip(_headers(*_PANEL[NATIVE]), _headers(*layout), strict=True):
                candidate = candidate.replace(src, dst, 1)
            if _identify(candidate) != tag:
                raise ValueError("unexpected rewrite")
            row["ir"] = candidate
        rows.append(row)
    return sorted(rows, key=lambda r: (r["time_us"], _PANEL[r["tag"]][1] != 4, r["tag"] != NATIVE, r["tag"]))
