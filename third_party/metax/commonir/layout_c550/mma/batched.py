"""C550 KDA state, V=256. Charge the loop recurrence and integer CTA waves."""
from functools import lru_cache
from hashlib import sha256
from math import ceil
import re

from . import model as base
from .graph import GRAPH

LENGTHS = (64, 512, 2048)
SKELETON = "0ac78a47cf3515a564fb064f1c8783ffef6e849c40e198f1255d24fcf39e4e41"
# The six double buffers and three BF16 temporaries overlap at H allocation.
PEAK = 2 * (2 * (3 * 16 * 128 + 2 * 16 * 16 + 16 * 64) + 16 * 128 + 16 * 64 + 128 * 64)
SLOTS = 65536 // PEAK
APS = 104
SEEDS = dict(base.SEEDS)
SEEDS.update({f"vb{v}kg{k}": (v, k) for v in (2, 4) for k in (2, 4)})
PANEL = {f"{s}_m{m}n{n}": (vb, kg, m, n) for s, (vb, kg) in SEEDS.items() for m, n in base.WARPS}


def _headers(tag):
    vb, kg, wm, wn = PANEL[tag]
    left, _, mma = base._headers("v4" if vb == 1 else f"vb{vb}", wm, wn)
    _, right, _ = base._headers("v4" if kg == 1 else f"kg{kg}", wm, wn)
    return left, right, mma


def _identify(ir):
    prefixes = tuple(a + " = " for a in base.ALIASES)
    headers = tuple(line for line in ir.splitlines() if line.startswith(prefixes))
    body = "\n".join(
        re.sub(r' loc\((?:#loc\d*|"\w+"\(#loc\d*\))\)', '', line)
        for line in ir.splitlines()
        if line not in headers and not re.fullmatch(r"#loc\d* = loc\(.*\)", line))
    if sha256(body.encode()).hexdigest() == SKELETON:
        for tag in PANEL:
            if headers == _headers(tag):
                return tag
    raise ValueError("expected the reviewed V=256 state program")


@lru_cache(maxsize=81)
def _cta(tag, length):
    vb, kg, wm, wn = PANEL[tag]
    steps = length // 16
    # Only state-dependent paths can delay the next iteration. Matrix work
    # on these paths is logical. All fragments still incur physical issue work.
    paths = {"state": (0, ())}
    scratch = alu = packets = 0
    for node in GRAPH:
        idx, op = node.id, node.op
        paths_in = [paths[x] for x in node.deps if x in paths]
        if paths_in:
            macs, trace = max(paths_in, key=lambda x: x[0])
            if op == "tt.dot":
                macs += node.m * node.n * node.k
                trace += (int(idx), )
            paths[idx] = macs, trace
        _, work = base._price(node, vb, wm, wn, True)
        if op in ("arith.extf", "arith.truncf"):
            # BF16 to FP32 and FP32 to BF16 charge different issue premiums.
            work["alu"] *= 1 + (3.383280105608664 if op == "arith.extf" else 7.174444074446733)
        if idx in ("164", "165", "179", "198"):
            width = kg if idx in ("164", "165") else vb
            work["scratch"] *= ceil(width / 2) / width
        # Projection of the MMA accumulator onto 128 FP32 rows.
        if idx == "177":
            work["packets"] = 4 * (128 // (16 * wm))
        if idx == "221":
            work["alu"] = 4 * (4 * 128 // (16 * wm)) * base.ALU["math.exp"][1]
        visits = {"start": 1, "step": steps, "next": steps - 1}[node.when]
        scratch += visits * work["scratch"]
        alu += visits * work["alu"]
        packets += visits * work["packets"]

    # Issue plus bulk service dominates the other resource bounds throughout this panel.
    issue = (scratch + alu + 21.305359711750164 * packets / (4 * base.REF_SCALE)) / 1000
    bulk = steps * (13856 + 4096) * 0.0699581127250326 / 1000
    # Compare the live FP32 state to its replicated BF16 right operand in 32-bit words.
    state = 128 * 64 // 256
    rhs = state * base._replicas("right", 128, 64, wm, wn) / 2
    private = 256 * 4 * max(0, rhs - state) * (steps + 1) * 0.06941296732109317 / 1000
    macs, trace = paths["226"]
    backedge = (steps - 1) * macs * base.SCALAR[1] / (64 * 8 * 1000)
    return issue + bulk + private, backedge, trace


def estimate(tag, batch, length):
    """Price one layout on the checked 64-column CTA graph."""
    if (type(batch) is not int or not 1 <= batch <= 13 or type(length) is not int or length not in LENGTHS
            or tag not in PANEL):
        raise ValueError("unsupported V=256 state layout or launch")
    service, wait, path = _cta(tag, length)
    ratio = max(1, 4 * 16 * batch / (APS * SLOTS))
    waves = ceil(ratio)
    return dict(tag=tag, batch=batch, length=length, grid=(4, 16 * batch), shared_bytes=PEAK, waves=waves,
                service_us=service, backedge_us=wait, carried_dots=path, continuous_us=1 + ratio * (service + wait),
                no_wait_us=1 + waves * service, time_us=1 + waves * (service + wait))


def score(ir, batch, length):
    return estimate(_identify(ir), batch, length)["time_us"]


def generate(batch, length, *, ir=None):
    """Rank all 27 layouts. Include full TTGIR when supplied the verified V=256 native input."""
    if ir is not None and _identify(ir) != base.NATIVE:
        raise ValueError("requires native V=256 input")
    rows = []
    for tag in PANEL:
        row = estimate(tag, batch, length)
        if ir is not None:
            candidate = ir
            for src, dst in zip(_headers(base.NATIVE), _headers(tag), strict=True):
                candidate = candidate.replace(src, dst, 1)
            if _identify(candidate) != tag:
                raise ValueError("unexpected rewrite")
            row["ir"] = candidate
        rows.append(row)
    return sorted(rows, key=lambda r: (r["time_us"], PANEL[r["tag"]][2] != 4, r["tag"] != base.NATIVE, r["tag"]))


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, choices=range(1, 14), default=4)
    parser.add_argument("--length", type=int, choices=LENGTHS, default=2048)
    args = parser.parse_args()
    print(json.dumps(generate(args.batch, args.length), indent=2, allow_nan=False))
