"""Full-tile, non-causal C550 attention. The upstream search supplies the pool."""
import re
from dataclasses import dataclass, astuple
from .body import statements, signature

# Four operation skeletons across the 28 vendor variants. The adjustable MMA
# and shared layout declarations are read separately through the operand edges.
BODIES = {
    "3e3b7f3238b20218a0882cba54916737a575297b0f64a8fd5bee2f2ea1fe720d",
    "9dc155337b3581be718cf30961690860fae14acd659c9e23948b46194e154d3b",
    "7c5be37dfe2d1a41d065e5faae801ec1f05d251a65ea42aea1c94f288d9f5cfd",
    "266a0b6faf0fa9cc7199423c6d3b98f61ba2c857fb1a8211d6c9ed18610c1de1",
}

# Full-tile cost coefficients in microseconds.
WEIGHTS = (5.645110679225035, 2.1381408006749743, 2.248706408824682, 0.8873369245781031, 3.5842028654439666,
           0.7015635110342664, 1.4927761514675006, 0.00386510961287323)


@dataclass(frozen=True)
class Layout:
    wm: int
    wn: int
    m: int
    n: int
    k: int
    col: int
    staged: int
    vec_q: int
    vec_k: int


LAYOUTS = {
    "v0": Layout(1, 4, 1, 1, 4, 0, 1, 4, 4),
    "v1": Layout(1, 4, 1, 1, 8, 0, 1, 8, 8),
    "v2": Layout(1, 4, 2, 1, 4, 0, 1, 4, 4),
    "v3": Layout(1, 4, 2, 1, 8, 0, 1, 8, 8),
    "v4": Layout(1, 4, 4, 1, 4, 0, 1, 4, 4),
    "v5": Layout(1, 4, 4, 1, 8, 0, 1, 8, 8),
    "v6": Layout(2, 2, 1, 1, 4, 0, 1, 4, 4),
    "v7": Layout(2, 2, 1, 1, 8, 0, 1, 8, 8),
    "v8": Layout(2, 2, 2, 1, 4, 0, 1, 4, 4),
    "v9": Layout(2, 2, 2, 1, 8, 0, 1, 8, 8),
    "v10": Layout(4, 1, 1, 1, 4, 0, 1, 4, 4),
    "v11": Layout(4, 1, 1, 1, 8, 0, 1, 8, 8),
    "v12": Layout(4, 1, 1, 2, 4, 0, 1, 4, 4),
    "v13": Layout(4, 1, 1, 2, 8, 0, 1, 8, 8),
    "v14": Layout(4, 1, 1, 1, 4, 1, 0, 4, 4),
    "v15": Layout(4, 1, 1, 1, 8, 1, 1, 8, 8),
    "v16": Layout(4, 1, 1, 2, 4, 1, 1, 4, 4),
    "v17": Layout(4, 1, 1, 2, 8, 1, 0, 8, 8),
    "v18": Layout(2, 2, 1, 1, 4, 1, 1, 4, 4),
    "v19": Layout(2, 2, 1, 1, 8, 1, 1, 8, 8),
    "v20": Layout(2, 2, 2, 1, 4, 1, 1, 4, 4),
    "v21": Layout(2, 2, 2, 1, 8, 1, 1, 8, 8),
    "v22": Layout(1, 4, 1, 1, 4, 1, 1, 4, 4),
    "v23": Layout(1, 4, 1, 1, 8, 1, 1, 8, 8),
    "v24": Layout(1, 4, 2, 1, 4, 1, 1, 4, 4),
    "v25": Layout(1, 4, 2, 1, 8, 1, 1, 8, 8),
    "v26": Layout(1, 4, 4, 1, 4, 1, 1, 4, 4),
    "v27": Layout(1, 4, 4, 1, 8, 1, 1, 8, 8),
}


def extract(ir):
    """Follow the QK input edges and the probability operand of each PV dot.

    This checks the layout-relevant subgraph of the known kernel only. Callers
    must establish the kernel, strides and shape contract before comparing IRs.
    """
    if not isinstance(ir, str) or ir.count("tt.func public") != 1 or '"ttg.num-warps" = 4 :' not in ir:
        raise ValueError("expected one four-warp attention kernel")
    body = statements(ir)
    if signature(line for line in body if not re.match(r"^#(?:mma|shared\d*) = ", line)) not in BODIES:
        raise ValueError("unrecognized full-tile attention body")
    mma = re.findall(
        r"(?m)^#mma = #ttg\.maca_mma<\{versionMajor = 2, versionMinor = 0, "
        r"warpsPerCTA = \[(\d+), (\d+)\], elementsMNK = \[(\d+), (\d+), (\d+)\], "
        r"colMajor = ([01]), isATrans = false, isBTrans = false, elementsStride = \[1, 1\]\}>", ir)
    if len(mma) != 1:
        raise ValueError("expected one MMA v2 encoding")
    widths = dict(re.findall(r"(?m)^(#\w+) = #ttg\.swizzled_shared<\{vec = (\d+),", ir))
    producers = {}
    reads = set()
    paths = set()
    qk = pv = 0

    def parent(name, kind):
        op, src, line = producers.get(name, ("", [], ""))
        if op != kind or not src:
            raise ValueError(f"unverified producer for {name}, expected {kind}")
        return src[0], line

    def vector(name, shape):
        _, line = parent(name, "ttg.local_load")
        desc = re.search(r"!ttg\.memdesc<" + shape + r"xf16, (#\w+),", line)
        if not desc or desc[1] not in widths:
            raise ValueError("unverified input swizzle")
        return int(widths[desc[1]])

    for line in body:
        match = re.match(r"\s*(%[\w.]+) = ([\w.]+) (.*)", line)
        if not match:
            continue
        name, op, args = match.groups()
        src = re.findall(r"%[\w.]+", args.split(" : ")[0])
        if op == "tt.dot":
            if len(src) < 2 or "parent = #mma" not in args:
                raise ValueError("unknown dot operands")
            if "-> tensor<64x32xf32, #mma>" in args:
                reads.add((vector(src[0], "64x128"), vector(src[1], "128x32")))
                qk += 1
            elif "-> tensor<64x128xf32, #mma>" in args:
                edge, _ = parent(src[0], "arith.truncf")
                staged = producers.get(edge, ("", ))[0] == "ttg.local_load"
                if staged:
                    edge, _ = parent(edge, "ttg.local_load")
                    edge, _ = parent(edge, "ttg.local_alloc")
                else:
                    edge, _ = parent(edge, "ttg.convert_layout")
                parent(edge, "math.exp2")
                paths.add(int(staged))
                pv += 1
            else:
                raise ValueError("unknown attention dot")
        producers[name] = (op, src, line)
    if qk != 6 or pv != 6 or len(paths) != 1 or len(reads) != 1:
        raise ValueError("unrecognized QK/PV paths")
    layout = Layout(*map(int, mma[0]), paths.pop(), *reads.pop())
    if layout not in LAYOUTS.values():
        raise ValueError("unvalidated attention layout")
    return layout


def explain(layout, q, k):
    if any(type(n) is not int or not 64 <= n <= 512 or n % 64 for n in (q, k)):
        raise ValueError("expected dense full tiles with 64 <= Q,K <= 512")
    if layout not in LAYOUTS.values() or any(type(x) is not int for x in astuple(layout)):
        raise ValueError("unsupported attention layout")
    b = k // 64
    p = layout.wn * (2 - layout.col)
    h = max(0, p / 2 - 1)
    fragment = h * (layout.wm - 1) * (1 - layout.k / (4 * layout.m))
    staged = int(layout.staged or layout.k != 4 * layout.n)
    # Q is hoisted out of the K loop. Its packet cost is paid only once.
    q_packets = 32 * (1 + layout.wn) * (1 / layout.vec_q - 1 / 8)
    k_packets = 32 * (1 + layout.wm) * (1 / layout.vec_k - 1 / 8)
    vector = (1, h, b, b * (p - 1), b * h, b * staged, b * fragment, q_packets + b * k_packets)
    cost = sum(x * w for x, w in zip(vector, WEIGHTS, strict=True))
    fixed = WEIGHTS[0] + WEIGHTS[1] * h + WEIGHTS[7] * q_packets
    return dict(time_us=cost, fixed_us=fixed, tile_us=(cost - fixed) / b, tiles=b, q_packets=q_packets,
                k_packets=k_packets, fragment_delta=fragment)


def score(ir, q, k):
    return explain(extract(ir), q, k)["time_us"]
