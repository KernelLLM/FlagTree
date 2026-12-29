"""C550 cost coefficients and resource bounds."""
from math import log2, fsum

APS = 104
REF_US = 722.2783803939819
SCALAR = (3.098437446169555, 0.7746744813630357)
PERM = (37.91770820195476, 4.375260444552017)
SCRATCH = (2.007197181228547, 2.007197181228547)
_width = (711.4144017299017, 7.199998696645025, 2.793601155281067)
_issue = (0.3860114298698445, 1.0, 1.0, 21.305359711750164)
_mix = {
    "rates": {"L": 0.45353313389130223, "D": 0.9292469988923346, "V": 0.6917128321173847},
    "a": 1.9458335073944293,
    "b": 19.805748718571945,
}
_cast = {
    "base_extra": 2.9451329644480495,
    "bf_extra": 2.333729125579649,
    "packet_extra": 10.390306969637088,
    "overlap": 0.2657543014464743,
    "read_share": 0.09387274991732127,
}
_ops = {
    "exp": {"L": 17.414583635400053, "I": 3.7604166285139704},
    "log": {"L": 17.408333527176485, "I": 3.7598957684773873},
    "div": {"L": 44.29791539829846, "I": 10.413541652572652},
}

REF_GRID = 131072
# The fitted packet and rsqrt coefficients use counts per four SIMD events.
# The graph already enumerates all warps in each CTA. Dividing by the launch
# warp count instead would give different prices to identical event totals.
REF_WARPS = 4
REF_SCALE = REF_GRID / (1000 * APS)


def alu(kind):
    if kind in ('div', 'log', 'exp'):
        r = _ops[kind]
        return r['L'], r['I']
    return SCALAR


def memory(byte_count, vector, span):
    # One charge for actual bytes, independent of the number of window views.
    bias, a, c = _width
    correction = (bias + a * log2(256 / min(256, max(128, span))) + c * log2(vector)) / (bias + 2 * c)
    return byte_count * correction * REF_US * 1000 * APS / 2**30


def linear_request(q):
    """Linear part of the window pressure model at REF_GRID."""
    return 402.4384021759033 * q


def limits(graph):
    ev = graph.events

    def demand(test):
        return REF_SCALE * fsum(e.issue for e in ev if test(e))

    x = demand(lambda e: e.kind in ('permute', 'packed_perm', 'shuffle'))
    scratch = demand(lambda e: e.port == 'exchange' and e.kind not in ('permute', 'packed_perm', 'shuffle'))
    arithmetic = demand(lambda e: e.port == 'alu')
    div = demand(lambda e: e.kind == 'div')
    log = demand(lambda e: e.kind == 'log')
    n = len(graph.packets) / REF_WARPS
    j = fsum(v * w for v, w in zip((x, scratch, arithmetic, n), _issue, strict=True))
    rates = _mix['rates']
    k = (_mix['a'] * (log * rates['L'] + div * rates['D'] + (arithmetic - div - log) * rates['V']) + _mix['b'] * n)
    types = {p.dtype for p in graph.packets.values()}
    if types <= {'f16', 'bf16'}:
        ci = demand(lambda e: e.kind == 'extf')
        co = demand(lambda e: e.kind == 'truncf')
        bf_in = any(p.dtype == 'bf16' and p.direction == 'load' for p in graph.packets.values())
        bf_out = any(p.dtype == 'bf16' and p.direction == 'store' for p in graph.packets.values())
        extra = _cast['base_extra']
        share = _cast['read_share']
        j += (_cast['packet_extra'] * n - _cast['overlap'] * (x + scratch) + extra * (ci + co) + 2 * _cast['bf_extra'] *
              (share * ci * bf_in + (1 - share) * co * bf_out) + 40 * sum(e.kind == 'rsqrt' for e in ev) / REF_WARPS)
        issue = j
    else:
        issue = max(j, k)
    b = demand(lambda e: e.port == 'memory')
    q64 = sum(len(p.masks64) for p in graph.packets.values())
    q128 = sum(len(p.masks128) for p in graph.packets.values())
    q = (q64 + q128) / 256
    request = linear_request(q)
    # Keep the explicit barrier correction within the original structural domain.
    if (graph.reductions == 0 and types == {'f16'} and graph.grid == REF_GRID and graph.program.warps == REF_WARPS
            and graph.split and len(graph.accesses) == 2
            and all(len(a.offsets) == 1024 for a in graph.accesses.values())):
        request += 2.914 * max(q - 1, 0)**2
    factor = graph.grid / REF_GRID
    bounds = dict(B=b * factor, request=request * factor, M=max(b, request) * factor,
                  H=max(x + scratch, issue) * factor, R0=(x + scratch) * factor, issue=issue * factor,
                  read_write_Q64=q64, read_write_Q128=q128)
    return bounds
