"""Optional C550 v2 diagnostics. No benchmark data or instruction prices at inference."""
from ..v2.model import _analyze


def _windows(facts):
    """Byte offsets are relative to the start of this CTA's full output tile."""
    tr, tc = facts["threads_per_warp"]
    wr, wc = facts["warps_per_cta"]
    chunk_bytes = tc * facts["size_per_thread"][1] * 4
    for row in range(64):
        base = (row // tr % wr) * wc
        for offset in range(0, 256, 64):
            start = row * 256 + offset
            spans = []
            for col in range(offset, offset + 64, chunk_bytes):
                owner = base + col // chunk_bytes % wc
                lo = row * 256 + col
                if spans and spans[-1][0] == owner:
                    lo = spans.pop()[1]
                spans.append((owner, lo, row * 256 + col + chunk_bytes))
            yield dict(offset=start, writers=tuple(sorted({w for w, _, _ in spans})), spans=tuple(spans))


def _reductions(graph):
    f = graph["facts"]
    warps = f["warps_per_cta"]
    extent = tuple(64 // (t * w) for t, w in zip(f["threads_per_warp"], warps))
    w = len(graph["warps"])  # All waves do local work, even for a private reduction.
    for node in graph["ops"]:
        if node["kind"] != "reduce":
            continue
        axis = node["axis"]
        g, s = extent[1 - axis], extent[axis] - 1
        # Logical binary folds. No native instruction count is claimed.
        yield dict(op_id=node["id"], stage=node["stage"], axis=axis, combiner=node["op"].removeprefix("reduce."), g=g,
                   s=s, w=w, warps_per_result=warps[axis], R_L=s, R_I=(g - 1 if s else 0), D_I=w * g * s)


def diagnose(ttgir):
    """Add unpriced local folds and 64-byte output windows to a single v2 result."""
    analysis = _analyze(ttgir)
    if analysis is None:
        return None
    result, graph = analysis
    return dict(**result, ops=graph["ops"], reductions=list(_reductions(graph)),
                windows64=list(_windows(graph["facts"])))
