"""Opt-in local pricing experiments. These proxies are not deployment bounds."""

from dataclasses import replace

from ..core.pricing import ServicePrice


# Each scenario references the current profile. The upper endpoint models
# serial issue of all listed terms. No inference about real lowering or
# hardware bounds is made, especially for i1 materialization and fused FMA.
_PROBES = {
    "arith.andi|scalar:i1,scalar:i1->scalar:i1": ("arith.addi|scalar:i32,scalar:i32->scalar:i32",) * 2,
    "arith.subi|tensor:i64,tensor:i64->tensor:i64": ("arith.subi|tensor:i32,tensor:i32->tensor:i32",) * 2,
    "math.fma|scalar:f32,scalar:f32,scalar:f32->scalar:f32": (
        "arith.mulf|scalar:f32,scalar:f32->scalar:f32", "arith.addf|scalar:f32,scalar:f32->scalar:f32"),
}


def semantic_probe(catalog, lookup):
    if lookup["table"] != "semantic_services" or not lookup["missing"]:
        return None
    key, = lookup["keys"]
    anchors = _PROBES.get(key)
    if not anchors:
        return None
    quotes = [catalog.semantic(k) for k in anchors]
    if any(q.evidence == "unknown" for q in quotes):
        return None
    a, b = quotes
    x, = a.demands
    y, = b.demands
    if (x.resource, x.scope, x.unit) != (y.resource, y.scope, y.unit):
        return None
    intervals = (x.interval_ns, x.interval_ns + y.interval_ns)
    latencies = (a.latency_ns, a.latency_ns + b.latency_ns)
    demand = replace(x, interval_ns=intervals[1], interval_bounds_ns=intervals)
    return ServicePrice("assumption", "diagnostic:one-or-serial:" + "+".join(anchors),
                        latencies[1], (demand,), latency_bounds_ns=latencies)
