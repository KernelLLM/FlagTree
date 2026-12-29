"""Conditional comparison of paired width services on one Normal program.

The independent (unrelated scalarization) interval is retained as a stress
diagnostic. Within a matched program, model all common instruction caps per
site. The cells of different sites need not share a cap. Never attach a
probability to a mask, or report a local saving as a kernel ratio.
"""
from math import isfinite, prod

from ..core.receipts import _fingerprint
from ..models.control.packet_partition import covers
from ..models.paired_requests import _ready
from .completion_delta import supply


def quote(ref, arm, a, b, work, profile, grid):
    cells = work.get("packet_partitions")
    if (work.get("proved") is not True or not cells or len(cells) != 2 or not covers(*cells)
            or not work["logical_sha256"] or not work["context_sha256"]
            or work["reference_normal_sha256"] != ref["normal_sha256"]
            or work["candidate_normal_sha256"] != arm["normal_sha256"]
            or not 0 < ref["width"] < arm["width"]
            or any(len(side) != work["sites"] for side in cells)
            or len(a["memory"]) != work["sites"] or a["memory"] != b["memory"]
            or a["stores"] != b["stores"] or a["domain"] != b["domain"]
            or work["projected_payload_difference_bytes"] != [0, 0]
            or grid <= profile["caps"]["compute_units"]):
        return None
    delta = supply(ref, arm, a, b, grid, profile)
    if not delta or not delta["non_regressing"]:
        return None
    for side in (work["reference"], work["candidate"]):
        slots = side["issue_slots"]
        if (len(slots) != 2 or not all(type(x) is int for x in slots) or not 0 <= slots[0] <= slots[1]
                or type(side["scalarized_link_upper_bytes"]) is not int or side["scalarized_link_upper_bytes"] <= 0):
            return None
    ra, rb = a["request_recipe"], b["request_recipe"]
    if (ra["link_ns_per_byte"] != rb["link_ns_per_byte"]
            or ra["latency_ns"] != rb["latency_ns"]
            or not all(isfinite(v) and v > 0 for p in (ra, rb)
                       for v in (p["link_ns_per_byte"], p["packet_ns"], p["latency_ns"]))):
        return None
    # A common active population implies identical projected payload.
    # For segments the cell proof gives link_C <= link_R for any population.
    # Price all allowed issue counts independently even after this proof.
    upper = sum(m[1] for m in b["memory"]) * rb["link_ns_per_byte"]
    if not isfinite(upper) or upper <= 0:
        return None
    caps = max(upper, work["reference"]["scalarized_link_upper_bytes"] * ra["link_ns_per_byte"])
    scenarios = []
    for index, mode in enumerate(("issue", "completion")):
        lo, hi = _ready(ra, work["reference"]["issue_slots"], index)
        low, high = _ready(rb, work["candidate"]["issue_slots"], index)
        if not all(isfinite(t) and t > 0 for t in (lo, hi, low, high, caps)) or high >= lo:
            return None
        # If ready_C <= ready_R and link_C <= link_R, max is monotone.
        # Expose only a guaranteed saving, not a best-case branch.
        scenarios.extend([
            dict(packing="paired", quota="segments", mode=mode, delta=[0., max(hi, caps) - low]),
            dict(packing="paired", quota="payload", mode=mode, delta=[lo - max(high, upper), max(hi, upper) - low]),
        ])
    if any(s["delta"][0] < 0 for s in scenarios) or not any(s["delta"][0] > 0 for s in scenarios):
        return None
    for i, (old, new) in enumerate(delta["endpoints_ns"]):
        if i < 4:
            saving = 0. if abs(old - new) <= 1.e-9 * max(old, new) else old - new
            scenarios.append(dict(packing=str(i // 2), quota="supply", mode=str(i % 2), delta=[saving, saving]))
    return dict(policy="paired-buffer-wave-supply-v1", logical_sha256=work["logical_sha256"],
                context_sha256=work["context_sha256"], scenarios=scenarios,
                reference=ref["normal_sha256"], candidate=arm["normal_sha256"], grid_ctas=grid,
                conditional=True, common_vector_cap=True, dominance="weak",
                inputs_sha256=_fingerprint([profile, grid, ref["width"], arm["width"], work, a, b]))


def verify(report, check, ref, arm):
    """Reprice the conditional comparison from its frozen components."""
    fixed = report["fixed_program"]
    pack = report["width_cost"]["nonmatrix_review"]
    work = check["paired_requests"]
    if (not work.get("context_sha256") or work["context_sha256"] != fixed["execution_context_sha256"]
            or not fixed["grid"] or any(type(n) is not int or n <= 0 for n in fixed["grid"])):
        return False
    proof = quote(ref, arm, pack["bounded_reference"], check["candidate"], work,
                  check["supply_profile"], prod(fixed["grid"]))
    return bool(proof and proof == check["paired_service"])
