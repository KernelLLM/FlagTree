"""Verified elimination of a cross-wave magnitude reduction at an already chosen width."""
import json
from math import fsum, prod

from ...policy import nonmatrix_width as nm
from ...policy import width_cost as width
from ...policy.nonmatrix_width import _require
from .transport_estimate import physical_profile
from ...core.identity import candidate_key
from ...core.cost import DEFAULT_ADMISSION, DIRECTION_ADMISSION

POLICY = "normal-local-reduction-v1"


def _sites(module, native):
    sites = json.loads(native.early_collective_supply_facts(module))["collective_sites"]
    folds, stores = nm._writeback(module)
    _require(sites and len(sites) == len(folds) and stores, "incomplete reduction writes")
    return sites, folds, stores


def check_rewrite(head, candidate, native):
    """Reject a changed summation tree or a different store even before ordinary ranking."""
    before, folds, stores = _sites(head, native)
    after, other, outputs = _sites(candidate, native)
    _require(folds == other and stores == outputs and len(before) == len(after), "unbound reduction or writeback")
    removed = 0
    for left, right, (op, magnitude) in zip(before, after, folds, strict=True):
        keys = ("operation", "axis", "axis_elements", "axis_groups", "lane_axis_rank")
        _require(all(left[k] == right[k] for k in keys) and left["operation"] == "tt.reduce",
                 "lane ownership or extent differs")
        if left["warp_axis_rank"] == right["warp_axis_rank"]:
            _require(left["register_axis_rank"] == right["register_axis_rank"], "changed an independent tree")
            continue
        _require(magnitude and op in ("arith.maxnumf", "arith.minnumf")
                 and left["warp_axis_rank"] > 0 and right["warp_axis_rank"] == 0
                 and left["register_axis_rank"] + left["warp_axis_rank"] == right["register_axis_rank"],
                 "unproved change of reduction order")
        removed += 1
    _require(removed == 1, "expected one localized reduction")


def compare(head, updated, a, b, *, admission=DEFAULT_ADMISSION):
    """Both transport endpoints and the resource envelope have to agree."""
    _require(head["width"] == updated["width"] and not updated["program"]
             and head["regions"].keys() == updated["regions"].keys() and len(updated["regions"]) == 1,
             "incomparable work")
    x, y = head["totals"], updated["totals"]
    _require(x[:3] == y[:3] and all(q <= p for p, q in zip(x[3:], y[3:], strict=True)),
             "global memory, arithmetic or exchange grew")
    _require(x[6] == y[6] + 1 and x[5] == y[5] + 2 and a["total_barriers"] > b["total_barriers"],
             "no net CTA synchronization reduction")
    _require(a["memory"] == b["memory"] and a["stores"] == b["stores"], "writeback changed")
    _require([d[:5] for d in a["domain"]] == [d[:5] for d in b["domain"]], "reduction contract changed")
    _require(all(n <= o for o, n in zip(a["words"], b["words"], strict=True))
             and all(n >= o for o, n in zip(a["waves"], b["waves"], strict=True)),
             "register or residency regression")
    _require(len(a["cost"]) == len(b["cost"]) == 2 and all(nm._positive(v) for v in (*a["cost"], *b["cost"])),
             "missing costs")
    minimum = min(a["cost"]) / max(b["cost"])
    _require(admission.qualifies_speedup(minimum), "insufficient worst-case margin")
    return dict(minimum=minimum, mean=fsum(a["cost"]) / fsum(b["cost"]))


def refine(pool, queue, report, proposals, options, grid, native, load, measure):
    """Only compare an extra proposal with the approved non-matrix T0 at the same width."""
    if not queue or queue[0].get("source") != width.POLICY or queue[0]["trial"]:
        return pool
    head = queue[0]
    w = head["num_warps"]
    if w <= options.num_warps or not head.get("width_candidate_abi"):
        return pool
    review = report.get("width_cost", {})
    proof = review.get("nonmatrix_review", {})
    active = [v for v in proof.get("checks", ()) if v["accepted"] and v["num_warps"] == w]
    from ...policy.decision import request_exchange_service, verified_normal_member
    peers = [v for v in pool["decisions"] if v["num_warps"] == w and candidate_key(v) in proposals
             and v["trial"] > 0 and (nm.repriceable(v) or request_exchange_service(report, v))]
    if len(active) != 1 or len(peers) != 1:
        return pool
    peer, check = peers[0], active[0]
    audit = dict(policy=POLICY, head=[w, 0], key=candidate_key(peer))
    report["local_reduction"] = audit
    try:
        profile = physical_profile(options)
        record, = [x for x in review["candidates"] if x["num_warps"] == w and x["trial"] == 0 and x["admitted"]]
        before = record["inventory"]
        _require(before["normal_with_abi_sha256"] == head["width_candidate_abi"]
                 and review["reference"]["normal_with_abi_sha256"] == head["width_reference_abi"],
                 "width decision changed")
        member = verified_normal_member(report, peer)
        current = width._observe(member, load, options, grid, native, measure, profile)
        raw = current.pop("_nonmatrix")
        b = audit["candidate"] = nm.observe(current, raw, profile, grid)
        a = check["candidate"]
        from ...policy.decision import active
        admission = DIRECTION_ADMISSION if active(report) else DEFAULT_ADMISSION
        audit.update(compare(before, current, a, b, admission=admission))
        if any(s[2] for s in a["memory"]) and prod(grid) <= profile["caps"]["compute_units"]:
            actual = audit["active_candidate"] = nm._active_grid(current, raw, grid, profile)
            _require(nm._active_ratio(check["active_candidate"], actual) >= 1, "active demand regression")
        binding = {k: current[k] for k in ("normal_sha256", "normal_with_abi_sha256")}
        audit.update(winner=candidate_key(peer), previous=peer, binding=binding)
        return width.promote_variant(pool, head, peer, binding, POLICY,
                                     service_minimum=audit["minimum"] if active(report) else None)
    except (KeyError, ValueError, TypeError, RuntimeError, ArithmeticError, AttributeError, IndexError, OSError) as exc:
        audit["unavailable"] = str(exc)
        return pool
