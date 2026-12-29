"""Experimental secondary credit for a fully register-local ordinary reduction.

No width is added or forced.  The existing occupancy, traffic and issue
checks are prerequisites.  Only admit on independent work that disappears,
never on a modeled reduction in unchanged global traffic.
"""
import json
import re

from ...policy import width_cost as width
from ...core.identity import candidate_key, digest
from ...core.cost import RESOURCE_ADMISSION_SOURCE, RESOURCE_NOMINAL_MARGIN, SECONDARY_ADMISSION, valid_cost
from ...policy.dispatch import secondary_event_keys

POLICY = "ordinary-register-reduction-v1"


def _margin_only(row):
    gain = row.get("conservative_speedup")
    return (row.get("trial") == 0 and not row.get("admitted") and row.get("comparable")
            and row.get("source") == RESOURCE_ADMISSION_SOURCE
            and row.get("rejection") == RESOURCE_NOMINAL_MARGIN
            and row.get("resource_rejections") == [RESOURCE_NOMINAL_MARGIN]
            and valid_cost(gain) and gain >= 1.0)


def _credit(before, after, partitions):
    # Reuse the physical supply proof. In particular a loss of issue
    # partitions cannot be paid for by an arithmetic credit.
    if (before["program"] or after["program"] or after["width"] >= before["width"]
            or not before["shared"] or after["shared"] or width.compare(before, after, partitions) != 1.0):
        return None
    gains = []
    for key, left in before["regions"].items():
        right = after["regions"][key]
        # Per region: VMEM bytes, wave packets, duplicate bytes, VALU
        # groups, shuffle words, barriers, cross-wave reductions and LDS.
        if (len(left) != 11 or len(right) != 11 or left[:3] != right[:3]
                or any(right[5:]) or not all(type(v) is int and v >= 0 for v in left + right)):
            return None
        if left == right:
            continue
        if not all(left[3:]) or not all(right[3:5]):
            return None
        gains.extend([left[3] / right[3], left[4] / right[4]])
    floor = min(gains, default=1.)
    return floor if SECONDARY_ADMISSION.qualifies_speedup(floor) else None


def _requests(requests, regions):
    mix = width._issue_mix(requests, regions)
    fields = ("control_region", "kind", "charged_wave_packets", "charged_payload_bytes",
              "segment_bytes", "maximum_wave_issue_slots", "maximum_aligned_segment_requests")
    return dict(mix=mix, operations=[tuple(op[k] for k in fields) for op in requests["operations"]])


def refine(pool, report, options, grid, native, load, measure):
    """Only after all existing width and locality fallback queues are empty."""
    prior = report.get("width_cost") or {}
    base = prior.get("reference") or {}
    risk = report.get("wave_risk") or {}
    if (not base.get("shared") or base.get("program") or pool["admitted"] or report.get("backend_attempts")
            or not getattr(options, "layout_analytic_width_issue", False)
            or not getattr(options, "layout_analytic_width_secondary", False)
            or options.layout_analytic_wave_risk != "reserve-service" or risk.get("errors") or risk.get("removed")
            or "wave_secondary" in report or secondary_event_keys(report)):
        return pool
    previous = {candidate_key(row): row for row in pool["decisions"] if _margin_only(row)}
    entries = [item for item in prior["candidates"] if candidate_key(item) in previous
               and item.get("pressure_ratio") == 1.0 and item.get("comparable")
               and not item.get("admitted") and (item.get("inventory") or {}).get("shared") == 0]
    if not entries:
        return pool
    audit = report["register_reduction"] = dict(policy=POLICY, admitted=False)
    try:
        profile = width.physical_profile(options)
        if (profile["target"] != "gfx936" or tuple(pool["reference"]) != (base["width"], 0)
                or options.num_warps != base["width"] or options.num_ctas != 1):
            raise ValueError("unsupported target or seed")
        matches = []
        for item in entries:
            relief = _credit(base, item["inventory"], profile["partitions"])
            if relief is not None:
                matches.append((item, relief))
        if len(matches) != 1:
            raise ValueError("no unique register-local reduction")
        item, relief = matches[0]
        key = candidate_key(item)
        old = previous[key]
        rows = {candidate_key(r): r for r in report["unified_rows"]}
        if not old.get("materialized_input_sha256") or any(
                r["materialized_input_sha256"] != old["materialized_input_sha256"] for r in (rows[key], item)):
            raise ValueError("unbound ordinary candidate")

        def check(k, expected):
            observed = width._observe(rows[k], load, options, grid, native, measure, profile)
            if not all(observed[field] == value for field, value in expected.items()):
                raise ValueError("ordinary width changed")
            return _requests(observed["issue_requests"], observed["regions"])

        seed = check(tuple(pool["reference"]), base)
        after = item["inventory"]
        candidate = check(key, after)
        audit.update(reference=seed, candidate=candidate, key=key, arithmetic_ratio=relief)
        if not seed["operations"] or seed != candidate:
            raise ValueError("different operation-level VMEM demand")
        choice = dict(num_warps=key[0], trial=key[1], source=POLICY, admitted=True, comparable=True,
                      blocked=False, rejection=None, pressure_ratio=relief,
                      evidence_sources=[*old["evidence_sources"], POLICY],
                      materialized_input_sha256=old["materialized_input_sha256"],
                      baseline_normal_sha256=base["normal_sha256"], normal_projection_sha256=after["normal_sha256"],
                      width_reference_abi=base["normal_with_abi_sha256"],
                      width_candidate_abi=after["normal_with_abi_sha256"])
        signature = digest(json.dumps([pool["reference_identity"], [choice]], sort_keys=True, allow_nan=False))
        audit.update(admitted=True, previous=old)
        return pool | dict(decisions=[choice if d is old else d for d in pool["decisions"]], admitted=[choice],
                           uncovered=[k for k in pool["uncovered"] if tuple(k) != key], admitted_sha256=signature)
    except (ValueError, TypeError, KeyError, ArithmeticError, IndexError, RuntimeError, OSError) as exc:
        audit["reason"] = str(exc)
        return pool


def check_backend(stages, shared):
    if shared != 0:
        raise ValueError("not register-local after lowering")
    assembly = stages["amdgcn"][1]
    for name in ("sgpr_spill_count", "vgpr_spill_count", "private_segment_fixed_size"):
        fields = re.findall(r"(?m)^\s*\." + name + r":\s*(\d+)\s*$", assembly)
        if fields != ["0"]:
            raise ValueError("unproved spill-free lowering")
