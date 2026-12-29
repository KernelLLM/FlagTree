"""Last-resort, conditional Normal comparisons. Never read measured performance."""
from ..core.cost import RESOURCE_ADMISSION_SOURCE, RESOURCE_UNPRICED_WORK, valid_cost
from ..core.identity import candidate_key
from ..models.partition_placement import UNRESOLVED
from .authority import may_compare_normal_service
from .qualification import EVENT

RULE = "conditional-local-direction-v1"


def _gain(values):
    return bool(values) and all(valid_cost(v) and v > 1 for v in values)


def placement(base, row):
    """Compare identical CU mapping policies, not opposing placement extremes.

    This is conditional on balanced rotation. Require corroboration from total
    work, the critical path and demand in every profile. Do not claim a bound
    for adversarial partition placement.
    """
    if row["trial"] or row["num_warps"] >= base["num_warps"]:
        return None
    prices = {}
    for old, new in zip(base["scenarios"], row["scenarios"], strict=True):
        name = old["profile_sha256"]
        a, b = old["partition_placement"], new["partition_placement"]
        if (not name or name in prices or name != new["profile_sha256"] or a.get("gap")
                or b.get("gap") != UNRESOLVED or new.get("deployment_ineligible_reasons")
                or any(p.get("failure") or "calendar_demand_pruned" in p for p in (old, new))
                or any(p.get("hard_veto") is not False or not p["bounds"]["complete_pure_work"]
                       or p["bounds"]["cta_to_cu_map"] != "native-round-robin-fixed" for p in (a, b))
                or any(a[k] != b[k] for k in ("partitions", "grid_ctas", "compute_units"))
                or a["waves_per_cta"] != base["num_warps"] or b["waves_per_cta"] != row["num_warps"]
                or b["grid_ctas"] // b["compute_units"] * b["waves_per_cta"] < b["partitions"]):
            return None
        pairs = [(old[k], new[k]) for k in ("predicted_ns", "critical_path_ns", "resource_demand_ns")]
        pairs.extend((a["bounds"][k], b["bounds"][k]) for k in ("total_valu_ns", "largest_cu_valu_ns"))
        if any(not valid_cost(x) or not valid_cost(y) or x <= y for x, y in pairs):
            return None
        prices[name] = old["predicted_ns"] / new["predicted_ns"]
    return prices or None


def _collective(metrics):
    old, new = metrics["retained_shared_conversions"]
    waves, next_waves = metrics["resident_waves"]
    ratios = metrics["predicted"]
    if (old > new == 0 and next_waves >= waves > 0 and len(ratios) == 2 and _gain(ratios)
            and all(metrics.get(k) is True for k in (
                "observable_shared_conversion", "nonincreasing_total_live_words", "shared_decrease",
                "preserves_collective_kind", "less_collective_work", "latency_nonincrease", "base_nonworse"))):
        return dict(zip(("nominal", "eight-trip"), ratios))


def _transport(base, row, record):
    """A missing global price can leave a separately bound exchange removable."""
    diff = record["transport_difference"]
    proof = record["paired_work"]
    if (not record["cost_comparable"] or set(record["rejected"]) != {RESOURCE_UNPRICED_WORK}
            or not {"barriers", "on_chip_exchange_bytes", "lds_bytes"} <= set(proof["reductions"])
            or any(d["reference_sha256"] != base["physical_input_sha256"]
                   or d["candidate_sha256"] != row["physical_input_sha256"] for d in (proof, diff))
            or not diff["regions"]):
        return None
    for region in diff["regions"].values():
        for kind in ("issue_ns", "dependency_ns"):
            lo, hi = region[kind]["delta"]
            if not valid_cost(lo) or not valid_cost(hi) or lo > hi:
                return None
    prices = {k: record[k] for k in ("nominal_speedup", "eight_trip_speedup", "envelope_speedup")}
    return prices if _gain(prices.values()) else None


def _narrow(report, base, row, item):
    """Equal-payload issue relief under a fully supplied CTA queue.

    Retain every throttled quota as a stress check on the upper endpoint.
    At and above the reference residency compare both matched endpoints.
    This does not prove dominance for independent queue depths or masks.
    """
    from math import prod
    from ..models.control.grid_completion import _batches
    from ..models.control.width_service import POLICY
    from .width_cost import _read_relief

    if row["trial"] or set(item["resource_rejections"]) - {
            RESOURCE_UNPRICED_WORK, "nominal-or-loop-advantage-below-minimum"}:
        return None
    width = report["width_cost"]
    key = candidate_key(row)
    issue, = (x for x in width["issue_read_checks"] if candidate_key(x) == key)
    if not issue["safe"] or not _read_relief(issue["reference"], issue["candidate"]):
        return None
    proof, = (p["paired_service"] for p in width["nonmatrix_review"]["checks"]
              if p["num_warps"] == key[0] and "paired_service" in p)
    n, units = proof["grid_ctas"], proof["compute_units"]
    fixed = report["fixed_program"]
    if (not proof["logical_sha256"] or proof["policy"] != POLICY or proof["qualifies"]
            or not proof["context_sha256"] or proof["context_sha256"] != fixed["execution_context_sha256"]
            or n != prod(fixed["grid"]) or not 0 < units < n
            or any(proof[p + "_normal_sha256"] != r["physical_input_sha256"]
                   or proof[p + "_abi_sha256"] != r["normal_ttgir_sha256"]
                   for p, r in (("reference", base), ("candidate", row)))):
        return None
    prices = {}
    hot = (n + units - 1) // units
    for packing in ("packed", "unpacked"):
        a, b = proof["reference_resident"][packing], proof["candidate_resident"][packing]
        if not 0 < a < hot <= b:
            return None
        for quota in range(1, hot + 1):
            expected = [_batches(n, units, min(limit, quota)) for limit in (a, b)]
            for mode in ("overlap", "ordered"):
                point = proof["scenarios"][len(prices)]
                if (point["packing"], point["quota"], point["mode"], point["batches"]) != (
                        packing, quota, mode, expected):
                    return None
                lo, hi = point["reference"]
                low, high = point["candidate"]
                if not all(map(valid_cost, (lo, hi, low, high))) or lo > hi or low > high:
                    return None
                prices[f"{packing}/{quota}/{mode}"] = min(lo / low, hi / high) if quota >= a else hi / high
    return prices if len(prices) == len(proof["scenarios"]) and _gain(prices.values()) else None


def adverse_calendar(base, row):
    """Incomplete coverage may prevent a win without erasing a consistent loss."""
    from .paired_service import _calendar, _profiles
    result = _calendar(_profiles(base, row))
    return result if result and result["direction"] == "slower" else None


def collect(report, pool, staged):
    """Return scoped inputs to resolve(), only after strict and weak review."""
    audit = report["decision_authority"]
    risk = report.get("wave_risk") or {}
    lineage = report.get("frozen_logical_lineage") or {}
    if (pool.get("admitted") or not pool.get("reference") or report.get("wave_secondary")
            or report.get("backend_attempts") or risk.get("removed") or risk.get("errors")
            or audit.get("permits") or any(i.get("qualified") for i in audit["reviews"])
            or not report.get("fixed_program_sha256") or lineage.get("layout_only") is not True
            or lineage.get("fixed_program_sha256") != report["fixed_program_sha256"]):
        return {}
    base = report["unified_baseline"]
    rows = {candidate_key(i): i for i in report["unified_rows"]}
    reviews = {candidate_key(i): i for i in audit["reviews"]}
    events = {candidate_key(i): i for i in report["unified_event_evidence"]}
    resources = ((report.get("resource_fallback") or {}).get("evidence") or {}).get("candidate_admission", ())
    work = {candidate_key(i): i for i in resources}
    collective = report.get("normal_collective_exchange_difference") or {}
    shared = {candidate_key(i): i for i in collective.get("comparisons", ())}
    offers = {}
    for item in pool["decisions"]:
        key = candidate_key(item)
        row, info, event = rows[key], reviews.get(key, {}), events.get(key, {})
        if (not info.get("pair") or info.get("hard") or info.get("conflicts")
                or event.get("admitted") or event.get("blocked") or event.get("comparable")
                or event.get("source") != EVENT or item.get("whole_kernel_time")
                or any(p.get("materialized_input_sha256") != row["materialized_input_sha256"]
                       for p in (event, item))):
            continue
        try:
            post = None
            if key in staged and may_compare_normal_service(item, event, scope="matrix"):
                source = "normal-staged-matrix-service-v1"
                prices, post = staged[key]
            elif item.get("blocked") or item.get("comparable"):
                continue
            elif item["source"] == EVENT and item["rejection"] == "missing-candidate-cost":
                source, prices = EVENT, placement(base, row)
            elif event.get("rejection") != "missing-reference-cost":
                continue
            elif (item["source"] == EVENT and item["rejection"] == "missing-reference-cost"
                  and key[0] == base["num_warps"] and key in shared):
                source = "normal-shared-elimination-v1"
                prices = _collective(shared[key]["metrics"])
            elif (item["source"] == RESOURCE_ADMISSION_SOURCE and key[0] < base["num_warps"]
                  and item["rejection"] == "resource-comparison-unavailable" and key in work):
                source = RESOURCE_ADMISSION_SOURCE
                if key[1] == 0:
                    prices = _narrow(report, base, row, item)
                else:
                    prices = _transport(base, row, work[key])
            else:
                continue
            if not prices or not _gain(prices.values()):
                continue
            # The calendar describes the original Normal, never a changed suffix.
            if post is None and (loss := adverse_calendar(base, row)):
                audit.setdefault("supplement_conflicts", []).append(dict(
                    num_warps=key[0], trial=key[1], source=source, calendar=loss,
                    reason="adverse-paired-calendar"))
                continue
            quote = dict(num_warps=key[0], trial=key[1], source=source, admission_rule=RULE,
                         materialized_input_sha256=row["materialized_input_sha256"],
                         baseline_normal_sha256=base["physical_input_sha256"],
                         normal_projection_sha256=row["physical_input_sha256"],
                         width_reference_abi=base["normal_ttgir_sha256"], width_candidate_abi=row["normal_ttgir_sha256"],
                         comparable=True, blocked=False, admitted=True, rejection=None, whole_kernel_time=False,
                         evidence_sources=list(dict.fromkeys([*item["evidence_sources"], source])),
                         conditional_ratios=prices, minimum_ratio=min(prices.values()), direction_only=True)
            if source == EVENT:
                quote["conservative_speedup"] = quote["minimum_ratio"]
            if post is not None:
                quote["post_layout_binding"] = post.binding
            offers[key] = quote
        except (KeyError, IndexError, ValueError, TypeError, ArithmeticError):
            continue
    return offers
