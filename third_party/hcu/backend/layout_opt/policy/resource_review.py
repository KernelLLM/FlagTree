"""Resolve conditional risks once, within the frozen Normal pair that owns them."""

from math import ceil, prod
from types import SimpleNamespace

from ..core.cost import (
    RESOURCE_LOST_ISSUE_PARTITIONS, RESOURCE_NOMINAL_MARGIN, RESOURCE_NO_INDEPENDENT_REDUCTION,
    RESOURCE_UNPRICED_WORK, WaveAdmission, valid_cost,
)
from ..core.identity import candidate_key

_MATRIX = "matrix issue is outside this projection"
_LOCAL = {"gather physical packets unresolved": "gather", "scan physical work unresolved": "scan"}
_MATRIX_GATES = {RESOURCE_UNPRICED_WORK, RESOURCE_LOST_ISSUE_PARTITIONS, RESOURCE_NOMINAL_MARGIN,
                 RESOURCE_NO_INDEPENDENT_REDUCTION}


def covers_groups(supply, grid, units, partitions):
    """Check the actual group set and every joint slot, including the smaller tail."""
    if not supply or supply.get("compensated") is not True or min(grid, units, partitions) <= 0:
        return False
    groups = {grid // min(units, grid), ceil(grid / units)}
    if (supply.get("grid_ctas"), supply.get("compute_units"), supply.get("partitions")) != (grid, units, partitions):
        return False
    limits = supply.get("resident_scenarios")
    if not limits or len(limits) != 2:
        return False
    for count in groups:
        schedules = supply.get("group_rounds", {}).get(str(count), {})
        for mode in ("capacity", "packed", "unpacked"):
            slots = min(count, max(side.get(mode, 0) for side in limits))
            rounds = schedules.get(mode, ())
            if slots <= 0 or len(rounds) != slots or any(not 0 < new <= old for old, new in rounds):
                return False
    return True


def _bound(entry, row):
    cap = entry.get("normal_lds_capacity") or {}
    return (cap.get("available") is True and row.get("physical_input_sha256")
            and entry.get("physical_input_sha256") == cap.get("normal_sha256") == row["physical_input_sha256"]
            and row.get("normal_ttgir_sha256") and cap.get("normal_with_abi_sha256") == row["normal_ttgir_sha256"]
            and entry.get("materialized_input_sha256") == row["materialized_input_sha256"]
            and entry.get("normal_resource_observation") and not row.get("ordinary_event_identity_conflict"))


def _matrix_review(record, pair, source, normal, grid, profile):
    if not (RESOURCE_LOST_ISSUE_PARTITIONS in record["rejected"] and set(record["rejected"]) <= _MATRIX_GATES):
        return False
    before, after = pair
    if (source.get("normal_sha256") != before["physical_input_sha256"]
            or normal.get("reference_normal_sha256") != before["physical_input_sha256"]
            or normal.get("normal_sha256") != after["physical_input_sha256"]
            or normal.get("physical_guard") or not normal.get("control_sha256")
            or not normal.get("path_cost_breakdown", {}).get("available")):
        return False
    caps = profile["hardware_profile"]["resources"]
    return covers_groups(normal.get("matrix_supply"), prod(grid), caps["compute_units"]["value"],
                         profile["compute_partitioning"]["count"])


def _review_transport(pair, rows, inventories, payload):
    """Read the typed service behind a resource envelope with unpriced exchange."""
    from ..models.exchange.transport_difference import compare
    from ..models.exchange.transport_estimate import physical_profile

    if (not payload or not all(_bound(entry, row) for entry, row in zip(pair, rows, strict=True))
            or not all(row["normal_ttgir_sha256"] in inventories for row in rows)):
        return None
    arms, closures = [], []
    for entry, row in zip(pair, rows, strict=True):
        data = inventories[row["normal_ttgir_sha256"]]
        arms.append(dict(normal_sha256=row["physical_input_sha256"], width=row["num_warps"],
                         shared=entry["normal_lds_capacity"]["allocated_bytes"],
                         regions=data["work"]["physical_wave_work"]["per_control_region_invocation"]))
        closures.append(data["closure"])
    profile = physical_profile(SimpleNamespace(layout_analytic_resource_fallback_profile=payload))
    result = compare(*arms, *closures, profile)
    result["candidate_dependencies"] = [row.get("failure") for row in rows]
    return result


def review_pairs(report, records, scores, rows, seed, inventories, grid, profile, minimum, *, payload=None):
    """Annotate receipts. Never modify raw resource prices or an event decision."""
    source = report.get("default_source_cost") or {}
    normal = {candidate_key(x): x for x in source.get("candidates", ())}
    index = {candidate_key(x): x for x in scores}
    origin = report.get("frozen_logical_lineage") or {}
    if (origin.get("layout_only") is not True or not report.get("fixed_program_sha256")
            or origin.get("fixed_program_sha256") != report["fixed_program_sha256"]):
        return
    for record in records:
        if RESOURCE_UNPRICED_WORK not in record["rejected"]:
            continue
        key = candidate_key(record)
        if seed not in index or key not in index or key == seed:
            continue
        pair = index[seed], index[key]
        routes = [(entry.get("normal_resource_observation") or {}).get("conversions_by_route", {}) for entry in pair]
        if routes[0] != routes[1] and routes[0].get("lds", 0) > routes[1].get("lds", 0):
            try:
                if difference := _review_transport(pair, (rows[seed], rows[key]), inventories, payload):
                    record["transport_difference"] = difference
            except (ValueError, RuntimeError, KeyError, ArithmeticError, TypeError, IndexError, AttributeError) as error:
                record["transport_difference"] = dict(unavailable=str(error), decision_authority=False)
        missing = {item for entry in pair for item in
                   (entry.get("normal_resource_observation") or {}).get("unresolved_physical_service", ())}
        local = missing.intersection(_LOCAL)
        if not local and missing != {_MATRIX}:
            continue
        scope = "matrix" if not local else "+".join(sorted(_LOCAL[name] for name in local))
        review = dict(scope=scope, state="unknown", missing=sorted(missing))
        record["service_review"] = review
        if not all(_bound(entry, rows[k]) for entry, k in zip(pair, (seed, key), strict=True)):
            review["reason"] = "unbound-normal-pair"
            continue
        review.update(reference_sha256=pair[0]["physical_input_sha256"],
                      candidate_sha256=pair[1]["physical_input_sha256"])
        if scope == "matrix":
            if _matrix_review(record, pair, source.get("reference") or {}, normal.get(key, {}), grid, profile):
                # Reopen only a matrix-aware service comparison. Nothing here
                # admits a layout or erases non-matrix work or dependencies.
                review.update(state="matrix-comparison-required", discharged=[RESOURCE_LOST_ISSUE_PARTITIONS])
            continue
        if len(missing) != 1 or record.get("cost_comparable") is not True:
            review["reason"] = "incomplete-physical-domain"
            continue
        try:
            if scope == "gather":
                from ..models.exchange.gather_difference import compare
            else:
                from ..models.exchange.scan_difference import compare
            sides = [inventories[rows[k]["normal_ttgir_sha256"]] for k in (seed, key)]
            result = compare(sides[0]["text"], sides[1]["text"], before=pair[0] | sides[0],
                             after=pair[1] | sides[1], record=record, grid=grid, profile=profile,
                             **({"admission": WaveAdmission(minimum)} if scope == "gather" else {}))
            review["difference"] = result
            # This proof can only discharge its own missing service. Keep
            # all allocation, physical supply, CTA and gain requirements.
            envelope = record.get("envelope_speedup")
            # Equal unpriced work cancels in an absolute difference only.
            # A structural ratio alone cannot certify a relative margin.
            lower = result.get("conservative_speedup")
            if result.get("proved") is True and not valid_cost(lower):
                review["reason"] = "direction-only-without-relative-margin"
            if (result.get("proved") is True and record["rejected"] == [RESOURCE_UNPRICED_WORK]
                    and valid_cost(envelope) and valid_cost(lower)
                    and WaveAdmission(minimum).qualifies_speedup(min(lower, envelope))):
                review.update(state="local-work-covered", discharged=[RESOURCE_UNPRICED_WORK])
        except (ValueError, RuntimeError, KeyError, ArithmeticError, TypeError, IndexError, AttributeError) as error:
            review["reason"] = "local-comparison-unavailable:" + str(error)[:160]
