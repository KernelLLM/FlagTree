"""Apply a common measured MMAC scenario to an already frozen candidate pool."""

import math


SCENARIOS = ("primary_ns", "lower_ns", "upper_ns", "shared_issue_upper_ns",
             "eight_trip_primary_ns", "eight_trip_shared_issue_upper_ns")


def candidate_key(row):
    return row["num_warps"], row["trial"]


def physical_key(row):
    return row["num_warps"], row["input_sha256"]


def rank_score(row, field, initial):
    return row[field], row["num_warps"] != initial, *candidate_key(row)


def apply_measured_mmac_windows(ranked, structural_scores, initial):
    """Require a common versioned MMAC price for every dot in the pool."""
    pool_complete = {candidate_key(row) for row in ranked} == structural_scores.keys()
    matched = {}
    signatures = {}
    rows = []
    for row in ranked:
        key = candidate_key(row)
        score = structural_scores.get(key, {})
        model = score.get("mmac_window_model", {})
        count = model.get("static_dot_count")
        view = dict(num_warps=key[0], trial=key[1], static_dots=count,
                    matched_dots=model.get("matched_dot_count"),
                    failure=model.get("failure"), operations=model.get("operations", []))
        rows.append(view)
        if model.get("complete") is not True or not count:
            continue
        operations = model["operations"]
        scenario = score.get("mmac_window_scenarios", {})
        if (count != model["matched_dot_count"] or count != len(operations) or
                any(not item["matched"] or item["dot_ordinal"] != ordinal
                    for ordinal, item in enumerate(operations)) or
                any(not isinstance(scenario.get(field), (float, int)) or
                    not math.isfinite(scenario[field]) or scenario[field] < 0
                    for field in SCENARIOS)):
            raise ValueError("invalid measured MMAC structural scenario")
        signatures[key] = tuple(item["service"] for item in operations)
        matched[key] = scenario

    summary = dict(schema="early-mmac-window-pool-v1", applied=False, candidates=len(structural_scores),
                   structurally_ranked_candidates=len(ranked),
                   fully_matched_candidates=len(matched), matches=rows)
    if pool_complete and all(row["static_dots"] == 0 for row in rows):
        summary["status"] = "no-matrix-candidates"
        return ranked, summary
    if not pool_complete or len(matched) != len(ranked) or len(set(signatures.values())) != 1:
        summary["status"] = "pool-lacks-common-measured-mmac-contract"
        return ranked, summary

    revised = []
    best = {field: None for field in SCENARIOS}
    for row in ranked:
        candidate = candidate_key(row)
        scenario = matched[candidate]
        revised.append(dict(row, baseline_service_demand_ns=row["service_demand_ns"],
                            service_demand_ns=scenario["primary_ns"],
                            eight_trip_demand_ns=scenario["eight_trip_primary_ns"],
                            mmac_window_scenarios={field: scenario[field] for field in SCENARIOS}))
        for field in SCENARIOS:
            value = (scenario[field], row["num_warps"] != initial, *candidate)
            if best[field] is None or value < best[field][0]:
                best[field] = value, row
    revised.sort(key=lambda row: rank_score(row, "service_demand_ns", initial))
    primary = revised[0]
    summary.update(status="common-measured-mmac-contract", applied=True,
                   dot_services=list(next(iter(signatures.values()))),
                   first_choice_changed=physical_key(primary) != physical_key(ranked[0]),
                   first_choice_stable=all(physical_key(primary) == physical_key(row)
                                           for _, row in best.values()),
                   scenario_first={field: dict(num_warps=row["num_warps"], trial=row["trial"],
                                              input_sha256=row["input_sha256"], score_ns=value[0])
                                   for field, (value, row) in best.items()})
    return revised, summary
