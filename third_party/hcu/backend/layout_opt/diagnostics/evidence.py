"""Read-only, candidate-local evidence from a completed Wave receipt.

This module is deliberately downstream of selection. The live decision and the
measurements collected after it are distinct even if they describe the same IR.
"""
from itertools import combinations

from ..registry import RECEIPT_MODELS

from ..core.identity import candidate_key
from ..core.evidence import resource_evidence
from ..core.observations import (
    check_identity as _check_identity, index_rows as _index, observation as _observation, read_model as _read_model,
)

SCHEMA = "hcu-wave-evidence-v1"
MODELS = RECEIPT_MODELS
OPPOSITION = ("capacity", "risk", "margin")
DEFINITE = ("support", *OPPOSITION)


def disagreements(observations):
    """Only opposite actionable judgments on one candidate form a conflict."""
    pairs = []
    for (a, left), (b, right) in combinations(sorted(observations.items()), 2):
        if right["verdict"] == "support":
            a, b, left, right = b, a, right, left
        if left["verdict"] == "support" and right["verdict"] in OPPOSITION:
            pairs.append(dict(pro=a, con=b, kind=right["verdict"],
                              shadow="shadow" in (left["origin"], right["origin"])))
    return pairs


def collect_evidence(report):
    """Normalize a live or deserialized report; never run or feed a selector.

    Missing model keys mean no candidate-local record, not rejection. Live
    observations take precedence over overlapping shadow replays.
    """
    pool = report["unified_cost"]
    baseline = report["unified_baseline"]
    if baseline is None or not report.get("deployment_action"):
        raise ValueError("a completed decision with a frozen reference is required")
    ref = candidate_key(baseline)
    if tuple(pool["reference"]) != ref:
        raise ValueError("Wave evidence has a different reference")
    rows = _index(report["unified_rows"])
    _check_identity(rows[ref], baseline)
    _check_identity(rows[ref], pool.get("reference_identity") or {})
    decisions = _index(pool["decisions"])
    event = _index(report["unified_event_evidence"])
    if set(decisions) != set(event) or ref in decisions or not set(decisions) <= rows.keys():
        raise ValueError("candidate set differs from the frozen decision pool")
    shadow = report.get("wave_shadow", {})
    if shadow and (shadow.get("schema") != "hcu-wave-shadow-v1" or shadow.get("used_for_selection") is not False):
        raise ValueError("invalid shadow evidence origin")
    rank = {candidate_key(item): n for n, item in enumerate(pool["admitted"], 1)}
    if not rank.keys() <= decisions.keys():
        raise ValueError("admitted candidate outside frozen pool")
    attempts = _index(report.get("backend_attempts", ()))
    chosen = (report.get("selected_num_warps"), report.get("selected_trial"))
    points = _index(point for group in report.get("wave_generation", {}).get("normal_ttgir_checked", {}).values()
                    for point in group if "trial" in point)
    observed = {}
    scopes = {}
    for name in MODELS[1:]:
        for origin, group in (("shadow", shadow.get("models", {})), ("live", report)):
            model = group.get(name)
            if not isinstance(model, dict):
                continue
            scopes.setdefault(name, {})[origin] = {
                key: model[key] for key in ("policy", "reason", "rejected", "unavailable", "decision")
                if isinstance(model.get(key), str)}
            values = _read_model(name, model, rows, origin)
            for key, value in values.items():
                if key in decisions:
                    observed.setdefault(key, {})[name] = value

    audit = report.get("wave_risk")
    if audit is not None:
        removed = _index(audit["removed"])
        retained = [tuple(key) for key in audit["retained"]]
        if (not removed.keys() <= rank.keys() or retained != [key for key in rank if key not in removed]
                or removed.keys() & attempts.keys() or chosen in removed):
            raise ValueError("risk review contradicts frozen order or backend attempts")
        effective = {key: n for n, key in enumerate(retained, 1)}
        for key, check in _index(audit["resource_checks"]).items():
            obs = check["observation"]
            if key not in rank or (obs is not None and obs.get("origin") != "review"):
                raise ValueError("invalid resource review")
            if obs is not None:
                observed.setdefault(key, {})["resource_fallback"] = obs

    def identity(key):
        row = rows[key]
        return dict(num_warps=key[0], trial=key[1], early_sha256=row["materialized_input_sha256"],
                    projection_sha256=row.get("early_input_sha256", row.get("input_sha256")),
                    **({"physical_input_sha256": row["physical_input_sha256"]} if "physical_input_sha256" in row else {}),
                    normal_abi_sha256=points.get(key, {}).get("normal_ttgir_sha256"))

    candidates = []
    for key, decision in sorted(decisions.items()):
        row = rows[key]
        _check_identity(row, event[key])
        _check_identity(row, decision)
        views = {"event": _observation(event[key], origin="live"), **observed.get(key, {})}
        views["event"].update(throughput=event[key].get("throughput_bound_speedups", []),
                              service=event[key].get("supported_service_speedups", []))
        attempt = attempts.get(key, {})
        selected = key == chosen
        candidates.append(dict(**identity(key), models=views, conflicts=disagreements(views),
                               normal_verified=key in points, backend_verified=attempt.get("status") == "backend-compilable",
                               projection_failure=row.get("failure"), backend=attempt.get("status", "not-attempted"),
                               backend_reason=attempt.get("reason"), selected=selected, rank=rank.get(key),
                               chain=decision.get("evidence_sources", ()), source=decision.get("source"),
                               admitted=decision["admitted"], comparable=decision["comparable"],
                               blocked=decision["blocked"], reason=decision.get("rejection")))
        if audit is not None:
            candidates[-1].update(effective_rank=effective.get(key),
                                  risk_reason=removed.get(key, {}).get("reason"))
    return dict(**({"wave_risk": audit} if audit is not None else {}),
                schema=SCHEMA, fixed_program_sha256=report["fixed_program_sha256"],
                reference=identity(ref), models=MODELS, dispatch=scopes,
                profiles=report.get("unified_profiles", []), shadow_errors=shadow.get("errors", {}),
                event_reference_failure=baseline.get("failure"), policy=report.get("selection_policy"),
                deployment=report["deployment_action"], fallback=report.get("fallback_reason"),
                candidates=candidates)


def main():
    """Read an archived compile receipt without running compilation or pricing."""
    import argparse
    import gzip
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("receipt", type=Path)
    receipt = parser.parse_args().receipt
    raw = receipt.read_bytes()
    doc = json.loads(gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw)
    print(json.dumps(collect_evidence(doc.get("layout_analytic_search", doc)), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
