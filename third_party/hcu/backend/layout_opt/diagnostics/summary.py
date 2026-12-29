"""Summarize an archived layout decision using its published records."""


_GENERATION_FAILURES = {
    "layout-probe-unavailable",
    "layout-generation-failed",
    "online-generation-deadline-all-widths",
}
_EXHAUSTED = {
    "frozen-cost-winners-backend-rejected",
    "secondary-backend-rejected",
    "r17-mechanism-winner-backend-rejected",
    "special-winner-backend-rejected",
    "all-ranked-candidates-rejected",
    "all-comparable-candidates-rejected",
}
_REPORT_FIELDS = {
    "deployment_action", "unified_decision_trace", "unified_cost", "unified_rows", "ranking_only",
}


def _mapping(value, field):
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _rows(record, field):
    rows = record.get(field)
    if rows is not None and (not isinstance(rows, (list, tuple)) or any(not isinstance(row, dict) for row in rows)):
        raise ValueError(f"{field} must be an array of objects")
    return rows


def _candidate(row):
    return row.get("num_warps"), row.get("trial")


def _identity(key):
    if key is None or key == (None, None) or key == [] or key == ():
        return None
    if not isinstance(key, (list, tuple)) or len(key) != 2:
        raise ValueError("candidate identity must contain num_warps and trial")
    warps, trial = key
    return dict(num_warps=warps, trial=trial)


def decision_summary(report):
    """Return a JSON-ready view of the final decision and its static coverage.

    Coverage counts recorded candidates bearing a decision and the subset marked
    comparable. Frozen rows may also include the reference and its aliases.
    A null count means the receipt did not publish the corresponding records.
    """
    report = _mapping(report, "layout_analytic_search")
    if not (_REPORT_FIELDS.intersection(report) or report.get("schema") == "early-analytic-warp-search-v1"):
        raise ValueError("no layout_analytic_search record found")
    trace = _mapping(report.get("unified_decision_trace") or {}, "unified_decision_trace")
    pool = _mapping(report.get("unified_cost") or {}, "unified_cost")
    entries = _rows(trace, "entries")
    frozen = _rows(report, "unified_rows")
    if frozen is None:
        frozen = entries
    decisions = _rows(pool, "decisions")
    admitted = _rows(pool, "admitted")
    if decisions is None and entries is not None:
        decisions = [row for row in entries if row.get("source") is not None]
    if admitted is None and entries is not None:
        admitted = [row for row in entries if row.get("admitted_rank") is not None]

    action = report.get("deployment_action", trace.get("action"))
    reason = report.get("fallback_reason", trace.get("fallback_reason"))
    selected = (report.get("selected_num_warps"), report.get("selected_trial"))
    if selected == (None, None) and trace.get("selected") is not None:
        selected = tuple(trace["selected"])
    attempts = _rows(report, "backend_attempts")
    if attempts is None and entries is not None:
        attempts = [dict(attempt, num_warps=row.get("num_warps"), trial=row.get("trial"))
                    for row in entries for attempt in (_rows(row, "attempts") or ())]
    deployment, source = None, None
    if action == "analytic-layout":
        outcome = "selected"
        deployment = _identity(selected)
        source = (report.get("selection_policy") or next(
            (row.get("selection_policy") for row in reversed(attempts or ())
             if _candidate(row) == selected and row.get("status") == "backend-compilable"), None) or next(
            (row.get("source") for row in decisions or () if _candidate(row) == selected), None))
    elif action == "compiler-default":
        deployment = _identity((report.get("deployed_num_warps"), None))
        source = action
        if reason in _GENERATION_FAILURES:
            outcome = "generation-fallback"
        elif reason in _EXHAUSTED:
            outcome = "candidates-exhausted"
        else:
            outcome = "static-fallback"
    else:
        outcome = "ranking-only" if report.get("ranking_only") else "incomplete"

    counts = trace.get("counts")
    return dict(
        schema="hcu-layout-decision-summary-v1", release=report.get("layout_opt_release"),
        policy=report.get("layout_opt_policy", trace.get("policy")),
        generation_error=report.get("generation_error"), diagnostic_error=report.get("diagnostic_error"),
        action=action, outcome=outcome, deployment=deployment, source=source, fallback_reason=reason,
        reference=_identity(trace.get("reference") or pool.get("reference")),
        coverage=dict(frozen_rows=len(frozen) if frozen is not None else None,
                      decision_candidates=len(decisions) if decisions is not None else None,
                      comparable_candidates=sum(row.get("comparable") is True for row in decisions)
                      if decisions is not None else None,
                      admitted_candidates=len(admitted) if admitted is not None else None),
        dispositions=dict(_mapping(counts, "counts")) if counts is not None else None,
        backend_attempts=[dict(num_warps=row.get("num_warps"), trial=row.get("trial"),
                               source=row.get("selection_policy"), status=row.get("status"), reason=row.get("reason"))
                          for row in attempts] if attempts is not None else None,
    )
