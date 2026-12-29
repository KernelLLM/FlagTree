"""Bound the static event simulation independently of the search budget."""

import os


DEFAULT_TASK_BUDGET = 1_000_000
MAX_UNIFIED_TASK_BUDGET = 1_500_000
TASK_BUDGET_ENV = "FLAGTREE_EARLY_ANALYTIC_UNIFIED_TASK_BUDGET"


def unified_task_budget(value=None):
    if value is None:
        value = os.environ.get(TASK_BUDGET_ENV, str(DEFAULT_TASK_BUDGET))
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if type(value) is not int or not DEFAULT_TASK_BUDGET <= value <= MAX_UNIFIED_TASK_BUDGET:
        raise ValueError(f"unified task budget must be between {DEFAULT_TASK_BUDGET} and {MAX_UNIFIED_TASK_BUDGET}")
    return value


def exceeded_task_budget(report):
    failure = report.get("failure") or ""
    return ((failure.startswith("whole-kernel ") and failure.endswith(" task budget exceeded"))
            or failure == "distinct CTA graphs exceed whole-kernel semantic service task budget")
