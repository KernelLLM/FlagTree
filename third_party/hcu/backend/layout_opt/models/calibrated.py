"""Calibrated phase quotes bound to ordinary layout identities, before election."""

import json

from ..config.presets import policy_setting
from ..core.contributions import Contribution, check_partition
from ..core.cost import valid_cost
from ..core.identity import candidate_key, digest, ordinary_event_identity
from ..providers import load_provider
from ..registry import PRICE_MODELS


GROUPED = "grouped_read_price"
PAGED = "dual_paged_price"
RECURRENCE = "dual_recurrence_price"
LINKED = "linked_matrix_price"

# A complete footprint replaces the matched phase. Never append its price to
# the event calendar or a resource proxy that already includes this work.
SCOPES = {
    GROUPED: ("grouped-read-to-output", ("grouped-read", "grouped-add", "grouped-write")),
    PAGED: ("dual-paged-transfer", ("backing-views", "two-ssa-roots")),
    LINKED: ("linked-paged-matrix", ("operand-supply", "mmac", "output")),
    RECURRENCE: ("dual-recurrence-with-remainder", ("recurrence", "native-remainder")),
}


def _times(quote, required):
    if not isinstance(quote, dict) or not required or set(quote) != set(required):
        raise ValueError("missing or extra calibration regimes")
    return tuple((state, quote[state]) for state in sorted(required))


def _recurrence_parts(point, normal_sha):
    if point["ordinary_ttgir_sha256"] != normal_sha:
        raise ValueError("recurrence projection lost its ordinary input")
    key = tuple(point["identity"])
    lower, times, upper = (point[k] for k in ("optimistic_ns", "predicted_ns", "pessimistic_ns"))
    rest = point["remainder"]
    count = len(times)
    if not count or len(upper) != count or len(lower) != count or not valid_cost(rest["typical_ns"]):
        raise ValueError("incomplete recurrence calibration")
    if not all(valid_cost(x) and valid_cost(y) and valid_cost(z) and x <= y <= z
               for x, y, z in zip(lower, times, upper)):
        raise ValueError("inverted recurrence interval")
    states = [f"process-{i}" for i in range(count)]
    region = Contribution(key, "region", "recurrence", point["physical_point"],
                          tuple((name, value - rest["typical_ns"]) for name, value in zip(states, times)),
                          normal_sha, ("recurrence",))
    residual = Contribution(key, "region", "native-remainder", rest,
                            tuple((name, rest["typical_ns"]) for name in states),
                            normal_sha, ("native-remainder",))
    check_partition((region, residual), SCOPES[RECURRENCE][1])
    return tuple(zip(states, times)), dict(
        lower_ns=lower, upper_ns=upper, cold_dependency_ns=point["cold_dependency_ns"],
        components_ns={region.scope: list(region.scenarios), residual.scope: list(residual.scenarios)},
        projection_sha256=point["normalized_score_ttgir_sha256"], physical_point=point["physical_point"],
        remainder_evidence=rest)


def quote_contribution(name, provider, evidence, point, normal):
    """Normalize an independent observation. No winner fields are consulted."""
    key = tuple(point["identity"])
    scope, coverage = SCOPES[name]
    normal_sha = normal["normal_sha256"]
    facts = dict(normal_with_abi_sha256=normal["normal_with_abi_sha256"])
    limits = ("independent calibration domain only",)
    if name == GROUPED:
        calibration = provider.INDEPENDENT_PRICE["training_sha256"]
        if evidence["calibration"] != calibration:
            raise ValueError("grouped calibration identity mismatch")
        values = _times(point["predicted_ns"], ("distinct", "inplace"))
        facts.update(physical_key=point["key"], grid=evidence["grid"])
    elif name == LINKED:
        calibration = provider.data()["training_sha256"]
        if evidence["calibration"] != calibration:
            raise ValueError("matrix calibration identity mismatch")
        values = (("typical", point["predicted_ns"]),)
        facts.update(physical_key=point["physical_key"], grid=evidence["grid"])
    elif name == PAGED:
        backing = evidence["model"]["backing"]
        record = provider.INDEPENDENT_PRICE["additional"][backing][point["key"]]
        plan = point["independent_plan_sha256"]
        if not plan or plan != record["source_plan_sha256"]:
            raise ValueError("paged plan identity mismatch")
        calibration = digest(json.dumps([provider.PRICE_SHA256, backing, plan]))
        values = _times(point["ns"], provider.SCENARIOS)
        facts.update(physical_key=point["key"], storage=backing, source_plan_sha256=plan,
                     calibrated_reference=record.get("validated_reference_key"),
                     independent_robust_gain=record.get("independent_robust_gain") is True)
    elif name == RECURRENCE:
        calibration = provider.INDEPENDENT_SERVICE["training_sha256"]
        if evidence["model"]["calibration"] != calibration:
            raise ValueError("recurrence calibration identity mismatch")
        values, parts = _recurrence_parts(point, normal_sha)
        facts.update(parts)
        limits += (evidence["remaining_assumption"],)
    else:
        raise ValueError("unknown independent calibration")
    if not isinstance(calibration, str) or not calibration or not normal_sha or not facts["normal_with_abi_sha256"]:
        raise ValueError("missing calibrated or materialized identity")
    facts.update(calibration_sha256=calibration)
    return Contribution(key, "kernel", scope, facts, values, normal_sha, coverage, limits)


def _request(name, provider, ctx, options, grid, native, stage):
    if name == GROUPED and provider.accepts_context(ctx):
        return (ctx,), {}
    if name == PAGED and provider.accepts_context(ctx, options):
        return (ctx,), dict(options=options, native=native, stage=stage,
                            layout_storage_context=options.layout_storage_context)
    if name == LINKED and provider.eligible_context(ctx) is not None:
        return (ctx, native), {}
    if name == RECURRENCE and provider.accepts_context(ctx, options):
        return (options, grid, native, options.layout_analytic_profile), dict(stage=stage)
    return None


def collect_prices(rows, baseline, options, grid, native, stage, load_normal):
    """Share one verified normal pool across all matching calibrations."""
    result, diagnostics = {}, {}
    candidates = {candidate_key(row): row for row in rows}
    current = candidate_key(baseline)
    if current not in candidates or len(candidates) != len(rows):
        raise ValueError("calibration requires the unique frozen ordinary reference")
    binding = getattr(options, "layout_execution_context", None)
    normal, missing = {}, {}
    modules = []
    exceptions = (KeyError, AttributeError, TypeError, IndexError, ValueError, RuntimeError, OverflowError)
    for spec in PRICE_MODELS:
        name = spec.name
        result[name] = []
        if getattr(options, "arch", None) != "gfx936":
            diagnostics[name] = dict(status="outside_target")
            continue
        if policy_setting(spec.setting) != "1":
            diagnostics[name] = dict(status="disabled")
            continue
        try:
            provider = load_provider(spec)
            request = _request(name, provider, binding, options, grid, native, stage)
            if request is None:
                diagnostics[name] = dict(status="not_matched")
                continue
            if tuple(json.loads(binding)["grid"]) != tuple(grid):
                raise ValueError("calibration launch grid mismatch")
            if not normal and not missing:
                for key, row in candidates.items():
                    try:
                        module, metadata = load_normal(*key)
                        if module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != key[0]:
                            raise ValueError("unverified physical candidate")
                        proof = ordinary_event_identity(module, metadata.get("tensordesc_meta"))
                        expected = row.get("normal_ttgir_sha256")
                        if expected and expected != proof["normal_sha256"]:
                            raise ValueError("ordinary candidate identity changed")
                        normal[key] = proof
                        modules.append((key, module))
                    except exceptions as error:
                        missing[key] = str(error)
            if current not in normal or (name == RECURRENCE and missing):
                diagnostics[name] = dict(status="unavailable", missing=[list(k) for k in missing],
                                         reasons=list(missing.values()))
                continue
            args, kwargs = request
            arguments = (modules,) if name == GROUPED else (modules, current)
            evidence = provider.quote_candidates(*arguments, *args, **kwargs)
            issues, terms, seen = [], {}, set()
            for point in evidence.get("candidates", ()):
                key = tuple(point["identity"])
                if key not in normal or key in seen:
                    raise ValueError("duplicate or foreign calibrated layout")
                seen.add(key)
                if "failure" in point or "reason" in point or not ("ns" in point or "predicted_ns" in point):
                    issues.append(dict(key=key, reason=point.get("failure") or point.get("reason") or "missing"))
                    continue
                terms[key] = quote_contribution(name, provider, evidence, point, normal[key])
            missing_keys = sorted(set(candidates) - set(terms))
            if name == RECURRENCE and missing_keys:
                terms.clear()
            result[name] = list(terms.values())
            diagnostics[name] = dict(status="collected" if not missing_keys else "partial" if terms else "unavailable",
                                     reason=evidence.get("reason"), missing=missing_keys, issues=issues,
                                     rejected=evidence.get("missing", evidence.get("unpriced", ())), model=provider.POLICY,
                                     calibration_margin=getattr(provider, "THRESHOLD", 1.10))
        except exceptions as error:
            result[name] = []
            diagnostics[name] = dict(status="error", reason=str(error))
    return result, diagnostics
