"""Collect specialist evidence on the verified normal pool without legacy elections."""

import json
import math

from ..core.identity import candidate_key, digest
from . import (atomic_exchange, grid_predicate_direction, keyed_workload,
               loop_operand_span, masked_mean, matrix_pressure)
from .execution_facts import (contributions, dynamic_activity_facts, frozen_members,
                              projected_members, verified_normal_identity)


PROVIDERS = ("grid_predicate_direction", "keyed_workload", "loop_operand_span",
             "masked_mean", "atomic_exchange", "matrix_pressure")


def _unresolved_execution(row):
    scenarios = [row, *row.get("scenarios", ())]
    for scenario in scenarios:
        raw = scenario.get("raw") or scenario
        control = raw.get("control_flow_scenarios") or raw.get("control") or {}
        if control.get("status") == "bounded_incomparable":
            return True
        reason = scenario.get("failure") or raw.get("failure") or ""
        if any(fragment in reason for fragment in (
                "control path or supported value binding could not be proved", "loop bounds lack a proof",
                "data-dependent mask", "unresolved loop, branch, or CFG multiplicity")):
            return True
    return False


def _retain_dynamic_receipts(baseline, members, dynamic, options, grid, native, load_scored):
    """Replay once only for unresolved execution and missing activity evidence.

    Legacy dynamic whole-kernel pricing drops aggregate-unavailable reports.
    In that case retain the native operation and loop receipts without asking
    the old admission function for an estimate or revisiting covered rows.
    """
    diagnostic = dict(policy="native-dynamic-execution-facts-only", targeted=[],
        reused_receipts=0, replay_count=0)
    if load_scored is None:
        diagnostic["unavailable"] = "verified scored projection loader not supplied"
        return dynamic, diagnostic

    reference = candidate_key(baseline)
    old = dynamic or {}
    projected = {candidate_key(row): projection for row, projection in projected_members(baseline, members, old)}
    updated = {candidate_key(row): row for row in old.get("candidates", ())}
    result = dict(old)
    profile = (getattr(options, "layout_analytic_resource_fallback_profile", None)
               or getattr(options, "layout_analytic_profile", None))
    for row in members:
        if not _unresolved_execution(row):
            continue
        key = candidate_key(row)
        try:
            if dynamic_activity_facts(projected[key]) is not None:
                diagnostic["reused_receipts"] += 1
                continue
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            pass  # Recover a missing or invalid receipt from the exact scored input.
        record = dict(num_warps=key[0], trial=key[1], input_sha256=row.get("input_sha256"))
        diagnostic["targeted"].append(dict(num_warps=key[0], trial=key[1]))
        try:
            if not record["input_sha256"] or not profile:
                raise ValueError("missing frozen projection identity or structural resource profile")
            module = load_scored(row)
            if (module is None or not module.verify() or module.get_int_attr("ttg.num-warps") != key[0]
                    or digest(module.str_nodebug()) != record["input_sha256"]):
                raise ValueError("dynamic receipt replay does not bind the verified scored TTGIR")
            diagnostic["replay_count"] += 1
            raw = json.loads(native.projected_structural_service(
                module, options.layout_execution_context, profile, list(grid)))
            if digest(module.str_nodebug()) != record["input_sha256"]:
                raise ValueError("native dynamic receipt replay changed the frozen projection")
            if raw.get("available") is not True:
                raise ValueError(raw.get("failure") or "native structural projection unavailable")
            work = raw.get("dynamic_control")
            if work is None:
                raise ValueError("native structural projection emitted no dynamic operation or loop receipt")
            reasons = []
            if raw.get("aggregate_execution_available") is not True:
                reasons.append(raw.get("aggregate_execution_reason") or "aggregate execution multiplicity unresolved")
            record.update(work=work, unavailable=reasons,
                projection_provenance=dict(source="projected_structural_service", input_sha256=record["input_sha256"],
                    context_sha256=digest(options.layout_execution_context), profile_sha256=digest(profile),
                    aggregate_execution_available=raw.get("aggregate_execution_available") is True,
                    facts_only=True, whole_kernel_price_used=False))
            if dynamic_activity_facts(record) is None:
                raise ValueError("unrecognized native dynamic operation receipt")
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError) as error:
            record.pop("work", None)
            record["unavailable"] = [str(error)]
        diagnostic["targeted"][-1].update(receipt_retained="work" in record,
                                         unavailable=record.get("unavailable", ()))
        if key == reference:
            result["baseline"] = record
        else:
            updated[key] = record
    if not diagnostic["targeted"]:
        return dynamic, diagnostic
    result["candidates"] = list(updated.values())
    return result, diagnostic


def _receipt_status(evidence, items):
    if evidence.get("unavailable"):
        return ("partial" if items else "unavailable"), evidence["unavailable"]
    if evidence.get("not_matched"):
        return "not_matched", evidence["not_matched"]
    records = list(evidence.get("scores", ())) + list(evidence.get("candidates", ()))
    if isinstance(evidence.get("baseline"), dict):
        records.append(evidence["baseline"])
    unavailable = []
    for record in records:
        for source in (record, record.get("execution_facts") or {}):
            for field, reason in source.items():
                if field.endswith("unavailable") and reason:
                    unavailable.append(dict(field=field, reason=reason,
                        key=(record.get("num_warps", record.get("w")), record.get("trial", record.get("t")))))
    if evidence.get("profile_unavailable"):
        unavailable.append(dict(field="profile_unavailable", reason=evidence["profile_unavailable"]))
    if unavailable:
        return ("partial" if items else "unavailable"), unavailable
    if items:
        return "collected", "retained execution facts"
    return "not_matched", "no supported execution proof in the frozen members"


def collect_sources(rows, baseline, report, options, grid, hcu, root, load_normal, load_ordinary,
                    *, load_scored=None):
    """Return source contributions and inspectable diagnostic receipts for the frozen pool.

    The caller supplies the already-frozen normal and ordinary loaders. The
    historical specialist enable flags and winners do not enter this function.
    If supplied, the scored loader is used at most once per unresolved
    execution candidate missing the native activity receipt.
    """
    result = {name: [] for name in PROVIDERS}
    diagnostics = {}

    def mark(name, status, reason, evidence=None):
        diagnostics[name] = dict(status=status, reason=reason, evidence=evidence or {})

    def all_status(status, reason):
        for name in PROVIDERS:
            mark(name, status, reason)
        return result, diagnostics

    if options.arch != "gfx936":
        return all_status("not_matched", "outside gfx936 execution-fact scope")
    try:
        members = frozen_members(baseline, rows)
        reference = candidate_key(baseline)
        binding = json.loads(options.layout_execution_context)
        if (len(grid) != 3 or tuple(binding["grid"]) != tuple(grid) or
                any(type(extent) is not int or extent <= 0 for extent in grid)):
            return all_status("unavailable", "execution context does not bind the frozen launch")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return all_status("error", dict(type=type(error).__name__, reason=str(error)))

    # Reuse each loader result (including failure) across the independent
    # sources. Cheap operation screens precede the native projections.
    cache = {}
    texts = {}

    def normal_pair(row):
        key = candidate_key(row)
        if key not in cache:
            try:
                if load_normal is None:
                    raise ValueError("retained normal TTGIR loader unavailable")
                pair = load_normal(*key)
                normal_sha = verified_normal_identity(pair[0], row)
                raw = pair[0].str_nodebug()
                texts[key] = raw
                cache[key] = (pair, normal_sha, None)
            except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError) as error:
                cache[key] = (None, None, error)
        pair, _, error = cache[key]
        if error is not None:
            raise error
        return pair

    def normal_module(row):
        return normal_pair(row)[0]

    def pressure_normal(row):
        return normal_module(row), digest(texts[candidate_key(row)])

    def matching_normal(operations):
        unavailable = False
        for row in members:
            try:
                normal_pair(row)
            except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError):
                unavailable = True
                continue
            text = texts[candidate_key(row)]
            if operations(text):
                return True
        # A failed normal read cannot prove absence of an operation.
        return unavailable

    dynamic, dynamic_diagnostic = _retain_dynamic_receipts(
        baseline, members, report.get("dynamic_work"), options, grid, hcu, load_scored)

    def grid_scope():
        from ..core.profiles import evaluator_fields
        profile = evaluator_fields(options.layout_analytic_profile)
        units = profile["hardware_profile"]["resources"]["compute_units"]["value"]
        if type(units) is not int or units <= 0:
            raise ValueError("invalid profile compute-unit capacity")
        return math.prod(grid) <= units

    def collect(name, scope, absent, extractor):
        evidence = None
        try:
            if not scope():
                mark(name, "not_matched", absent)
                return
            evidence = extractor()
            items = contributions(name, evidence, reference, members)
            status, reason = _receipt_status(evidence, items)
            result[name] = items
            mark(name, status, reason, evidence)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError, RuntimeError, OSError) as error:
            mark(name, "error", dict(type=type(error).__name__, reason=str(error)), evidence)

    collect("grid_predicate_direction", grid_scope, "bound grid exceeds one CTA per CU",
            lambda: grid_predicate_direction.collect_execution_facts(
                baseline, members, options, grid, normal_module))
    collect("keyed_workload", lambda: keyed_workload.accepts_execution_context(binding, grid),
            "bound launch or tensor ranks are outside keyed matrix scope",
            lambda: keyed_workload.collect_execution_facts(baseline, members, options, grid, hcu, normal_module))
    collect("loop_operand_span", lambda: matching_normal(
                lambda raw: all(op in raw for op in ("scf.for ", "tt.dot ", "ttg.local_load "))),
            "no loop with explicit local matrix operand reads in the retained normal pool",
            lambda: loop_operand_span.collect_execution_facts(baseline, members, options, hcu, normal_module))
    if not dynamic:
        mark("masked_mean", "unavailable", "native per-candidate dynamic work receipts not collected",
             dict(native_control_replay=dynamic_diagnostic))
    else:
        def masked_facts():
            evidence = masked_mean.collect_execution_facts(baseline, members, dynamic, normal_module)
            evidence["native_control_replay"] = dynamic_diagnostic
            return evidence

        collect("masked_mean", lambda: True, "",
                masked_facts)
    collect("atomic_exchange", lambda: matching_normal(
                lambda raw: "tt.atomic_rmw " in raw or "hcug.buffer_atomic_rmw " in raw),
            "no atomic return operation in the retained normal pool",
            lambda: atomic_exchange.collect_execution_facts(baseline, members, dynamic, normal_pair))
    collect("matrix_pressure", lambda: matching_normal(lambda raw: "tt.dot " in raw),
            "no matrix operation in the retained normal pool",
            lambda: matrix_pressure.collect_execution_facts(
                baseline, members, options, grid, hcu, pressure_normal, load_ordinary))
    return result, diagnostics
