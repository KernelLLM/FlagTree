"""Write an opt-in, vector-only TTGIR service ledger outside normal compilation metadata."""

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile
import uuid


FACT_SCHEMA = "late-pointwise-facts-v1"
LEDGER_SCHEMA = "hcu-late-ttgir-vector-service-diagnostic-v1"
DOMAINS = ("typed-measured", "typed-documented", "typed-assumption", "generic-local-compute-rate")


def _digest(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _canonical(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, allow_nan=False)


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def _positive(value):
    try:
        return type(value) in (float, int) and math.isfinite(value) and value > 0
    except OverflowError:
        return False


def _failure(reason, detail=None):
    return {"status": "missing", "reason": reason} | ({"detail": detail} if detail else {})


def _table(payload, target):
    profile = json.loads(payload)
    hw = profile["hardware_profile"]
    waves = hw.get("wave_size")
    services = profile["semantic_services"]
    fallback = hw["parameters"]["local_compute_rate"]
    if (profile.get("structural_service_demand") != "rank-only-v1"
            or profile.get("structural_wave_exposure") != "bw1000-issue-dependency-v1"
            or hw.get("target") != target
            or type(waves) is not int or waves <= 0 or not isinstance(services, dict)
            or fallback.get("unit") != "element/ns" or fallback.get("domain") != "CU"
            or not _positive(fallback.get("value"))):
        raise ValueError("incompatible structural fallback profile")
    return waves, services, fallback


def _priced_point(point, operation, width, wave_size, prices, generic):
    frequency = point.get("frequency")
    exact = point.get("exact_visits_per_cta")
    row = {k: point.get(k) for k in ("operation", "semantic_service_key", "result_types", "operand_types", "frequency",
           "exact_visits_per_cta", "register_groups_per_wave", "physical_wave_groups", "unique_wave_groups",
           "scalar_wave_groups_proxy")}
    row |= dict(operation_name=operation["name"], native_state=point.get("state"), waves=width, wave_size=wave_size,
                modeled_ns_per_cta_at_full_cu_rate=None)
    state = point.get("state")
    types = point.get("result_types")
    if not isinstance(types, list) or not all(isinstance(t, str) for t in types):
        return row | _failure("missing-native-result-types")
    if not any(t.startswith("tensor:") for t in types):
        return row | dict(status="out-of-vector-scope",
                          reason="scalar-proxy-excluded" if state == "scalar-proxy" else "no-tensor-result",
                          native_reason=point.get("reason"))
    if state == "tensor-groups-only":
        return row | _failure("missing-exact-control", point.get("reason"))
    if state != "tensor-groups-and-control" or point.get("reason"):
        return row | _failure("native-pointwise-ownership-or-control", point.get("reason"))
    if not isinstance(frequency, dict):
        return row | _failure("missing-exact-control")
    trips = frequency.get("known_loop_trips")
    if (type(exact) is not int or exact < 0 or not isinstance(trips, list)
            or any(type(x) is not int or x < 0 for x in trips)):
        return row | _failure("missing-exact-control")
    # The exact native walk proves dead constant branches as well as zero-trip
    # loops. A dead branch can have a nonzero product of enclosing loop trips.
    if exact > 0 and (frequency.get("unknown_branch_depth") != 0 or frequency.get("unknown_loop_depth") != 0
                      or exact != math.prod(trips)):
        return row | _failure("missing-exact-control")
    regs, physical = point.get("register_groups_per_wave"), point.get("physical_wave_groups")
    if any(type(value) is not int or value <= 0 for value in (regs, physical)) or physical != regs * width:
        return row | _failure("invalid-per-wave-group-inventory")
    semantic = point.get("semantic_service_key")
    operands = point.get("operand_types")
    if (len(types) != 1 or not isinstance(operands, list) or not all(isinstance(x, str) for x in operands)
            or semantic != f'{operation["name"]}|{",".join(operands)}->{types[0]}'):
        return row | _failure("unbound-native-semantic-rate-key")
    rate = prices.get(semantic)
    if rate is None:
        source = "generic-local-compute-rate"
        price, provenance = generic["value"], generic.get("source")
    else:
        price, provenance = rate.get("rate_elements_per_ns_cu"), rate.get("source")
        status = rate.get("status")
        if status not in ("measured", "documented", "assumption"):
            return row | _failure("unsupported-semantic-rate-status")
        source = f"typed-{status}"
    if not _positive(price):
        return row | _failure("invalid-semantic-rate")
    try:
        per_visit = physical * wave_size / price
        weighted = exact * per_visit
    except OverflowError:
        return row | _failure("non-finite-vector-service")
    if not math.isfinite(per_visit) or not math.isfinite(weighted):
        return row | _failure("non-finite-vector-service")
    return row | dict(status="priced", reason=None, rate_kind=source, rate_source=provenance,
                      rate_elements_per_ns_cu=price, modeled_ns_per_visit_at_full_cu_rate=per_visit,
                      modeled_ns_per_cta_at_full_cu_rate=weighted,
                      native_zero_visits=(exact == 0))


def _vector_ledger(facts, record, binding, table):
    if not isinstance(facts, dict) or facts.get("schema") != FACT_SCHEMA:
        return _failure("missing-native-late-pointwise-contract")
    if not facts.get("available"):
        return _failure("native-late-projection-unavailable", facts.get("failure"))
    if (facts.get("ordinary_sha256") != record["ordinary_sha256"]
            or facts.get("execution_context_sha256") != binding["context_sha256"]
            or facts.get("grid") != binding["grid"]):
        return _failure("native-candidate-context-or-grid-mismatch")
    for field in ("transport_source_sha256", "late_sha256"):
        if not _sha(facts.get(field)):
            return _failure("missing-native-stage-identity", field)
    wave_size, prices, generic = table
    if (facts.get("operation_id_origin") != "late-transport-clone-preorder-v1"
            or facts.get("wave_size") != wave_size or facts.get("waves") != record["width"]):
        return _failure("native-graph-origin-or-wave-geometry-mismatch")
    nodes, blocks, points = (facts.get(n) for n in ("operations", "blocks", "pointwise"))
    if any(not isinstance(x, list) for x in (nodes, blocks, points)) or not nodes or not blocks:
        return _failure("missing-native-operation-graph")
    by_op = {n["operation"]: n for n in nodes}
    if list(by_op) != list(range(len(nodes))):
        return _failure("invalid-native-preorder-graph")
    ids = [p.get("operation") for p in points]
    if any(type(i) is not int or i not in by_op for i in ids) or len(ids) != len(set(ids)):
        return _failure("invalid-native-pointwise-owners")
    prices_by_op = [_priced_point(p, by_op[i], record["width"], wave_size, prices, generic) for i, p in zip(ids, points)]
    vector = [r for r in prices_by_op if r["status"] != "out-of-vector-scope"]
    priced = [r for r in vector if r["status"] == "priced"]
    totals = {domain: math.fsum(r["modeled_ns_per_cta_at_full_cu_rate"] for r in priced if r["rate_kind"] == domain)
              for domain in DOMAINS}
    if not vector:
        scope,reason = "no-vector-sites","no-native-tensor-pointwise-sites"
    elif len(priced) < len(vector):
        scope,reason = "partial","unpriced-vector-sites"
    else:
        scope,reason = "complete-vector-scope",None
    return dict(status=scope, reason=reason,
                transport_source_sha256=facts["transport_source_sha256"], late_sha256=facts["late_sha256"],
                graph_contents_sha256=_digest(_canonical(dict(operations=nodes, blocks=blocks))),
                operation_count=len(nodes), block_count=len(blocks), priced_vector_sites=len(priced),
                vector_sites=len(vector), excluded_non_tensor_sites=len(points)-len(vector),
                vector_work_subtotal_ns_per_cta_by_rate=totals if priced else None,
                vector_work_subtotal_ns_per_cta=math.fsum(totals.values()) if priced else None, operations=prices_by_op)


def _ordinary_key(row):
    return dict(width=row["num_warps"], trial=row["trial"], ordinary_sha256=row.get("materialized_input_sha256"),
                scored_projection_sha256=row.get("input_sha256"))


def read_pinned_stage(load_candidate, row, scored, parse, directory):
    """Hash a frozen file once and parse exactly those bytes in private scratch."""
    file_sha = None

    def read_snapshot(path):
        nonlocal file_sha
        if file_sha is not None:
            raise ValueError("expected one frozen stage per candidate and read")
        raw = Path(path).read_bytes()
        file_sha = sha256(raw).hexdigest()
        private = None
        try:
            with tempfile.NamedTemporaryFile(dir=directory, suffix=".ttgir", prefix="late-stage-", delete=False) as out:
                private = Path(out.name)
                out.write(raw)
            return parse(private)
        finally:
            if private is not None:
                private.unlink(missing_ok=True)

    module = load_candidate(row, scored, read_snapshot)
    if file_sha is None:
        raise ValueError("candidate loader did not parse a frozen stage")
    return module, file_sha


def collect(native, load, options, grid, fixed_sha, baseline, candidates, normal_audit):
    """Use private, already frozen candidate inputs; nothing returned feeds an early scorer."""
    payload = options.layout_analytic_resource_fallback_profile
    profile_sha = _digest(payload) if payload else None
    binding = dict(fixed_program_sha256=fixed_sha, context_sha256=_digest(options.layout_execution_context),
                   profile_sha256=profile_sha, grid=list(grid), target=options.arch)
    normals = {(int(w), r["trial"]): r for w, rows in normal_audit.items() for r in rows if "trial" in r}
    from .late_matrix import matrix_ledger

    summary = dict(schema=LEDGER_SCHEMA, diagnostic_only=True, **binding,
                   reference=None, candidates=[],
                   cost_scope="digest-bound late vector VALU work at the existing CU rate",
                   additive_with_early_vector_cost=False,
                   matrix_scope="same-clone static wave service work and operand templates")
    notice = None
    try:
        table = _table(payload, options.arch)
    except (TypeError, KeyError, ValueError, AttributeError) as error:
        notice = _failure("unavailable-structural-service-profile", str(error))
    project = getattr(native, "project_layout_transport_closure", None)
    if project is None:
        notice = _failure("native-late-projection-binding-unavailable")
    for row in candidates:
        record = _ordinary_key(row)
        record |= dict(ordinary_file_sha256=None, scored_projection_file_sha256=None,
                       normal_abi_sha256=None, normal_abi_state="ordinary-stage-not-observed")
        answer = notice
        if answer is None and not all(_sha(record[field]) for field in ("ordinary_sha256", "scored_projection_sha256")):
            answer = _failure("missing-frozen-ordinary-or-scored-stage")
        if answer is None:
            try:
                ordinary, raw = load(row, False)
                record["ordinary_file_sha256"] = raw
                normal = normals.get((record["width"], record["trial"]))
                if normal is not None and normal.get("early_sha256") != raw:
                    record["normal_abi_state"] = "normal-frozen-raw-sha-mismatch"
                    answer = _failure("normal-frozen-raw-sha-mismatch")
                elif (not _sha(raw) or _digest(ordinary.str_nodebug()) != record["ordinary_sha256"]):
                    answer = _failure("frozen-stage-digest-mismatch")
                else:
                    abi = normal.get("normal_ttgir_sha256") if normal else None
                    record["normal_abi_sha256"] = abi if _sha(abi) else None
                    record["normal_abi_state"] = "bound-frozen-normal-abi" if _sha(abi) else "no-frozen-normal-abi"
                    projection, file_sha = load(row, True)
                    record["scored_projection_file_sha256"] = file_sha
                    if not _sha(file_sha) or _digest(projection.str_nodebug()) != record["scored_projection_sha256"]:
                        missing = _failure("frozen-stage-digest-mismatch")
                        summary["candidates"].append(record | missing | {"matrix_work": missing})
                        continue
                    try:
                        output = project(ordinary, options.arch, options.num_stages, options.matrix_instr_nonkdim,
                                         options.kpack, options.mmac_layout_force, options.layout_execution_context,
                                         include_late_pointwise=True)
                    except TypeError as error:
                        answer = _failure("native-late-projection-signature-unavailable", str(error))
                    else:
                        output = json.loads(output)
                        facts = output.get("late_pointwise")
                        if _digest(ordinary.str_nodebug()) != record["ordinary_sha256"]:
                            answer = _failure("native-observer-changed-private-ordinary")
                        else:
                            answer = _vector_ledger(facts, record, binding, table)
                            if "graph_contents_sha256" in answer:
                                identity = binding | dict(ordinary_sha256=record["ordinary_sha256"], width=record["width"],
                                    wave_size=table[0], **{name: answer[name] for name in (
                                        "transport_source_sha256", "late_sha256", "graph_contents_sha256")})
                                try:
                                    answer["matrix_work"] = matrix_ledger(facts, output.get("shared_transport"), identity)
                                except (ValueError, KeyError, TypeError, AttributeError, OverflowError):
                                    answer["matrix_work"] = _failure("malformed-native-matrix-evidence")
            except FileNotFoundError as error:
                answer = _failure("missing-frozen-stage-file", str(error))
            except (ValueError, RuntimeError, OSError, KeyError, TypeError, AttributeError, OverflowError) as error:
                answer = _failure("candidate-observation-failed", str(error))
        answer.setdefault("matrix_work", _failure(answer.get("reason") or "no-late-matrix-evidence"))
        summary["candidates"].append(record | answer)
    if baseline:
        reference = _ordinary_key(baseline)
        seen = next((row for row in summary["candidates"] if all(row[k] == v for k, v in reference.items())), {})
        summary["reference"] = reference | {k: seen.get(k) for k in (
            "ordinary_file_sha256", "scored_projection_file_sha256", "normal_abi_sha256", "normal_abi_state")}
    return summary


def publish(directory, report):
    """Use one atomic file per completed selection, independent of compile workers."""
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    name = f"late-service-{report['fixed_program_sha256'][:12]}-{uuid.uuid4().hex}.json"
    payload = _canonical(report) + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=root, prefix=".late-service-", suffix=".tmp",
                                         encoding="utf-8", mode="w", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
        temporary.replace(root / name)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def observe(directory, native, load, options, grid, fixed_sha, baseline, candidates, normal_audit):
    """A missing observer, malformed receipt, or unwritable output cannot abort compilation."""
    try:
        record = collect(native, load, options, grid, fixed_sha, baseline, candidates, normal_audit)
    except Exception as error:
        record = dict(schema=LEDGER_SCHEMA, diagnostic_only=True, fixed_program_sha256=fixed_sha,
                      **_failure("late-service-observation-failed", str(error)))
    try:
        publish(directory, record)
    except Exception:
        # This file is an optional side effect. In particular, never put write
        # failures, diagnostic data, or alternative cost fields into metadata.
        pass
