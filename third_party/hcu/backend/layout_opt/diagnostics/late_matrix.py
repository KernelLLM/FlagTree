"""Build a matrix work ledger from one native late transport clone."""

from collections import Counter
from hashlib import sha256
import json
from math import prod


def _positive(*values):
    return all(type(value) is int and value > 0 for value in values)


def _graph_sha(facts):
    encoded = json.dumps({name: facts[name] for name in ("operations", "blocks")}, separators=(",", ":"),
                         sort_keys=True, allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _missing(reason):
    return dict(status="missing", reason=reason, dots=[], exact_work_per_cta_by_service=None)


def _dot(native, node, visits, waves):
    row = dict(operation=native["operation"], operation_name=node["name"],
               service=native.get("service"), instruction_tile=native.get("instruction_tile"),
               lhs_shape=native.get("lhs_shape"), rhs_shape=native.get("rhs_shape"), result_shape=native.get("result_shape"),
               exact_visits_per_cta=None, matrix_wave_service_templates_per_cta=None,
               exact_wave_service_work_per_cta=None)
    if native.get("available") is not True:
        return row | dict(status="missing", reason="unsupported-native-matrix-site", native_reason=native.get("failure"))
    if node["name"] != "tt.dot" or len(node["operands"]) != 3 or len(node["results"]) != 1:
        return row | dict(status="missing", reason="matrix-site-not-a-bound-dot")
    active, chains, depth, wave_work, template = (native.get(key) for key in (
        "warps_per_cta", "independent_accumulators_per_wave", "services_per_accumulator", "services_per_wave",
        "services_per_cta"))
    service = row["service"]
    if (not _positive(active, chains, depth, wave_work, template) or active != waves or chains * depth != wave_work
            or active * wave_work != template or not isinstance(service, str) or not service):
        return row | dict(status="missing", reason="inconsistent-native-matrix-wave-work")
    replicas = native.get("replicated_wave_work")
    supply = native.get("observed_operand_supply") or {}
    if not isinstance(supply, dict) or set(supply) - {"lhs", "rhs"}:
        return row | dict(status="missing", reason="invalid-native-matrix-supply-owner")
    row |= dict(matrix_waves_per_cta=active, independent_accumulators_per_wave=chains,
                services_per_accumulator=depth, services_per_wave=wave_work, services_per_cta_per_visit=template,
                frequency=native.get("frequency"), control_region=native.get("control_region"),
                direct_accumulator_carry=native.get("direct_accumulator_carry"),
                replicated_wave_work=replicas,
                operand_cast_after_layout_conversion=native.get("operand_cast_after_layout_conversion", False),
                operand_supply=supply)
    if type(visits) is not int or visits < 0:
        return row | dict(status="partial", reason="matrix-exact-control-unproved")
    if visits:
        frequency = row["frequency"]
        trips = frequency.get("known_loop_trips") if isinstance(frequency, dict) else None
        if (not isinstance(trips, list) or any(type(x) is not int or x < 0 for x in trips)
                or frequency.get("unknown_branch_depth") != 0 or frequency.get("unknown_loop_depth") != 0
                or frequency.get("control_region") != row["control_region"] or visits != prod(trips)):
            return row | dict(status="partial", reason="matrix-frequency-disagrees-with-late-control")
    row.update(exact_visits_per_cta=visits, matrix_wave_service_templates_per_cta=visits*template)
    if replicas is not None and visits:
        return row | dict(status="partial", reason="replicated-wave-execution-unproved")
    return row | dict(status="exact-matrix-work", reason=None, exact_wave_service_work_per_cta=visits*template)


def matrix_ledger(facts, shared_transport, binding):
    """Report native matrix templates and proved visits from one native response.

    The caller must extract both native objects from that response. The
    transport object alone does not identify the late graph.
    """
    keys = dict(ordinary_sha256="ordinary_sha256", execution_context_sha256="context_sha256", grid="grid",
                waves="width", wave_size="wave_size", transport_source_sha256="transport_source_sha256",
                late_sha256="late_sha256")
    if (not isinstance(facts, dict) or facts.get("schema") != "late-pointwise-facts-v1"
            or facts.get("available") is not True or facts.get("operation_id_origin") != "late-transport-clone-preorder-v1"
            or any(key not in facts or facts[key] != binding.get(field) for key, field in keys.items())):
        return _missing("matrix-late-stage-or-context-mismatch")
    nodes, blocks = facts.get("operations"), facts.get("blocks")
    if (not isinstance(nodes, list) or not isinstance(blocks, list) or not nodes or not blocks
            or any(not isinstance(node, dict) or type(node.get("operation")) is not int or node["operation"] != i
                   for i, node in enumerate(nodes)) or _graph_sha(facts) != binding.get("graph_contents_sha256")):
        return _missing("matrix-late-operation-graph-mismatch")
    scopes = shared_transport.get("scoped_work", {}) if isinstance(shared_transport, dict) else {}
    matrix = scopes.get("matrix", {})
    if not isinstance(matrix, dict):
        return _missing("native-matrix-inventory-unavailable")
    if matrix.get("available") is not True or not isinstance(matrix.get("dots"), list):
        return _missing("native-matrix-inventory-unavailable") | dict(native_reason=matrix.get("failure"))
    native_dots = matrix["dots"]
    ids = [row.get("operation") for row in native_dots if isinstance(row, dict)]
    if (len(ids) != len(native_dots) or any(type(i) is not int or not 0 <= i < len(nodes) for i in ids)
            or len(ids) != len(set(ids))
            or any(node["name"] == "tt.dot" and node["operation"] not in ids for node in nodes)):
        return _missing("matrix-inventory-does-not-match-late-operations")
    if not native_dots:
        return dict(status="no-matrix-sites", reason=None, dots=[], exact_work_per_cta_by_service=None)
    controls = facts.get("matrix_control")
    visits = {}
    if controls is not None:
        if (not isinstance(controls, list) or any(not isinstance(row, dict) or type(row.get("operation")) is not int
                                                 or "exact_visits_per_cta" not in row for row in controls)):
            return _missing("invalid-native-matrix-control-inventory")
        visits = {row["operation"]: row["exact_visits_per_cta"] for row in controls}
        if len(visits) != len(controls) or set(visits) != set(ids):
            return _missing("matrix-control-does-not-match-late-operations")
    dots = [_dot(row, nodes[i], visits.get(i), facts["waves"]) for i, row in zip(ids, native_dots)]
    full = matrix.get("complete") is True and all(row["status"] == "exact-matrix-work" for row in dots)
    totals = Counter()
    for dot in dots:
        if dot["exact_wave_service_work_per_cta"] is not None:
            totals[dot["service"]] += dot["exact_wave_service_work_per_cta"]
    return dict(status="complete-matrix-work" if full else "partial", reason=None if full else "incomplete-matrix-work",
                dots=dots, exact_work_per_cta_by_service=dict(totals) if full else None,
                exact_subset_work_per_cta_by_service=dict(totals) if totals else None,
                operand_supply_is_costed=False)
