"""Signed Normal-TTGIR work comparison for a single collective block."""

from collections import defaultdict
from hashlib import sha256
import json
from math import isfinite
import re

from ...analysis import control_pairing as syntax
from ..control import conversion_difference, reduction_service
from .scan_cost import scan_prices


_OP = re.compile(r'(?:%[\w.$-]+(?::\d+)? = )?(?:"([\w.]+)"|([\w.]+))(?=\s|\(|$)')
_VALUE = r"%[\w.$-]+"
_SSA = re.compile(rf'"(?:[^"\\]|\\.)*"|{_VALUE}')
_DEFINITION = re.compile(rf"^({_VALUE}) = ttg\.convert_layout\b")
_BLOCK_ARGS = re.compile(rf"\^bb\w+\(({_VALUE}): (\w+), ({_VALUE}): (\w+)\):")
_COMBINE = re.compile(rf"({_VALUE}) = ([\w.]+) ({_VALUE}), ({_VALUE}) : (\w+)")
_AXIS = re.compile(r"\baxis = (\d+) : i32\b")
_BLOCKED = re.compile(r"tensor<((?:\d+x)+)\w+,#ttg\.blocked<\{"
                      r"sizePerThread=\[([\d,]+)\],threadsPerWarp=\[([\d,]+)\],"
                      r"warpsPerCTA=\[([\d,]+)\],order=\[([\d,]+)\]\}>>")
_MEMORY = {"tt.load", "tt.store", "hcug.buffer_load", "hcug.buffer_store"}
_COLLECTIVE = {"tt.scan", "tt.reduce"}
_RETURN = {"tt.scan.return", "tt.reduce.return", "tt.return"}
_PURE = syntax._PURE - {"tt.dot"}
_INTEGER_COMBINERS = {"arith.addi", "arith.muli", "arith.maxsi", "arith.minsi", "arith.maxui",
                      "arith.minui", "arith.andi", "arith.ori", "arith.xori"}
_SCAN_GAP = "scan physical work unresolved"
_FIELDS = ("issue_ns", "dependency_ns")
_ERRORS = (ArithmeticError, AttributeError, IndexError, KeyError, RuntimeError, TypeError, ValueError)


def _check(predicate, reason):
    if not predicate:
        raise ValueError(reason)


def _tensor_types(line, aliases):
    cursor, types = 0, []
    while match := syntax._TYPE.search(line, cursor):
        cursor = match.end()
        if match[0].startswith('"'):
            continue
        _check(match[0] == "tensor<", "unsupported-local-descriptor")
        fields, cursor = syntax._type_parts(line, cursor)
        fields = [syntax._alias_value(v, aliases) for v in fields]
        types.append("tensor<" + ",".join(fields) + ">")
    return tuple(re.sub(r"\s+", "", value) for value in types)


def _inventory(text):
    """Read the narrow, canonical printed subset with one unconditional visit."""
    aliases, operations, nested = {}, {}, None
    headers = 0
    for raw in text.splitlines():
        if alias := syntax._ALIAS.fullmatch(raw):
            aliases[alias[1]] = alias[2]
            continue
        line = raw.strip()
        if not line or line == "}":
            continue
        if line.startswith("}) :") and nested is not None:
            nested["types"] = _tensor_types(line, aliases)
            nested = None
            continue
        if line.startswith("^bb") and nested is not None:
            _check("arguments" not in nested, "multi-block-combiner")
            nested["arguments"] = line
            continue
        token = _OP.match(line)
        _check(token is not None, "unsupported-collective-print-form")
        name = token[1] or token[2]
        oid = len(operations)
        if name in ("module", "builtin.module", "tt.func"):
            _check(oid == headers < 2, "multiple-normal-functions-or-blocks")
            headers += 1
        else:
            _check(headers == 2 and name in (_PURE | _MEMORY | _COLLECTIVE | _RETURN),
                   "unsupported-collective-control-or-operation")
        row = dict(name=name, types=_tensor_types(line, aliases), top=nested is None)
        operations[oid] = row
        if name in _COLLECTIVE:
            _check(nested is None and line.endswith("({"), "unsupported-collective-body")
            axis = _AXIS.search(line)
            _check(axis is not None, "unbound-collective-axis")
            row["axis"] = int(axis[1])
            row["body"] = []
            nested = row
        elif nested is not None:
            nested["body"].append((name, line))
        elif name in _RETURN:
            _check(name == "tt.return", "unbound-collective-terminator")
    _check(headers == 2 and nested is None and operations[oid]["name"] == "tt.return",
           "unclosed-collective-block")
    return operations


def _logical_order(text, ops):
    """Alpha-rename SSA and place pure conversions at their first top-level use."""
    normalized = syntax._normal_logical_text(text, shared_views=True)
    ordered, pending, names = [], {}, {}
    oid = 0

    def tokens(line):
        return [m[0] for m in _SSA.finditer(line) if m[0].startswith("%")]

    def emit_value(value):
        if value in pending:
            line, site = pending.pop(value)
            for operand in tokens(line)[1:]:
                emit_value(operand)
            ordered.append((line, site))

    for line in normalized.splitlines():
        clean = line.strip()
        if not _OP.match(clean):
            ordered.append((line, None))
            continue
        site = oid
        oid += 1
        if ops[site]["name"] == "ttg.convert_layout":
            target = _DEFINITION.match(clean)
            _check(ops[site]["top"] and target and target[1] not in pending, "unbound-pure-conversion")
            pending[target[1]] = (line, site)
            continue
        for value in tokens(line):
            _check(ops[site]["top"] or value not in pending, "conversion-used-inside-combiner")
            emit_value(value)
        ordered.append((line, site))
    _check(oid == len(ops) and not pending, "unpaired-dead-or-opaque-conversion")

    def rewrite(match):
        value = match[0]
        if value.startswith("%") and value[1:].isdigit():
            return f"%{names.setdefault(value, len(names))}"
        return value

    return ("\n".join(_SSA.sub(rewrite, line) for line, _ in ordered),
            [site for _, site in ordered if site is not None])


def _arms(text, score, operations):
    sha = sha256(text.encode()).hexdigest()
    _check(score["physical_input_sha256"] == sha, "unbound-normal-collective-input")
    capacity, closure, work = (score[k] for k in ("normal_lds_capacity", "closure", "work"))
    _check(capacity["available"] is True and capacity["normal_sha256"] == sha
           and type(capacity["allocated_bytes"]) is int and capacity["allocated_bytes"] >= 0,
           "unbound-normal-collective-allocation")
    _check(closure["available"] is True and closure["analysis_clone_only"] is True
           and closure["schema"] == "bounded-shared-transport-closure"
           and closure.get("input_sha256", sha) == sha,
           "unbound-normal-collective-transport")
    _check(work["available"] is True and work["normal_matrix_projection"] is True
           and work.get("input_sha256", sha) == sha
           and work["aggregate_execution_available"] is True,
           "unbound-normal-collective-work")
    physical = work["physical_wave_work"]
    _check(set(physical["unresolved"]) <= {_SCAN_GAP},
           "unpriced-work-outside-normal-scan")
    regions = physical["per_control_region_invocation"]
    region, = regions
    operation_regions = work["normal_operation_regions"]
    expected = {str(i): region for i, op in operations.items() if i >= 2 and op["top"] and op["name"] != "tt.return"}
    actual = {i: r for i, r in operation_regions.items() if operations[int(i)]["name"] != "tt.return"}
    _check(actual == expected, "unbound-per-invocation-collective-ledger")
    return work, regions[region], region, closure, capacity["allocated_bytes"]


def _delta(reference, candidate):
    return [before - after for before, after in zip(reference, reversed(candidate), strict=True)]


def _index(rows):
    result = {row["operation"]: row for row in rows}
    _check(len(rows) == len(result), "duplicate-collective-site")
    return result


def _transport_delta(ops, inventories, pairing, profile, width, changed, issues):
    expected = {i for i, op in ops.items() if op["name"] == "ttg.convert_layout"}
    routes, packets = [], []
    for arm_ops, (_, _, region, closure, _) in inventories:
        route_map = _index(closure["conversion_routes"])
        own_sites = {i for i, op in arm_ops.items() if op["name"] == "ttg.convert_layout"}
        _check(route_map.keys() == own_sites, "unbound-conversion-inventory")
        groups = defaultdict(list)
        for packet in closure["operations"]:
            oid = packet["operation"]
            _check(oid in own_sites and packet["transport_kind"] == "implicit-layout-conversion",
                   "unpriced-explicit-local-work")
            groups[oid].append(packet)
        for oid, route in route_map.items():
            route_types = tuple(t for key in ("source_type", "destination_type")
                                for t in _tensor_types(route[key], {}))
            _check(route_types == arm_ops[oid]["types"] and route["frequency"]["control_region"] == region,
                   "unbound-conversion-type-or-visit")
        routes.append(route_map)
        packets.append(groups)

    rows = []
    for oid in sorted(expected):
        other = pairing[oid]
        lhs, rhs = routes[0][oid], routes[1][other]
        left, right = packets[0][oid], packets[1][other]
        row = dict(site=oid, candidate_site=other, reference=lhs["route"], candidate=rhs["route"],
                   changed_types=oid in changed)
        rows.append(row)
        try:
            quotes = [conversion_difference._price(route, phases, profile, width, arm[-1])
                      for route, phases, (_, arm) in zip((lhs, rhs), (left, right), inventories, strict=True)]
            # LDS placement is not identified by the total allocation. Keep
            # the independent endpoints for both sides of an LDS route.
            common = (oid not in changed and lhs["route"] != "lds" and
                      conversion_difference._contract(lhs, left, None)
                      == conversion_difference._contract(rhs, right, None))
            row.update(common=common, delta_ns={key: [0., 0.] if common else
                                               _delta(quotes[0][key], quotes[1][key]) for key in _FIELDS})
        except _ERRORS as error:
            row["unavailable"] = str(error)
            issues.add("unpriced-conversion-site")
    return rows


def _direct_combiner(op, supported):
    body = op["body"]
    args = _BLOCK_ARGS.fullmatch(op.get("arguments", ""))
    combine = _COMBINE.fullmatch(body[0][1]) if len(body) == 2 else None
    if not args or not combine:
        return False
    result, name, lhs, rhs, dtype = combine.groups()
    return (name in supported and args.groups() == (lhs, dtype, rhs, dtype)
            and body[1][1] == f"{op['name']}.return {result} : {dtype}")


def _blocked_reduce(op, width):
    """Unique register coordinates and in-wave tree for a blocked reduce."""
    _check(_direct_combiner(op, _INTEGER_COMBINERS), "noninteger-or-indirect-redistributed-reduction")
    match = _BLOCKED.fullmatch(op["types"][0])
    _check(match is not None, "unproved-reduction-ownership")
    axis = op["axis"]
    shape = [int(x) for x in match[1][:-1].split("x")]
    spt, threads, waves, order = ([int(x) for x in field.split(",")] for field in match.groups()[1:])
    rank = len(shape)
    _check(0 <= axis < rank and all(len(v) == rank for v in (spt, threads, waves, order))
           and sorted(order) == list(range(rank)) and all(
               x > 0 and x & (x - 1) == 0 for v in (shape, spt, threads, waves) for x in v),
           "unproved-reduction-geometry")
    regs, active_lanes = [], []
    for n, items, lanes, warps in zip(shape, spt, threads, waves, strict=True):
        lanes = min(lanes, max(1, n // items))
        regs.append(min(items, n) * max(1, n // (items * lanes * warps)))
        active_lanes.append(lanes)
    _check(waves[axis] == 1, "unpriced-cross-wave-reduction")
    groups = width
    for dim, registers in enumerate(regs):
        if dim != axis:
            groups *= registers
    return dict(register_combines=groups * (regs[axis] - 1),
                intra_wave_combines=groups * (active_lanes[axis].bit_length() - 1))


def _scan_delta(ops, inventories, pairing, profile, width, changed, issues):
    expected = {i for i, op in ops.items() if op["name"] == "tt.scan"}
    native = [_index(arm[0]["normal_scan_services"]) for _, arm in inventories]
    for index, services in enumerate(native):
        own_ops, arm = inventories[index]
        sites = {i for i, op in own_ops.items() if op["name"] == "tt.scan"}
        _check(services.keys() <= sites and all(s["control_region"] == arm[2] for s in services.values())
               and bool(sites - services.keys()) == (_SCAN_GAP in arm[0]["physical_wave_work"]["unresolved"]),
               "unbound-native-scan-inventory")
    rows = []
    for oid in sorted(expected):
        # In a single warp an unchanged blocked layout fixes the active
        # lanes, local chunks, scan direction and carry ordering. The
        # surrounding logical SSA and single visit were matched separately.
        types = ops[oid]["types"]
        other = pairing[oid]
        left, right = native[0].get(oid), native[1].get(other)
        common_service = (left is right is None or left is not None and right is not None
                          and dict(left, operation=0) == dict(right, operation=0))
        common = (oid not in changed and len(types) == 2 and types[0] == types[1]
                  and ",#ttg.blocked<" in types[0] and width == 1 and common_service
                  and _direct_combiner(ops[oid], _INTEGER_COMBINERS | {"arith.addf", "arith.mulf"}))
        row = dict(site=oid, candidate_site=other, common=common, changed_types=oid in changed)
        rows.append(row)
        try:
            if common:
                row["delta_ns"] = {field: [0., 0.] for field in _FIELDS}
                continue
            _check(left is not None and right is not None, "changed-opaque-scan")
            prices = [scan_prices(item, profile, min(width, profile["partitions"]), arm[-1])
                      for item, (_, arm) in zip((left, right), inventories, strict=True)]
            row["delta_ns"] = {field: _delta(sorted(p[field] for p in prices[0]),
                                            sorted(p[field] for p in prices[1])) for field in _FIELDS}
        except _ERRORS as error:
            row["unavailable"] = str(error)
            issues.add("unpriced-scan-site")
    return rows


def compare(reference_text, candidate_text, *, before, after, record, grid, profile):
    """Require componentwise nonincrease after cancelling only common work.

    The caller still owns resource admission and the resident capacity gate.
    Deltas are reference minus candidate per CTA invocation, not elapsed time.
    """
    result = dict(proved=False, scope="single-visit-normal-collective-work")
    try:
        _check(len(grid) == 3 and all(type(x) is int and x > 0 for x in grid)
               and before["num_warps"] == after["num_warps"]
               and record["physical_input_sha256"] == after["physical_input_sha256"],
               "different-collective-launch-or-member")
        width = before["num_warps"]
        _check(type(width) is int and width > 0, "invalid-collective-width")
        ops, other = _inventory(reference_text), _inventory(candidate_text)
        logical_a, ids_a = _logical_order(reference_text, ops)
        logical_b, ids_b = _logical_order(candidate_text, other)
        _check(logical_a == logical_b, "different-logical-ssa-or-visit-order")
        pairing = dict(zip(ids_a, ids_b, strict=True))
        _check(any(op["name"] == "tt.scan" for op in ops.values()), "missing-matched-scan-sites")
        inventories = [(ops, _arms(reference_text, before, ops)), (other, _arms(candidate_text, after, other))]
        left, right = [arm[0] for _, arm in inventories]
        _check(all(left[k] and left[k] == right[k] for k in ("execution_context_sha256", "profile_payload_sha256")),
               "different-collective-context-or-profile")
        changed = {i for i, op in ops.items() if op["types"] != other[pairing[i]]["types"]}
        issues = set()
        payload = json.dumps(profile, sort_keys=True, allow_nan=False)
        tariffs = conversion_difference._tariffs(payload)
        result["scans"] = _scan_delta(ops, inventories, pairing, tariffs, width, changed, issues)
        result["conversions"] = _transport_delta(ops, inventories, pairing, tariffs, width, changed, issues)
        result["changed_memory_sites"] = sorted(i for i in changed if ops[i]["name"] in _MEMORY)
        if result["changed_memory_sites"]:
            issues.add("changed-vmem-ownership-without-paired-request-proof")
        reductions = [i for i, op in ops.items() if op["name"] == "tt.reduce"]
        result["changed_reduction_sites"] = [i for i in reductions if i in changed]
        result["reductions"] = []
        for i in result["changed_reduction_sites"]:
            j = pairing[i]
            row = dict(site=i, candidate_site=j, axis=ops[i]["axis"])
            result["reductions"].append(row)
            try:
                row.update(reference=_blocked_reduce(ops[i], width), candidate=_blocked_reduce(other[j], width))
                if any(row["candidate"][k] > row["reference"][k] for k in row["reference"]):
                    issues.add("possible-increase-in-local-collective-work")
            except _ERRORS as error:
                row["unavailable"] = str(error)
                issues.add("unproved-reduction-work")
        if any(ops[i]["name"] == "tt.reshape" for i in changed):
            issues.add("unproved-reassociated-reshape")
        ledger = [arm[1] for _, arm in inventories]
        counts = (*reduction_service._WORK, "valu_ns_cu", "unclassified_scalar_wave_groups",
                  "global_wave_packets", "global_payload_bytes", "duplicate_read_bytes")
        deltas = {k: reduction_service._number(ledger[0][k]) - reduction_service._number(ledger[1][k])
                  for k in counts}
        result["normal_work_delta"] = deltas
        local_keys = ("cross_wave_reduce_invocations", "cta_barriers", "wave_sync_sites")
        if any(w[key] for w in ledger for key in local_keys) or any(
                w[side]["wave_packets"] for w in ledger for side in ("lds_read", "lds_write")):
            issues.add("unpriced-collective-synchronization-or-scratch")
        if any(deltas[key] for key in ("global_wave_packets", "global_payload_bytes", "duplicate_read_bytes")):
            issues.add("unproved-equal-vmem-work")
        if any(deltas[k] < 0 for k in counts) or any(
                not isfinite(v[0]) or v[0] < 0 for group in ("scans", "conversions")
                for row in result[group] for v in row.get("delta_ns", {}).values()):
            issues.add("possible-increase-in-local-collective-work")
        result.update(proved=not issues, reason=sorted(issues)[0] if issues else "common-scan-and-nonincreasing-work",
                      issues=sorted(issues))
    except _ERRORS as error:
        result["reason"] = str(error) or "unavailable-collective-difference"
    return result
