"""Recover fixed-W scoring evidence from the frozen IR and native probe."""

from collections import ChainMap, Counter, defaultdict, deque
from decimal import Decimal
from itertools import product
import operator
import re


SSA = r"%[\w.$-]+(?:#[0-9]+)?"
ASSIGNMENT = re.compile(rf"(?P<result>{SSA})(?::[0-9]+)?\s*=\s*(?P<body>.*)")
CONTROL = re.compile(r"scf\.(for|if|while|index_switch)\b")
FOR = re.compile(rf"scf\.for\s+(?P<unsigned>unsigned\s+)?{SSA}\s*=\s*"
                 rf"(?P<lower>{SSA})\s+to\s+(?P<upper>{SSA})\s+step\s+(?P<step>{SSA})")
SCALAR_TYPE = re.compile(r"\b(index|i[1-9][0-9]*)\b\Z")
SCALAR_OPERAND = re.compile(rf"({SSA}|-?[0-9]+|true|false)\Z")
STRUCTURAL = {
    "arith.constant", "tt.splat", "tt.make_range", "tt.addptr", "tt.bitcast",
    "tt.broadcast", "tt.expand_dims", "scf.for", "scf.if", "scf.while", "scf.yield",
}
MEMORY = {"tt.load", "tt.store", "tt.atomic_rmw", "tt.atomic_cas", "hcu.buffer_load",
          "hcu.buffer_store"}
COMPARE = {"eq": operator.eq, "ne": operator.ne, "lt": operator.lt, "le": operator.le,
           "gt": operator.gt, "ge": operator.ge}
INTEGER_OPS = {
    "addi": operator.add, "subi": operator.sub, "muli": operator.mul, "andi": operator.and_,
    "ori": operator.or_, "xori": operator.xor, "minsi": min, "maxsi": max,
    "minui": min, "maxui": max,
}


def price_number(value):
    result = Decimal(str(value))
    if not result.is_finite() or result < 0:
        raise ValueError(f"Invalid analytic price {value!r}")
    return result


def normalize_native(graph):
    """Retain a priced ordinary node when native alternative evidence is partial."""
    ops = {}
    for node, item in graph["ops"].items():
        if (item["status"] == "fixed-incomplete-unary" and not item["legal"]
                and item["original"] in item["unary"]):
            item = dict(item, status="fixed-price-ordinary")
        ops[node] = item
    return dict(graph, ops=ops)


def newly_editable_rank_two_prices(graph, archive):
    """Transfer each native layout's relative demand to its sealed ordinary price."""
    if archive is None:
        return {}, {}
    effective, receipts = {}, {}
    for node, item in graph["ops"].items():
        old = archive["ops"].get(node, {})
        if item["status"] != "priced-rank-two" or old.get("status") == "priced-rank-two":
            continue
        ordinary = item["original"]
        archived_prices, native_prices = old.get("unary", {}), item["unary"]
        if ordinary not in archived_prices:
            continue
        native = price_number(native_prices[ordinary])
        sealed = price_number(archived_prices[ordinary])
        if native == sealed:
            continue
        if not native or not sealed:
            raise ValueError(f"New rank-two vertex has non-comparable ordinary prices at {node}")
        effective[node] = {label: price_number(archived_prices[label]) if label in archived_prices else
                           sealed * price_number(native_prices[label]) / native for label in item["legal"]}
        receipts[node] = dict(sealed_ordinary=sealed, native_ordinary=native,
                              effective=effective[node], method="sealed-ordinary-relative-native")
    return effective, receipts


def apply_effective_unary(graph, effective):
    ops = {node: dict(item, unary=effective[node]) if node in effective else item
           for node, item in graph["ops"].items()}
    return dict(graph, ops=ops)


def wave_equivalent_memory_prices(graph, archive, effective):
    """Bind a proved lane permutation to the same fixed-W global packet work."""
    patched = effective.copy()
    bindings = {}
    for node, item in graph["ops"].items():
        if item["op"] not in {"tt.load", "tt.store"} or item["status"] != "priced-rank-two":
            continue
        ordinary = item["original"]
        old = archive["ops"].get(node, {}).get("unary", {}) if archive is not None else {}
        native = item["unary"]
        baseline = price_number(old.get(ordinary, native[ordinary]))
        values = {label: price_number(value) for label, value in native.items()}
        values.update(patched.get(node, {}))
        for label, facts in item["unary_facts"].items():
            if facts.get("wave_address_packet_equivalence") != "native-lane-bit-permutation":
                continue
            if label not in item["legal"] or label == ordinary:
                raise ValueError(f"Invalid wave packet evidence at {node}")
            bindings.setdefault(node, {})[label] = dict(
                previous=values[label], effective=baseline, ordinary=ordinary,
                method="native-lane-bit-permutation", scope="wave-wide-address-packets")
            values[label] = baseline
        if node in bindings:
            values[ordinary] = baseline
            patched[node] = values
    return patched, bindings


def complete_unary(catalogue, frozen=None, *, rank_two_order=False):
    """Carry over matching sealed prices and recover missing exact labels natively."""
    if frozen is not None and (frozen["ops"].keys() != catalogue["ops"].keys()
                               or frozen["blocks"] != catalogue["blocks"]):
        raise ValueError("Frozen unary evidence has a different operation or block identity")
    ops, audit = {}, {}
    for node, item in catalogue["ops"].items():
        old = frozen["ops"][node] if frozen is not None else None
        if old is not None:
            if any(old[key] != item[key] for key in ("op", "block", "location")):
                raise ValueError(f"Frozen unary evidence names a different operation at {node}")
            new_bridge = item["status"] == "structural" and item["op"] in STRUCTURAL
            new_common_cast = item["status"] == "priced-rank-two" and item["op"] == "tt.fp_to_fp" and all(
                item["unary_facts"].get(label, {}).get("layout_delta_only") is True
                for label in item["legal"])
            newly_bound = (rank_two_order and (new_bridge or new_common_cast)
                           and old["status"] == "fixed-unsupported" and not old["original"]
                           and not old["legal"] and not old["unary"])
            if old["original"] != item["original"] and not newly_bound:
                raise ValueError(f"Frozen unary evidence names a different ordinary layout at {node}")
        labels = item["legal"] or ([item["original"]] if item["original"] else [])
        native_prices = item["unary"]
        values, facts, sources = {}, {}, {}
        for label in labels:
            if old is not None and label in old["unary"]:
                values[label] = price_number(old["unary"][label])
                sources[label] = "frozen-unary"
                source_facts = old.get("unary_facts", {})
            elif label in native_prices:
                values[label] = price_number(native_prices[label])
                sources[label] = "native-analytic-unary"
                source_facts = item.get("unary_facts", {})
            else:
                continue
            if label in source_facts:
                facts[label] = source_facts[label]
        status = item["status"]
        if values:
            if not all(label in values for label in labels):
                raise ValueError(f"Missing unary price for a legal label at {node} ({item['op']})")
            disposition = "editable-priced" if item["legal"] else "fixed-priced-ordinary"
        elif status == "structural":
            disposition = "editable-structural"
        elif status in {"priced", "priced-rank-two", "fixed-incomplete-unary"}:
            raise ValueError(f"Missing native ordinary unary price at {node} ({item['op']})")
        elif item["op"] in STRUCTURAL:
            disposition = "fixed-structural"
        elif item["op"] in MEMORY:
            disposition = "fixed-memory-unpriced"
        else:
            disposition = "fixed-compute-unpriced"
        ops[node] = dict(item, unary=values, unary_facts=facts)
        audit[node] = dict(op=item["op"], native_status=status, disposition=disposition,
                           legal_labels=len(item["legal"]), sources=sources)
    return dict(catalogue, ops=ops), {
        "dispositions": dict(Counter(row["disposition"] for row in audit.values())),
        "labels": dict(Counter(source for row in audit.values() for source in row["sources"].values())),
        "nodes": audit,
    }


def unsigned_value(value, type_name):
    if type_name == "index":
        return value if value >= 0 else None
    return value % (1 << int(type_name[1:]))


def signed_value(value, type_name):
    if type_name == "index":
        return value
    if type_name == "i1":
        return value % 2
    width = int(type_name[1:])
    return (value + (1 << (width - 1))) % (1 << width) - (1 << (width - 1))


def scalar_value(text, values):
    operand = SCALAR_OPERAND.fullmatch(text.strip())
    if operand is None:
        return None
    token = operand[1]
    if token.startswith("%"):
        return values.get(token, (None, None))[0]
    if token in {"true", "false"}:
        return int(token == "true")
    return int(token)


def divide(left, right):
    quotient = abs(left) // abs(right)
    return -quotient if (left < 0) != (right < 0) else quotient


def integer_result(op, values, kind):
    if any(value is None for value in values):
        return None
    left, right = values
    if op in {"minui", "maxui", "divui", "remui", "ceildivui", "shrui"}:
        left, right = (unsigned_value(value, kind) for value in values)
        if left is None or right is None:
            return None
    if op in INTEGER_OPS:
        return INTEGER_OPS[op](left, right)
    if op in {"divsi", "divui", "floordivsi", "ceildivsi", "ceildivui", "remsi", "remui"}:
        if not right:
            return None
        if op.startswith("ceil"):
            return -(-left // right)
        if op == "floordivsi":
            return left // right
        quotient = divide(left, right)
        return left - quotient * right if op.startswith("rem") else quotient
    if op in {"shli", "shrsi", "shrui"} and 0 <= right < (64 if kind == "index" else int(kind[1:])):
        return left << right if op == "shli" else left >> right
    return None


def scalar_definition(body, values):
    """Evaluate only scalar integer expressions with complete compile-time inputs."""
    name, _, rest = body.partition(" ")
    if not name.startswith("arith."):
        return None
    op = name.removeprefix("arith.")
    args, separator, type_name = rest.partition(":")
    kind = type_name.split(" loc(", 1)[0].strip()
    source_kind, _, kind = kind.rpartition(" to ")
    if not separator or not SCALAR_TYPE.fullmatch(kind):
        return None
    operands = args.strip().split(",")
    terms = [scalar_value(arg, values) for arg in operands]
    if op == "constant" and len(terms) == 1:
        result = terms[0]
    elif op == "select" and len(terms) == 3 and terms[0] in (0, 1):
        result = terms[1] if terms[0] else terms[2]
    elif op == "cmpi" and len(terms) == 3 and None not in terms[1:]:
        predicate = operands[0].strip()
        left, right = terms[1:]
        if predicate.startswith("u"):
            left, right = unsigned_value(left, kind), unsigned_value(right, kind)
        test = COMPARE.get(predicate.lstrip("su"))
        return (int(test(left, right)), "i1") if test and left is not None and right is not None else None
    elif op in {"extsi", "extui", "trunci", "index_cast", "index_castui"} and len(terms) == 1:
        result = terms[0]
        if result is not None and op in {"extui", "index_castui"}:
            result = unsigned_value(result, source_kind)
        elif result is not None and op == "extsi" and source_kind == "i1":
            result = -result
    elif len(terms) == 2:
        result = integer_result(op, terms, kind)
        if op in {"divsi", "ceildivsi", "floordivsi", "remsi"} and kind != "index" and (
                terms == [-(1 << (int(kind[1:]) - 1)), -1]):
            return None
    else:
        return None
    if result is None:
        return None
    return signed_value(result, kind), kind


def for_visit(text, values):
    match = FOR.match(text)
    if match is None:
        raise ValueError(f"Unrecognized scf.for header: {text}")
    variables = {role: match[role] for role in ("lower", "upper", "step")}
    bounds = {role: values.get(token, (None, None)) for role, token in variables.items()}
    if match["unsigned"]:
        bounds = {role: (unsigned_value(value, kind), kind) if value is not None else (value, kind)
                  for role, (value, kind) in bounds.items()}
    lower, upper, step = (bounds[role][0] for role in variables)
    if step is not None and step <= 0:
        raise ValueError(f"Nonpositive static scf.for step at {text}")
    if variables["lower"] == variables["upper"] or (None not in (lower, upper) and upper <= lower):
        trips, source = 0, "compile-time-empty-range"
    elif None in (lower, upper, step):
        trips, source = None, "unproved-runtime-loop"
    else:
        trips, source = max(0, (upper - lower + step - 1) // step), "compile-time-ssa"
    return dict(source=source, trips=trips, operands=variables,
                constants={role: bound[0] for role, bound in bounds.items()})


def control_sites(text):
    scopes = {}
    for line in text.splitlines():
        body = line.strip()
        if not body or body.startswith("//"):
            continue
        depth = len(line) - len(line.lstrip())
        if body.startswith("tt.func "):
            scopes.clear()
        for nested in tuple(scopes):
            if nested > depth:
                del scopes[nested]
        assignment = ASSIGNMENT.fullmatch(body)
        if assignment is not None:
            body = assignment["body"]
        control = CONTROL.match(body)
        values = ChainMap(*reversed(scopes.values()))
        if control is not None:
            kind = control[1]
            if kind == "for":
                data = for_visit(body, values)
            elif kind in {"if", "index_switch"}:
                operand = re.match(rf"\s+({SSA})(?=\s)", body[control.end():])
                data = {"condition": scalar_value(operand[1], values) if operand else None}
            else:
                data = {"trips": None, "source": "unproved-runtime-loop"}
            yield "scf." + kind, data
        if assignment is not None:
            result = scalar_definition(body, values) or (None, None)
            scopes.setdefault(depth, {})[assignment["result"]] = result


def complete_execution(graph, source, frozen_execution=None, structured_visits=None):
    """Return per-block visits and their proof or modeling policy."""
    blocks = sorted(graph["blocks"], key=lambda row: row["id"])
    old = {str(block): bounds for block, bounds in (frozen_execution or {}).items()}
    owners = defaultdict(list)
    successors, predecessors = defaultdict(list), {}
    for block in blocks:
        key = block["id"]
        predecessors[key] = len(block["predecessors"])
        for pred in block["predecessors"]:
            successors[pred].append(key)
        owners[block["owner"]].append(block)
    ready = deque(key for key, count in predecessors.items() if not count)
    while ready:
        for successor in successors[ready.popleft()]:
            predecessors[successor] -= 1
            if not predecessors[successor]:
                ready.append(successor)
    if any(predecessors.values()):
        raise ValueError("Unmodeled cyclic CFG execution")
    if old.keys() - {str(block["id"]) for block in blocks}:
        raise ValueError("Frozen execution evidence names absent native blocks")
    controls = [group for group in owners.values()
                if CONTROL.fullmatch(group[0]["owner_op"])]
    found = list(control_sites(source.read_text(encoding="utf-8")))
    if [kind for kind, _ in found] != [group[0]["owner_op"] for group in controls]:
        raise ValueError("Frozen TTGIR and native control operation preorder differ")
    facts = structured_visits or ()
    if [fact.get("kind") for fact in facts] != [kind for kind, _ in found]:
        facts = ()
    proved_controls = []
    loops, visits = {}, {}
    for control_index, (group, (kind, data)) in enumerate(zip(controls, found, strict=True)):
        if facts:
            fact = facts[control_index]
            trips = fact.get("exact_trips")
            condition = fact.get("exact_condition")
            if kind == "scf.for" and type(trips) is int and trips >= 0:
                data = dict(data, trips=trips, source="native-bound-exact-visits")
                proved_controls.append(dict(control=control_index, kind=kind, region=fact["region"], trips=trips))
            elif kind == "scf.if" and type(condition) is bool:
                data = dict(data, condition=int(condition))
                proved_controls.append(dict(control=control_index, kind=kind, region=fact["region"],
                                            condition=condition))
        if kind == "scf.for":
            if len(group) != 1 or group[0]["loops"][:1] != [len(loops)]:
                raise ValueError(f"Native scf.for block identity differs at {group[0]['id']}")
            loops[len(loops)] = data if data["trips"] is not None else dict(data, symbol=f"for/{control_index}")
            continue
        if kind == "scf.while" and len(group) != 2:
            raise ValueError(f"Native scf.while region count differs at {group[0]['id']}")
        for index, block in enumerate(group):
            if kind == "scf.while":
                before = index == 0
                visit = dict(source=data["source"], symbol=f"while/{control_index}",
                             bounds=(int(before), int(before)),
                             role="before-condition" if before else "after-body")
            elif kind == "scf.if" and data["condition"] in (0, 1):
                taken = int(index == 1 - data["condition"])
                visit = dict(source="compile-time-ssa-branch", bounds=(taken, taken))
            else:
                visit = dict(source="runtime-branch-visitation-bounds", bounds=(0, 1))
            visits[block["id"]] = visit
    if len(loops) != graph["for_count"]:
        raise ValueError("Native scf.for count differs from parsed loop evidence")

    execution, receipt, coefficients = {}, {}, {}
    for block in blocks:
        key = str(block["id"])
        multipliers = []
        for loop in reversed(block["loops"]):
            data = loops[loop]
            factor = dict(data, loop=loop, bounds=(data["trips"],) * 2)
            if data["trips"] is None:
                factor["bounds"] = (0, 0)
            multipliers.append(factor)
        multipliers.extend(dict(visits.get(branch, {
            "source": "runtime-cfg-visitation-bounds", "bounds": (0, 1)
        }), branch=branch) for branch in reversed(block["branches"]))
        polynomial = {(): (1, 1)}
        for factor in multipliers:
            next_cost = defaultdict(lambda: (0, 0))
            lo, hi = factor["bounds"]
            for axes, (left, right) in polynomial.items():
                previous = next_cost[axes]
                next_cost[axes] = previous[0] + left * lo, previous[1] + right * hi
                if "symbol" in factor:
                    repeated = tuple(sorted((*axes, factor["symbol"])))
                    previous = next_cost[repeated]
                    next_cost[repeated] = previous[0] + left, previous[1] + right
            polynomial = {axes: bound for axes, bound in next_cost.items() if bound[1]}
        low, high = polynomial.get((), (0, 0))
        has_symbols = any(polynomial.keys())
        chosen, provenance = (low, high), "native-region-composition"
        if key in old:
            prior = tuple(map(price_number, old[key]))
            if len(prior) != 2 or prior[1] < prior[0]:
                raise ValueError(f"Invalid frozen execution bounds at block {key}")
            if not has_symbols and low <= prior[0] <= prior[1] <= high:
                chosen, provenance = prior, "frozen-bounds-consistent-with-native-regions"
        if not has_symbols:
            polynomial = {(): chosen} if chosen[1] else {}
        execution[key] = chosen
        coefficients[int(key)] = polynomial
        receipt[key] = dict(bounds=(chosen[0], None) if has_symbols else chosen,
                            source="unproved-runtime-visits" if has_symbols else provenance,
                            owner_op=block["owner_op"], factors=multipliers, frozen_bounds=old.get(key),
                            visit_coefficients=[dict(axes=axes, bounds=bounds) for axes, bounds in polynomial.items()])
    if not any(any(polynomial.keys()) for polynomial in coefficients.values()):
        coefficients = None
    return execution, {"blocks": receipt, "native_bound_controls": proved_controls}, coefficients


def conversion_pairs(graph):
    pairs = defaultdict(set)
    for group in graph["groups"]:
        for use in group["uses"]:
            baseline = []
            for node, port in ((group["producer"], group["result"]), (use["op"], use["port"])):
                row = graph["ops"].get(node, {})
                key = row["original"] if row.get("legal") else "ordinary"
                baseline.append(port[key])
            for src, dst in product(group["result"].values(), use["port"].values()):
                if src != dst:
                    pairs[src, dst].add((group["value"], group["block"], [src, dst] == baseline))
    return pairs


def complete_conversions(graph, frozen, pricer):
    """Use native route facts or exact typed frozen facts to price distinct boundaries."""
    ports = graph["types"]
    known = {(row["from"], row["to"]): row["fact"] for row in graph["facts"]}
    archived = {} if frozen is None else {
        (frozen["types"][row["from"]], frozen["types"][row["to"]]): row["fact"]
        for row in frozen["facts"]
    }
    recovered, audit = [], []
    for (src, dst), uses in sorted(conversion_pairs(graph).items()):
        pair = ports[src], ports[dst]
        fact = known.get((src, dst))
        evidence = "native-analytic-route"
        if fact is None:
            fact = archived.get(pair)
            evidence = "frozen-identical-typed-route"
        row = dict(src=pair[0], dst=pair[1], groups=len({(value, block) for value, block, _ in uses}),
                   baseline_groups=len({(value, block) for value, block, base in uses if base}))
        if fact is None:
            row.update(source="unavailable", reason="no-analytic-route-for-typed-pair")
        else:
            try:
                value = price_number(pricer(fact))
            except (KeyError, ValueError, ArithmeticError) as error:
                row.update(source="unavailable", reason=str(error), route=fact.get("route"))
            else:
                row.update(source=evidence, price=value, route=fact["route"])
                if (src, dst) not in known:
                    recovered.append({"from": src, "to": dst, "fact": fact})
        audit.append(row)
    receipt = dict(sources=dict(Counter(row["source"] for row in audit)),
                   unavailable_baseline_pairs=sum(row["source"] == "unavailable" and row["baseline_groups"] > 0
                                                  for row in audit), pairs=audit)
    return dict(graph, facts=[*graph["facts"], *recovered]), receipt


def audit_conversions(graph, pricer):
    return complete_conversions(graph, None, pricer)[1]
