"""Join the frozen one-axis prices and native two-axis port domains at fixed W."""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from decimal import Decimal, Inexact, localcontext
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import subprocess

from .memo_search import SharedConversionFactor, TableFactor, _product, _sum, solve
from .priority_domains import propagate
from .settings import generation_timeout


FIXED = "ordinary"
RANK_TWO = "priced-rank-two"
ZERO = Decimal(0)
INFINITY = Decimal("Infinity")
QUANTUM = Decimal("0.000000001")
MEMORY = {"tt.load", "tt.store"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes(), parse_float=Decimal)


def write(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def native_readback(probe, source):
    result = subprocess.run([probe, source, "--port-domains"], capture_output=True,
                            check=True, timeout=generation_timeout(60))
    return json.loads(result.stdout, parse_float=Decimal)


def price(value):
    result = Decimal(str(value))
    if not result.is_finite() or result < ZERO:
        raise ValueError(f"Negative or nonfinite work price: {value}")
    return result


def physical(ports, types, labels):
    return {label: types[ports[label]] for label in labels}


def original(item):
    return item["original"] if item.get("legal") else FIXED


def normalize_ports(graph):
    rows = {}
    for group in graph["groups"]:
        producer = group["producer"]
        label = original(graph["ops"].get(producer, {}))
        source = graph["types"][group["result"][label]]
        for use in group["uses"]:
            node = use["op"]
            label = original(graph["ops"][node])
            operand = node, use["ordinal"]
            if operand in rows:
                raise ValueError(f"Duplicate normalized operand {operand}")
            rows[operand] = (group["value"], group["block"], source,
                             graph["types"][use["port"][label]], tuple(use["through"]))
    return rows


def verify_rank_two_port(node, item, ports, *, result):
    """Check the native projected parent and retain any existing slice axis."""
    old_label = item["original"]
    old_type = ports[old_label]
    is_reduce_result = result and item["op"] == "tt.reduce"
    if old_type.count(old_label) != 1:
        raise ValueError(f"Rank-two parent unavailable on native port {node}")
    if ("#ttg.slice<" in old_type) != is_reduce_result:
        raise ValueError(f"Unexpected rank-two slice on native port {node}")
    if is_reduce_result and not any(f"#ttg.slice<{{dim = {axis}, parent = {old_label}" in old_type
                                    for axis in (0, 1)):
        raise ValueError(f"Rank-two reduction slice axis or parent changed at {node}")
    for label, observed in ports.items():
        if observed != old_type.replace(old_label, label, 1):
            raise ValueError(f"Rank-two relayout changes the non-parent port type at {node}")


def memory_dependencies(native, rank_two):
    """Find editable rank-two tensor ancestry before a memory boundary."""
    edges = defaultdict(set)
    for group in native["groups"]:
        edges[group["producer"]].update(use["op"] for use in group["uses"])
    dependencies = defaultdict(set)
    for source in rank_two:
        seen = {source}
        pending = deque(edges[source])
        while pending:
            target = pending.popleft()
            if target in seen:
                continue
            seen.add(target)
            op = native["ops"][target]["op"]
            if op in MEMORY:
                dependencies[target].add(source)
            elif op not in {"tt.atomic_rmw", "tt.atomic_cas", "tt.return", "tt.call", "scf.yield"}:
                pending.extend(edges[target])
    return dependencies


@dataclass(frozen=True)
class LocalWork:
    scope: tuple
    table: dict

    def value(self, assignment):
        return self.table.get(tuple(assignment[node] for node in self.scope), INFINITY)

    def factor(self, count, *, exact=False):
        products = {labels: _product(value, count) if exact else value * count for labels, value in self.table.items()}
        return TableFactor(self.scope, products)


@dataclass(frozen=True)
class ConversionWork:
    producer: str
    result: dict
    uses: tuple
    prices: dict

    def value(self, assignment):
        source = self.result[assignment[self.producer]]
        targets = {port[assignment[node]] for node, port in self.uses}
        return sum((self.prices.get((source, target), INFINITY)
                    for target in targets - {source}), ZERO)

    def factor(self, count):
        return SharedConversionFactor(self.producer, self.result, self.uses, self.prices, count)


def _scope_order(axes):
    def order(symbol):
        kind, index = symbol.split("/")
        return int(index), kind

    return -len(axes), tuple(sorted(map(order, axes)))


def visit_rank_weights(terms, coefficients):
    """Encode a lexicographic cost vector exactly for the scalar DP only."""
    with localcontext() as ctx:
        ctx.traps[Inexact] = True
        return _visit_rank_weights(terms, coefficients)


def _visit_rank_weights(terms, coefficients):
    order = sorted({axes for polynomial in coefficients.values() for axes in polynomial}, key=_scope_order)
    limits = defaultdict(list)
    exponent = 0
    # Upper-bound all legal assignments using prices in each native factor's domain.
    for block, _, term in terms:
        prices = (term.table if isinstance(term, LocalWork) else term.prices).values()
        finite = tuple(value for value in prices if value.is_finite())
        if any(value < ZERO for value in finite):
            raise ValueError("Negative visit coefficient price")
        term_limit = max(finite, default=ZERO) if isinstance(term, LocalWork) else _sum(finite)
        term_exponent = min((value.as_tuple().exponent for value in finite), default=0)
        for axes, (_, raw_count) in coefficients[block].items():
            count = Decimal(raw_count)
            exponent = min(exponent, count.as_tuple().exponent + term_exponent)
            limits[axes].append(_product(count, term_limit))
    scale = 10 ** -exponent
    bases = {}
    stride = 1
    for axes in reversed(order):
        maximum = _sum(limits[axes])
        numerator, denominator = maximum.as_integer_ratio()
        bound, remainder = divmod(numerator * scale, denominator)
        if remainder:
            raise ArithmeticError("Nonintegral exact visit cost bound")
        bases[axes] = Decimal(stride)
        stride *= 1 + bound
    weights = {block: _sum(_product(Decimal(high), bases[axes]) for axes, (_, high) in polynomial.items())
               for block, polynomial in coefficients.items()}
    return order, {block: (weight, weight) for block, weight in weights.items()}, len(Decimal(stride).as_tuple().digits) + 2


@dataclass
class Problem:
    domains: dict
    factors: tuple
    ordinary: dict
    preferred: dict
    constraints: tuple
    missing: list
    terms: tuple
    execution: dict
    native: dict
    rank_two: tuple
    conditional_loads: dict
    projected_slices: tuple
    visit_coefficients: dict | None = None
    visit_order: tuple = ()
    rank_precision: int = 0

    @property
    def blocking(self):
        return [issue for issue in self.missing if issue["blocking"]]

    def pending_projection(self, assignment):
        plan = self.plan(assignment)
        return [issue for issue in self.missing
                if issue["kind"] == "conditional-memory"
                and set(issue["depends_on"]).intersection(plan)]

    def plan(self, assignment):
        return {node: label for node, label in assignment.items() if label != self.ordinary[node]}

    def score(self, assignment):
        values = [(self.execution[block][1], term.value(assignment))
                  for block, _, term in self.terms]
        if any(not value.is_finite() for _, value in values):
            return INFINITY
        if self.visit_coefficients is not None:
            return _sum(_product(count, value) for count, value in values)
        return sum((count * value for count, value in values), ZERO)

    def describe(self, assignment):
        if assignment.keys() != self.domains.keys() or any(
                label not in self.domains[node] for node, label in assignment.items()):
            raise ValueError("Assignment does not cover the native domain")
        if self.visit_coefficients is not None:
            return dict(score=self.score(assignment), ordinary_score=self.score(self.ordinary),
                        ranking_objective="lexicographic-visit-coefficients", absolute_time_available=False,
                        visit_cost_vector=self.visit_cost_vector(assignment),
                        ordinary_visit_cost_vector=self.visit_cost_vector(self.ordinary))
        parts_before, parts_after = defaultdict(Decimal), defaultdict(Decimal)
        block_deltas = defaultdict(Decimal)
        for block, kind, term in self.terms:
            low, high = self.execution[block]
            base, selected = term.value(self.ordinary), term.value(assignment)
            if not base.is_finite() or not selected.is_finite():
                raise ValueError("Assignment activates a conversion with unavailable price")
            parts_before[kind] += high * base
            parts_after[kind] += high * selected
            block_deltas[block] += selected - base
        interval = [ZERO, ZERO]
        weighted = {}
        for block, delta in block_deltas.items():
            lo, hi = self.execution[block]
            low, high = sorted((delta * lo, delta * hi))
            interval[0] += low
            interval[1] += high
            if delta:
                weighted[block] = delta * hi
        return dict(score=sum(parts_after.values(), ZERO),
                    ordinary_score=sum(parts_before.values(), ZERO),
                    components=dict(parts_after), ordinary_components=dict(parts_before),
                    delta_upper_execution=sum(weighted.values(), ZERO),
                    delta_interval=interval, ceiling_block_deltas=weighted)


    def visit_cost_vector(self, assignment):
        if self.visit_coefficients is None:
            return None
        by_axis = defaultdict(list)
        for block, _, term in self.terms:
            value = term.value(assignment)
            if not value.is_finite():
                raise ValueError("Assignment activates a conversion with unavailable price")
            for axes, (_, count) in self.visit_coefficients[block].items():
                by_axis[axes].append(_product(Decimal(count), value))
        return [dict(axes=axes, work=_sum(by_axis[axes])) for axes in self.visit_order]


def layout_domains(native, frozen, include_rank_one, include_rank_two):
    domains, ports, prices, rank_two = {}, {}, {}, []
    if native["ops"].keys() != frozen["ops"].keys() or native["blocks"] != frozen["blocks"]:
        raise ValueError("Native and frozen graphs differ in their operation or execution identity")
    if normalize_ports(native) != normalize_ports(frozen):
        raise ValueError("Native and frozen ordinary normalized ports differ")
    for node, item in native["ops"].items():
        old = frozen["ops"][node]
        if any(item[key] != old[key] for key in ("op", "location", "block", "original")):
            raise ValueError(f"Native operation identity changed at {node}")
        if item["status"] == "fixed-incomplete-unary":
            raise ValueError(f"Incomplete native unary evidence at {node}")
        two = item["status"] == RANK_TWO
        if not two and (item["legal"] != old["legal"] or item["status"] != old["status"]):
            raise ValueError(f"Frozen rank-one domain changed at {node}")
        label = original(item)
        choices = item["legal"] if (include_rank_two if two else include_rank_one) else []
        domain = tuple(dict.fromkeys([label, *choices]))
        source = item["unary"] if two else old["unary"]
        if two:
            if price(source[label]).quantize(QUANTUM) != price(old["unary"][label]).quantize(QUANTUM):
                raise ValueError(f"Rank-two ordinary price differs from the sealed objective at {node}")
            if len(domain) > 1:
                rank_two.append(node)
        cost = {}
        for option in domain:
            native_option = item["original"] if option == FIXED else option
            if source:
                cost[option] = price(source[native_option]).quantize(QUANTUM)
            elif item["status"] in {"priced", RANK_TWO}:
                raise ValueError(f"Missing unary price at {node}, {option}")
        domains[node] = domain
        ports[node] = label
        prices[node] = cost
    return domains, ports, prices, tuple(rank_two)


def conditional_work(node, supplied, domains):
    scope = tuple(supplied["scope"])
    if (node not in scope or len(set(scope)) != len(scope)
            or any(peer not in domains for peer in scope) or not supplied.get("evidence")):
        raise ValueError(f"Incomplete conditional load dependency or evidence at {node}")
    choices = tuple(domains[peer] for peer in scope)
    raw = supplied["table"]
    own_first = (node, *(peer for peer in scope if peer != node))
    order = tuple(scope.index(peer) for peer in own_first)
    table = {tuple(labels[index] for index in order): price(raw[labels]).quantize(QUANTUM)
             for labels in product(*choices) if labels in raw}
    coverage = 1
    for options in choices:
        coverage *= len(options)
    if len(table) != coverage:
        raise ValueError(f"Conditional load at {node} covers {len(table)}/{coverage} assignments")
    return LocalWork(own_first, table)


def build(native, frozen, execution, pricer, *, include_rank_one=True, include_rank_two=True,
          conditional_loads=None, legacy_memory=False, visit_coefficients=None):
    """Build an absolute score with unchanged ordinary work and independent native labels."""
    execution = {int(block): tuple(map(Decimal, bounds)) for block, bounds in execution.items()}
    for block, (lo, hi) in execution.items():
        if not lo.is_finite() or not hi.is_finite() or not ZERO <= lo <= hi:
            raise ValueError(f"Invalid execution interval at block {block}")
    domains, ordinary, unary, rank_two = layout_domains(
        native, frozen, include_rank_one, include_rank_two)
    missing, terms, slices = [], [], []
    accepted = {}
    conditional_loads = conditional_loads or {}
    dependencies = memory_dependencies(native, rank_two)
    for node, item in native["ops"].items():
        required = dependencies.get(node, set())
        supplied = conditional_loads.get(node)
        work = None
        if supplied is not None:
            try:
                if item["op"] not in MEMORY:
                    raise ValueError(f"Conditional memory table points to {item['op']}")
                work = conditional_work(node, supplied, domains)
                accepted[node] = supplied["evidence"]
                required = required - set(work.scope)
            except (KeyError, TypeError, ValueError, ArithmeticError) as error:
                missing.append(dict(kind="conditional-load", node=node, depends_on=sorted(required),
                                    reason=str(error), blocking=not legacy_memory))
        if required:
            missing.append(dict(kind="conditional-memory", node=node, op=item["op"],
                                depends_on=sorted(required), blocking=False,
                                disposition="legacy-objective" if legacy_memory
                                else "winner-revalidation",
                                reason="No qualified compiler observation for rank-two tensor ancestry"))
        if work is None and unary[node]:
            work = LocalWork((node,), {(label,): value for label, value in unary[node].items()})
        if work is not None:
            kind = item["op"].removeprefix("tt.") if item["op"] in MEMORY else "other"
            terms.append((item["block"], kind, work))

    types = native["types"]
    facts = {(types[row["from"]], types[row["to"]]): row["fact"] for row in native["facts"]}
    evaluated = {}
    for row in native["groups"]:
        producer = row["producer"]
        if producer not in domains:
            domains[producer] = (FIXED,)
            ordinary[producer] = FIXED
        result = physical(row["result"], types, domains[producer])
        if producer in rank_two:
            item = native["ops"][producer]
            verify_rank_two_port(producer, item, result, result=True)
            if item["op"] == "tt.reduce":
                slices.append(dict(node=producer, value=row["value"], block=row["block"],
                                   result=result))
        uses = []
        for use in row["uses"]:
            port = physical(use["port"], types, domains[use["op"]])
            if use["op"] in rank_two:
                verify_rank_two_port(use["op"], native["ops"][use["op"]], port, result=False)
            uses.append((use["op"], port))
        prices = {}
        pairs = {(left, right) for left in result.values() for _, port in uses
                 for right in port.values() if left != right}
        base_src = result[ordinary[producer]]
        base_pairs = {(base_src, port[ordinary[node]]) for node, port in uses} & pairs
        for pair in sorted(pairs):
            if pair not in evaluated:
                try:
                    evaluated[pair] = price(pricer(facts[pair]))
                except (KeyError, ValueError, ArithmeticError) as error:
                    evaluated[pair] = str(error)
            value = evaluated[pair]
            if isinstance(value, Decimal):
                prices[pair] = value
            else:
                missing.append(dict(kind="conversion", value=row["value"], block=row["block"],
                                    pair=pair, reason=value, blocking=pair in base_pairs))
        if pairs:
            terms.append((row["block"], "conversion",
                          ConversionWork(producer, result, tuple(uses), prices)))
    for node in sorted(conditional_loads.keys() - native["ops"].keys()):
        missing.append(dict(kind="conditional-load", node=node,
                            reason="Conditional evidence does not name a native operation",
                            blocking=not legacy_memory))
    order, precision = (), 0
    if visit_coefficients is not None:
        order, execution, precision = visit_rank_weights(terms, visit_coefficients)
    factors = tuple(term.factor(execution[block][1], exact=visit_coefficients is not None)
                    if isinstance(term, LocalWork) else term.factor(execution[block][1])
                    for block, _, term in terms)
    preferred = propagate(domains, ordinary, terms, native)
    return Problem(domains, factors, ordinary, preferred, (), missing, tuple(terms), execution,
                   native, rank_two, accepted, tuple(slices), visit_coefficients, tuple(order), precision)


def run(problem, *, constraints=(), **solve_kwargs):
    result = solve(problem.domains, problem.factors, problem.ordinary, problem.preferred,
                   constraints=(*problem.constraints, *constraints), **solve_kwargs)
    if result["assignment"] is not None:
        details = problem.describe(result["assignment"])
        if result["score"] != details["score"]:
            raise ValueError("Solver score differs from independent native factor replay")
        result["details"] = details
        result["pending_projection"] = problem.pending_projection(result["assignment"])
    return result


def materialize(root, name, source, problem, result, probe, native, verify):
    """Write the selected legal assignment and verify all normalized native ports."""
    assignment = result["assignment"]
    if assignment is None:
        raise ValueError("No admissible assignment to write")
    plan = problem.plan(assignment)
    target = Path(root) / name
    target.mkdir(parents=True)
    plan_path = target / "plan.json"
    early_path = target / "early.ttgir"
    write(plan_path, plan)
    if plan:
        rewritten = subprocess.run([probe, source, plan_path], capture_output=True,
                                   check=True, timeout=generation_timeout(60))
        early_path.write_bytes(rewritten.stdout)
    else:
        early_path.write_bytes(source.read_bytes())
    after = native_readback(probe, early_path)
    expected = verify.original(native) | plan
    observed = verify.original(after)
    mapping = dict(zip(verify.operations(native), verify.operations(after), strict=True))
    for left, right in mapping.items():
        old, new = native["ops"][left], after["ops"][right]
        if (any(old[key] != new[key] for key in ("op", "location", "block"))
                or expected.get(left) != observed.get(right)):
            raise ValueError(f"Writeback operation identity or layout differs at {left}/{right}")
    before_ports, after_ports = verify.port_rows(native, expected), verify.port_rows(after, observed)
    if before_ports != after_ports:
        raise ValueError("Writeback normalized native operand/result ports differ")
    proof = dict(semantic_operations=len(mapping), normalized_ports=len(before_ports),
                 explicit_before=len(native["explicit"]), explicit_after=len(after["explicit"]),
                 changed_operations=Counter(native["ops"][node]["op"] for node in plan),
                 rank_two_reduction_slices=sum(row["node"] in plan for row in problem.projected_slices),
                 mapping=mapping)
    write(target / "writeback.json", proof)
    return dict(early_path=str(early_path.relative_to(root)), early_sha256=digest(early_path),
                plan_path=str(plan_path.relative_to(root)), plan_sha256=digest(plan_path),
                writeback=proof)
