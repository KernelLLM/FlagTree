"""Generate fixed-W layout domains from ordinary native use-def ports and solve them."""

import argparse
from collections import Counter, defaultdict, deque
from decimal import Decimal
from graphlib import TopologicalSorter
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
import sys


ZERO = Decimal(0)
UNARY_QUANTUM = Decimal("0.000000001")
FIXED = "ordinary"
ARMS = {"seed-only": (), "forward": ("producer-to-consumer",),
        "both": ("producer-to-consumer", "consumer-to-producer")}


def read(path):
    return json.loads(path.read_bytes(), parse_float=Decimal)


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_module(path, name):
    spec = spec_from_file_location(name, path)
    module = module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def local_minima(native):
    minima = {}
    for node, item in native["ops"].items():
        costs = {key: Decimal(price).quantize(UNARY_QUANTUM) for key, price in item["unary"].items()}
        if costs:
            best = min(costs.values())
            minima[node] = sorted(key for key, price in costs.items() if price == best)
    return minima


def propagate(native, directions):
    domains = {node: [item["original"]] if item["legal"] else [FIXED]
               for node, item in native["ops"].items()}
    paths = defaultdict(dict)
    links = []
    graph = defaultdict(list)
    queue = deque()
    minima = local_minima(native)
    for node, item in native["ops"].items():
        if item["status"] == "priced":
            for layout in minima[node]:
                paths[node][layout] = {"seed": node, "basis": "native-unary-minimum"}
                queue.append((node, layout))
                if layout not in domains[node]:
                    domains[node].append(layout)
    for group in native["groups"]:
        source = group["producer"]
        for use in group["uses"]:
            target = use["op"]
            if source == target or source not in domains or target not in domains:
                continue
            if not native["ops"][source]["legal"] or not native["ops"][target]["legal"]:
                continue
            for left, source_type in group["result"].items():
                for right, target_type in use["port"].items():
                    if source_type != target_type:
                        continue
                    edge = len(links)
                    links.append(dict(producer=source, producer_layout=left, consumer=target,
                                      consumer_layout=right, value=group["value"], block=group["block"],
                                      operand=use["ordinal"], through=use["through"], port_type=source_type))
                    graph[source, left].append((target, right, edge, "producer-to-consumer"))
                    graph[target, right].append((source, left, edge, "consumer-to-producer"))
    while queue:
        node, layout = queue.popleft()
        for peer, choice, edge, direction in graph[node, layout]:
            if direction not in directions or choice in paths[peer]:
                continue
            paths[peer][choice] = dict(seed=paths[node][layout]["seed"], previous_node=node,
                                      previous_layout=layout, link=edge, direction=direction)
            queue.append((peer, choice))
            if choice not in domains[peer]:
                domains[peer].append(choice)
    # Ordinary seed layouts stay present even if no priced minimum reaches them.
    # Their fallback provenance does not become a propagation source.
    for node, choices in domains.items():
        for choice in choices:
            paths[node].setdefault(choice, {"seed": node, "basis": "ordinary-compiler-port"})
    return domains, dict(paths), links, minima


def make_problem(native, domains, execution, pricing, factors):
    graph = {node: set() for node in domains}
    groups = []
    unknown_invariant = []
    receipts = []
    facts = {(row["from"], row["to"]): row["fact"] for row in native["facts"]}
    for group in native["groups"]:
        producer = group["producer"]
        graph.setdefault(producer, set())
        result = {label: group["result"][label] for label in domains.get(producer, [FIXED])}
        uses = tuple(factors.Use(use["op"], {label: use["port"][label] for label in domains[use["op"]]})
                     for use in group["uses"])
        targets = {typ for use in uses for typ in use.port.values()}
        pairs = {(src, dst) for src in result.values() for dst in targets if src != dst}
        if not pairs:
            continue
        prices = {}
        fixed_targets = {next(iter(use.port.values())) for use in uses if len(set(use.port.values())) == 1}
        for pair in sorted(pairs):
            try:
                prices[pair] = Decimal(str(pricing(facts[pair])))
            except (ValueError, KeyError) as error:
                if len(set(result.values())) != 1 or pair[1] not in fixed_targets:
                    raise ValueError(f"Layout-dependent unpriced factor at {group['value']}, block "
                                     f"{group['block']}, types {pair}") from error
                prices[pair] = ZERO
                unknown_invariant.append(dict(value=group["value"], block=group["block"], pair=pair))
        receipts.append(group)
        groups.append(factors.Group(producer, result, uses, Decimal(execution[group["block"]]), prices))
        for use in uses:
            graph[use.node].add(producer)
    unary = {}
    for node in TopologicalSorter(graph).static_order():
        item = native["ops"].get(node, {})
        cost = {key: Decimal(price).quantize(UNARY_QUANTUM) for key, price in item.get("unary", {}).items()}
        unary[node] = {label: Decimal(execution[item["block"]]) * cost.get(
            item["original"] if label == FIXED else label, ZERO) if cost else ZERO
                       for label in domains.get(node, [FIXED])}
    return factors.Problem(unary, groups), receipts, unknown_invariant


def serialized(problem):
    return dict(unary=problem.unary, groups=[dict(producer=group.producer, result=group.result,
                uses=[dict(node=use.node, port=use.port) for use in group.uses], count=group.count,
                prices=[[source, target, cost] for (source, target), cost in sorted(group.price.items())])
                for group in problem.groups])


def path_from(node, label, paths, links):
    trail = []
    record = paths[node][label]
    while "link" in record:
        trail.append(dict(direction=record["direction"], **links[record["link"]]))
        node, label = record["previous_node"], record["previous_layout"]
        record = paths[node][label]
    return dict(seed=node, layout=label, basis=record["basis"], path=list(reversed(trail)))


def describe_score(native, problem, group_rows, assignment, baseline, execution):
    block_deltas = defaultdict(Decimal)
    unary = sum(problem.unary[node][choice] for node, choice in assignment.items())
    base_unary = sum(problem.unary[node][choice] for node, choice in baseline.items())
    for node in problem.order:
        current = problem.unary[node][assignment[node]] - problem.unary[node][baseline[node]]
        if current:
            block_deltas[native["ops"][node]["block"]] += current
    before = after = ZERO
    fact_by_pair = {(f["from"], f["to"]): f["fact"]["route"] for f in native["facts"]}
    routes_before, routes_after = Counter(), Counter()
    changes = []
    for group, raw in zip(problem.groups, group_rows, strict=True):
        old, new = group.value(baseline), group.value(assignment)
        before += old
        after += new
        block_deltas[raw["block"]] += new - old
        for variant, route_counts in ((baseline, routes_before), (assignment, routes_after)):
            source = group.result[variant[group.producer]]
            targets = {use.port[variant[use.node]] for use in group.uses} - {source}
            route_counts.update(fact_by_pair.get((source, target), "unpriced") for target in targets)
        if old != new:
            changes.append(dict(value=raw["value"], block=raw["block"], old=old, new=new))
    interval = [ZERO, ZERO]
    for block, value in block_deltas.items():
        low, high = execution[block]
        if high:
            span = sorted((value * Decimal(low) / high, value))
            interval[0] += span[0]
            interval[1] += span[1]
    return dict(unary=unary, base_unary=base_unary, materializations=after,
                base_materializations=before, route_groups=routes_after, base_route_groups=routes_before,
                ceiling_block_deltas={k: v for k, v in block_deltas.items() if v}, delta_interval=interval,
                changed_group_prices=changes)


def run_arm(native, arm, execution, pricing, factors, exact, cut, out):
    domains, paths, links, minima = propagate(native, ARMS[arm])
    problem, group_rows, unknown = make_problem(native, domains, {b: hi for b, (_, hi) in execution.items()},
                                                pricing, factors)
    base = {node: next(iter(cost)) for node, cost in problem.unary.items()}
    best, assignment, stats = exact.solve(problem)
    trial = {node: choice for node, choice in assignment.items() if choice != base[node]}
    baseline = problem.score(base)
    assert best == problem.score(assignment) and best - baseline == problem.delta(base, trial)
    components = describe_score(native, problem, group_rows, assignment, base, execution)
    chosen = trial if components["delta_interval"][1] < 0 else {}
    # Conditional cut oracle for the two labels found by the unrestricted DP.
    restricted = {node: [choices[0], trial[node]] if node in trial else [choices[0]]
                  for node, choices in domains.items()}
    binary, _, _ = make_problem(native, restricted, {b: hi for b, (_, hi) in execution.items()}, pricing, factors)
    try:
        cut_score, cut_assignment, edges = cut.solve_cut(binary)
        assert cut_score == best
        binary_receipt = dict(score=cut_score, edges=edges, selected_changed_nodes=sum(
            choice != base[node] for node, choice in cut_assignment.items()))
    except ValueError as error:
        binary_receipt = dict(unavailable=str(error))
    summary = dict(arm=arm, base_score=baseline, best_score=best, delta=best-baseline,
                   input_operators=len(native["ops"]), factors=len(problem.groups),
                   node_status=Counter(item["status"] for item in native["ops"].values()),
                   domains=Counter(map(len, domains.values())), optimum_changes=len(trial),
                   selected_changes=len(chosen), solver=stats, binary_optimum_oracle=binary_receipt,
                   invariant_unpriced=unknown, **components)
    write(out / f"{arm}.problem.json", serialized(problem))
    write(out / f"{arm}.plan.json", chosen)
    write(out / f"{arm}.receipt.json", summary)
    write(out / f"{arm}.provenance.json", dict(domains=domains, local_minima=minima, links=links,
          paths=paths, exact_witness=assignment,
          selected_paths={node: path_from(node, choice, paths, links) for node, choice in chosen.items()}))
    return summary, domains, chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ports", type=Path)
    parser.add_argument("early", type=Path)
    parser.add_argument("context", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pricing-dir", required=True, type=Path)
    parser.add_argument("--native-panel", required=True, type=Path)
    parser.add_argument("--solver-dir", required=True, type=Path)
    parser.add_argument("--exact-solver", required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    price_book = args.pricing_dir / "price_candidates.py"
    native_prices = args.native_panel / "panel.py"
    factors_file = args.solver_dir / "materialization_dp.py"
    cut_file = args.solver_dir / "binary_exchange_cut.py"
    counts = load_module(price_book, "price_candidates").counts
    pricing = load_module(native_prices, "native_prices").conversion_price
    factors = load_module(factors_file, "materialization_dp")
    exact = load_module(args.exact_solver, "eliminate")
    cut = load_module(cut_file, "binary_exchange_cut")
    native = read(args.ports)
    execution = counts(native, "case-39-topk/0", args.early.read_text(), {}, read(args.context))
    evidence = {}
    domains = {}
    chosen = {}
    for arm in ARMS:
        evidence[arm], domains[arm], chosen[arm] = run_arm(native, arm, execution, pricing, factors, exact, cut, out)
    reverse_only = {node: layout for node, layout in chosen["both"].items()
                    if layout not in domains["forward"][node]}
    inputs = [args.ports, args.early, args.context, Path(__file__), price_book,
              native_prices, factors_file, cut_file, args.exact_solver]
    decisions = [out / f"{arm}.{kind}.json" for arm in ARMS for kind in ("problem", "plan", "receipt", "provenance")]
    write(out / "freeze.json", dict(sha256={str(path.resolve()): digest(path) for path in inputs + decisions},
          execution=execution, arms=evidence, selected_requires_reverse=reverse_only))


if __name__ == "__main__":
    main()
