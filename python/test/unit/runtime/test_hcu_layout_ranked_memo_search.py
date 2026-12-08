from itertools import product
import random

import pytest


pytest.importorskip("triton.backends.hcu.wave_generator")
from triton.backends.hcu.wave_generator.memo_search import INF, SharedConversionFactor, TableFactor, solve, solve_ranked


def exhaustive(domains, factors, ordinary, constraints, classes):
    best = {}

    def signature(assignment):
        return tuple(labels[assignment[node]] for node, labels in classes.items())

    for labels in product(*domains.values()):
        assignment = dict(zip(domains, labels))
        key = signature(assignment)
        if key == signature(ordinary) or any(
                (value := rule.lower(assignment)) == INF or value > rule.limit for rule in constraints):
            continue
        value = sum(term.lower(assignment) for term in factors)
        if value.is_finite():
            best[key] = min(value, best.get(key, INF))
    return sorted(best.values())


@pytest.mark.parametrize("seed", range(20))
def test_shared_ranks_match_exhaustive_classes(seed):
    rng = random.Random(seed)
    domains = {"a": (0, 1, 2), "b": (0, 1, 2), "c": (0, 1, 2), "d": (0, 1), "fixed": (0,)}
    ordinary = dict.fromkeys(domains, 0)
    classes = {"a": {0: "default", 1: "one", 2: "one"}, "c": {i: i for i in range(3)}}
    factors = [
        TableFactor(scope, {row: rng.randrange(-4, 13)
                            for row in product(*(domains[node] for node in scope)) if rng.random() > .1})
        for scope in [("a", "b"), ("a", "c"), ("c", "d"), ("b", "fixed")]
    ]
    signatures = {i: i for i in range(3)}
    factors.append(SharedConversionFactor(
        "a", signatures, [("b", signatures), ("c", signatures)],
        {(a, b): rng.randrange(6) for a, b in product(range(3), repeat=2)}, count=2))
    rule = TableFactor(("b", "d"), {(0, 0): 0, (1, 0): 0, (2, 1): 0, (1, 1): 3})
    rule.limit = 1
    constraints = (rule,)
    expected = exhaustive(domains, factors, ordinary, constraints, classes)
    warm = [ordinary | {node: value} for node, labels in domains.items() for value in labels]

    def run(budget):
        return solve_ranked(domains, factors, ordinary, 6, warm_starts=warm,
                            signature_labels=classes, constraints=constraints, max_states=budget)

    rows = run(None)
    assert [row["score"] for row in rows if row["assignment"] is not None] == expected[:6]
    assert all(row["exact"] for row in rows)
    for budget in (0, 1, 4, 10):
        for i, row in enumerate(run(budget)):
            truth = expected[i] if i < len(expected) else INF
            assert row["lower_bound"] <= truth
            if row["exact"]:
                assert (INF if row["score"] is None else row["score"]) == truth
            if row["assignment"] is not None:
                assert all(rule.lower(row["assignment"]) <= rule.limit for rule in constraints)


def test_cutoff_retains_equal_bound_siblings():
    domains = {"a": (0, 1, 2), "b": (0, 1)}
    ordinary = {"a": 0, "b": 0}
    factors = [TableFactor(("a", "b"), {
        (0, 0): 0, (0, 1): 10, (1, 0): 0, (1, 1): 4, (2, 0): 0, (2, 1): 6})]
    rows = solve_ranked(domains, factors, ordinary, 4, max_states=1,
                        warm_starts=[{"a": 2, "b": 1}])
    assert rows[0]["lower_bound"] == 0
    assert rows[0]["exact"] is False
    assert rows[1]["assignment"] is None
    assert rows[1]["exact"] is False
    assert rows[1]["lower_bound"] == 0
    assert all(row["assignment"] != ordinary for row in rows)


def test_single_rank_solver_keeps_preferred_and_omitted_proofs():
    domains = {"a": (0, 1), "b": (0, 1), "fixed": (0,)}
    ordinary = dict.fromkeys(domains, 0)
    factors = [TableFactor(("a", "b", "fixed"), {
        (0, 0, 0): 6, (0, 1, 0): 2, (1, 0, 0): 0, (1, 1, 0): 1})]
    result = solve(domains, factors, ordinary, {"a": (0,), "b": (0, 1)})
    assert result["assignment"] == {"a": 1, "b": 0, "fixed": 0}
    assert result["stats"]["preferred_lower_bound"] == 2
    assert result["stats"]["omitted_lower_bound"] == 0
    assert result["exact"]


def test_state_capped_rank_search_accepts_graphs_deeper_than_the_call_stack():
    nodes = tuple(range(1100))
    domains = dict.fromkeys(nodes, (0, 1))
    ordinary = dict.fromkeys(nodes, 0)
    factors = [TableFactor((node,), {(0,): 0, (1,): 1}) for node in nodes]

    result, = solve_ranked(domains, factors, ordinary, 1, max_states=10_000)

    assert result["assignment"] == ordinary | {nodes[-1]: 1}
    assert result["score"] == result["lower_bound"] == 1
    assert result["exact"]
    assert len(nodes) <= result["stats"]["states"] <= 10_000
