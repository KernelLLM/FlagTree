"""P1.11. Static reachability uses only frozen launch inputs."""
from itertools import product

import pytest

from triton.backends.hcu.layout_opt.analysis import wave_visits as visits
from triton.backends.hcu.layout_opt.analysis.guard_bounds import known_condition, loop_domain
from triton.backends.hcu.layout_opt.analysis.source_visits import _tree
from triton.backends.hcu.layout_opt.core.cost import DIRECTION_ADMISSION
from triton.backends.hcu.layout_opt.core.path_comparison import compare_paths
from triton.backends.hcu.layout_opt.models.control.shared_loop_cost import compare_same_control


GRID = [7, 1, 1]


def expr(name, *children, ty="i32", **attrs):
    return [name, ty, list(attrs.items()), list(children)]


def const(n):
    return expr("arith.constant", value=f"{n} : i32")


def cmp(a, b, op=4):
    return expr("arith.cmpi", a, b, predicate=f"{op} : i64", ty="i1")


def load():
    return expr("tt.load", isVolatile="false")


def test_nonempty_requires_a_bound_on_the_loaded_value():
    limit = expr("arith.minsi", load(), const(64))
    positive = expr("arith.maxsi", limit, const(1))
    assert known_condition(cmp(limit, const(0)), GRID, {}) is None
    assert known_condition(cmp(positive, const(0)), GRID, {}) == 1
    visits_bound = loop_domain([const(0), positive, const(4)], GRID, {})
    assert (visits_bound.minimum, visits_bound.maximum) == (1, 16)
    assert loop_domain([const(0), load(), const(1)], GRID, {}) is None
    assert known_condition(cmp(load(), load(), 0), GRID, {}) is None
    for bound in [expr("tt.load", isVolatile="true"), expr("arith.addi", load(), const(1))]:
        assert known_condition(cmp(expr("arith.maxsi", bound, const(1)), const(0)), GRID, {}) is None


def test_scalar_guard_uses_exact_pid_and_a_single_context():
    before = expr("arith.maxsi", load(), expr("tt.get_program_id", axis="0 : i32"))
    guard = cmp(before, const(0))
    assert known_condition(guard, GRID, {}) is None
    axes = set()
    pred = visits._predicate(guard, GRID, {}, axes)
    assert axes == {0}
    assert [pred([x, 0, 0]) for x in range(7)] == [None] + [1] * 6
    arg = ["argument", 0, "i32"]
    test = cmp(expr("arith.maxsi", arg, load()), const(0))
    launch = dict(index=0, value=1, kind="integer", bits=32, unsigned=False)
    assert known_condition(test, GRID, {0: launch}) == 1
    for wrong in (dict(bits=64), dict(unsigned=True), dict(value=True), dict(kind="pointer")):
        assert known_condition(test, GRID, {0: launch | wrong}) is None


@pytest.mark.parametrize("op", range(6))
def test_range_facts_never_exclude_a_possible_arm(op):
    values = [-2**31, -1, 0, 1, 2, 10, 2**31-1]
    for lo, hi in product((-1, 0, 1), (0, 1, 2)):
        control = cmp(expr("arith.minsi", const(hi), expr("arith.maxsi", load(), const(lo))), const(0), op)
        known = known_condition(control, GRID, {})
        if known is not None:
            for slot in values:
                x = min(hi, max(slot, lo))
                assert known == (x == 0, x != 0, x < 0, x <= 0, x > 0, x >= 0)[op]


def test_dynamic_zero_path_keeps_default_and_proves_strict_only_with_context():
    cfg = dict(path="entry", children=[dict(kind="branch", count=None, guard="cond", key="branch",
                    children=[dict(path="yes", children=[]), dict(path="no", children=[])])])
    prices = {"endpoint": {"source/yes": (2., 2.), "source/no": (0., 0.)}}
    for guards, lower, can_skip in (({}, 0., True), ({"cond": 1}, 2., False), ({"cond": 0}, 0., True)):
        tree = _tree(cfg, "source", root=True, guards=guards)
        cert = dict(region_tree=tree, operations=[], proved=True, control_sha256="b",
                    priced_region_ids=["source/entry", "source/yes", "source/no"])
        point = compare_same_control(cert, prices, require_unknown=False)["scenarios"]["endpoint"]
        assert point["minimum_delta_ns"] == lower
        assert point["change_may_be_skipped"] is can_skip
        assert cfg["children"][0]["count"] is None


def test_improving_ctas_are_recomputed_from_joint_paths_not_assumed_active():
    groups = {((("a", 1),), (("b", 1),)): 5, ((("b", 1),),): 320}
    point = visits.paired_cost(groups, dict(a=30, b=6), dict(a=19, b=6))
    identities = {k: dict(normal_sha256=k, normal_with_abi_sha256=k+"1") for k in ("reference", "candidate")}
    proof = dict(grid=325, uncertain_ctas=5, scenarios={"test": point},
                 expected_scenarios=["test"], paired_identity=identities)
    result = compare_paths(proof, identities, admission=DIRECTION_ADMISSION)
    assert result.improving_ctas == (0, 5)
    assert result.direction == "non-regressing" and not result.qualifies
    point["improving_ctas"] = [1, 5]
    assert not compare_paths(proof, identities, admission=DIRECTION_ADMISSION).comparable
