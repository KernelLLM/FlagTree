"""Contracts for same-width ties, conditional averaging, and evidence precedence."""
from collections import Counter
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_wave_locality as local, layout_wave_visits as visits
from triton.backends.hcu.layout_wave_decision import resolve_wave


def node(op, *children, ty="i32", **attrs):
    return [op, ty, [list(e) for e in attrs.items()], list(children)]


def constant(n):
    return node("arith.constant", value=f"{n} : i64")


def pid(axis=0):
    return node("tt.get_program_id", axis=f"{axis} : i32")


def cmp(a, b, pred=0):
    return node("arith.cmpi", a, b, predicate=f"{pred} : i64", ty="i1")


def seq(region, *items):
    return dict(kind="sequence", region=region, children=list(items))


def branch(guards, expr, yes, no):
    guards.append(dict(kind="cf.cond_br", expressions=[expr], scalar_expression_available=True))
    return dict(kind="branch", count=None, guard=visits._hash(["native", [expr]]), children=[yes, no])


def context(grid, *args):
    return json.dumps(dict(schema="hcu-layout-execution-context-v1", grid=grid, arguments=list(args)))


def example():
    # 3/12 positions along y reach a dynamic test. The other dimensions multiply both arms.
    grid = [3, 12, 2]
    opaque = node("tt.load", isVolatile="false")
    guards = []
    loop = dict(kind="loop", count=3, children=[seq("body")])
    yes = seq("maybe", branch(guards, cmp(opaque, constant(0), 2), seq("exit"), seq("write", loop)))
    guard = cmp(node("arith.remsi", pid(1), constant(4)), ["argument", 1, "i32"])
    tree = seq("top", branch(guards, guard, yes, seq("skip")))
    raw = context(grid, dict(kind="integer", index=1, unsigned=False, bits=32, value=1))
    return tree, guards, grid, raw


def test_exact_then_bounded_unknown_branch(monkeypatch):
    tree, guards, grid, raw = example()
    groups = visits.distribution(tree, guards, raw, grid, 1_000_000)
    assert sum(groups.values()) == 72
    assert sorted((len(paths), n) for paths, n in groups.items()) == [(1, 54), (2, 18)]
    a = dict(top=7, maybe=3, skip=2, write=11, body=5, exit=0)
    b = dict(a, body=1)
    opt = SimpleNamespace(layout_execution_context=raw, layout_analytic_unified_task_budget=1_000_000)
    monkeypatch.setattr(visits, "_scenarios", lambda arm, *args: [("1/nominal/issue-ready", arm["prices"])])
    left = dict(tree=tree, cfg=guards, prices=a)
    proof = visits.paired_review(left, dict(left, prices=b), opt, grid, {})
    assert proof["uncertain_ctas"] == 18
    assert proof["uncertain_visits"] == {"body": [0, 54], "write": [0, 18], "exit": [0, 18]}
    assert proof["midpoint_visits"]["body"] == 27
    expected = (54 * 9 + 9 * 10 + 9 * 36) / (54 * 9 + 9 * 10 + 9 * 24)
    assert proof["nominal_floor"] == pytest.approx(expected)
    cost = proof["scenarios"]["1/nominal/issue-ready"]
    assert cost["reference_bounds"] == [(54 * 9 + 18 * p) / 72 for p in (10, 36)]
    assert cost["candidate_bounds"] == [(54 * 9 + 18 * p) / 72 for p in (10, 24)]
    # Positive average, but a more expensive exit. Do not compensate with a faster loop.
    with pytest.raises(ValueError, match="possible shared path"):
        visits.paired_cost(groups, a, dict(b, exit=1))
    with pytest.raises(ValueError):
        visits.paired_review(left, left, opt, grid, {})
    with pytest.raises(ValueError):
        visits.paired_review(left, dict(left, tree=seq("other")), opt, grid, {})


@pytest.mark.parametrize("scenario", ["volatile", "no-scalar", "incomplete", "deeper", "wrong-grid", "invalid-limit",
                                       "unbounded", "overflow", "divide-zero", "signed", "repeated-data", "large"])
def test_unavailable_counts_do_not_grant_admission(scenario):
    tree, guards, grid, raw = example()
    budget = 1_000_000
    if scenario == "wrong-grid":
        grid[1] += 1
    if scenario == "invalid-limit":
        budget = 5
    if scenario == "unbounded":
        tree = dict(kind="loop", count=None, children=[tree])
    if scenario == "repeated-data":
        tree = dict(kind="loop", count=2, children=[tree])
    if scenario == "no-scalar":
        guards[0]["scalar_expression_available"] = False
    if scenario == "incomplete":
        raw = context(grid)
    if scenario == "signed":
        raw = raw.replace("false", "true")
    if scenario == "large":
        grid[1] = 1_000_001
        raw = context(grid, dict(kind="integer", index=1, unsigned=False, bits=32, value=0))
    if scenario == "volatile":
        guards[0]["expressions"][0][-1][0][2][0][1] = "true"
    if scenario == "deeper":
        tree = branch(guards, guards[0]["expressions"][0], tree, seq("other"))
    if scenario in ("overflow", "divide-zero"):
        expr = (node("arith.addi", constant(2 ** 31 - 1), constant(1)) if scenario == "overflow"
                else node("arith.divsi", constant(1), constant(0)))
        tree = branch(guards, cmp(expr, constant(0)), tree, seq("other"))
    with pytest.raises((ValueError, KeyError)):
        visits.distribution(tree, guards, raw, grid, budget)


def test_boolean_and_scalar_range():
    var = node("tt.load", isVolatile="false", ty="i1")
    x = node("arith.divsi", node("arith.addi", pid(), constant(3)), constant(2))
    test = cmp(x, constant(2), 5)
    for op, expected in [("arith.andi", [0, None, None]), ("arith.ori", [None, 1, 1])]:
        axes = set()
        pred = visits._predicate(node(op, test, var, ty="i1"), [3, 1, 1], {}, axes)
        assert [pred([i, 0, 0]) for i in range(3)] == expected
        assert axes == {0}


@pytest.mark.parametrize("shape,order,axis", [([2, 4], [1, 0], 1), ([1, 64], [1, 1], 1),
                                                ([16, 4], [0, 1], 2), ([3, 32], [0, 1], 0)])
def test_reject_nonbinary_or_unknown_geometry(shape, order, axis):
    with pytest.raises(ValueError):
        local._steps(shape, order, axis)


def pair(tie):
    key = ("loop", "arith.addf" if tie else "arith.maxnumf", not tie)
    high = local._steps([16, 4], [0, 1], 1)
    low = local._steps([16, 4], [1, 0], 1)
    assert high == (16, 32) and low == (1, 2)
    x = dict(width=2, cfg=[], structured=[], memory=[("load", 1024)], stores="outputs", pressure=[18, 26],
             groups={key: [(high, 4)]}, moves=Counter(), tail=Counter(),
             regions={"loop": [1024, 4, 0, 50, 8]},
             physical={"loop": dict(valu_ns_cu=55, unclassified_scalar_wave_groups=1)})
    y = deepcopy(x)
    if tie:
        y.update(moves=Counter(exit=1), tail=Counter(exit=1))
    else:
        x["groups"][key].append((low, 4))
        x["moves"]["loop"] = 1
        y["regions"]["loop"][3:] = [35, 4]
    y["groups"] = {key: [(low, 4)]}
    return x, y


def test_same_work_shorter_lanes_and_nonrepeating_exit():
    a, b = pair(True)
    p = local.compare(a, b, True)
    assert p["distant"] == [8, 0] and p["extra_moves"] == 1 and p["repeated"] == 8
    with pytest.raises(ValueError):
        local.compare(a, dict(b, tail=Counter(other=1)), True)
    with pytest.raises(ValueError):
        local.compare(a, dict(b, moves=Counter(exit=8), tail=Counter(exit=8)), True)
    with pytest.raises(ValueError):
        local.compare(b, a, True)


@pytest.mark.parametrize("field,value", [("cfg", [0]), ("width", 4), ("structured", ["more"]), ("memory", []),
                                          ("stores", "other"), ("pressure", [18, 27]), ("groups", {}),
                                          ("moves", Counter(entry=1)), ("regions", {"loop": [1024, 4, 0, 48, 7]})])
def test_pareto_guard(field, value):
    a, b = pair(False)
    assert local.compare(a, b, False)["removed"] == 1
    with pytest.raises(ValueError):
        local.compare(a, b | {field: value}, False)


def test_do_not_credit_floating_sum_or_longer_shuffle():
    for kind, absolute in (("arith.addf", True), ("arith.maxnumf", False)):
        key = ("block", kind, absolute)
        with pytest.raises(ValueError):
            local._distances({key: [((1,), 1)] * 2}, {key: [((1,), 1)]}, False)
    with pytest.raises(ValueError):
        local._distances({("b",): [((8, 16), 6)]}, {("b",): [((8, 16), 4)]}, True)


def test_only_exact_post_risk_ties():
    first = dict(num_warps=2, trial=0, admitted=True, source="static", conservative_speedup=1.1,
                 scenario_speedups={"nominal": 1.1})
    peer = dict(first, trial=2)
    cases = [dict(peer, num_warps=4), dict(peer, blocked=True), dict(peer, trial=0), dict(peer, source="x"),
             dict(peer, conservative_speedup=1.1001), dict(peer, scenario_speedups={}), dict(peer, admitted=False)]
    assert local._peers([first, *cases, peer]) == [peer]
    assert not local._peers([dict(first, scenario_speedups={}), *cases, peer])


def test_same_width_defer_to_retry_and_reserve():
    opt = SimpleNamespace(num_warps=2)
    arm = dict(num_warps=2, trial=1, blocked=False, admitted=False, comparable=False, rejection="missing-reference-cost")
    retry = dict(arm, num_warps=1, trial=0, source="unified-event-calendar", conservative_speedup=1.07,
                 comparable=True, rejection="candidate-advantage-below-minimum")
    pool = dict(reference=[2, 0], admitted=[], decisions=[arm, dict(arm, blocked=True), dict(arm, num_warps=4)])
    report = dict(unified_cost=pool, initial_num_warps=2)
    assert local._unpriced(pool, report, opt) == [arm]
    for updates in (dict(backend_attempts=[{}]), dict(wave_risk=dict(removed=[[2, 0]])),
                    dict(unified_cost=dict(pool, decisions=[retry]))):
        assert not local._unpriced(pool, report | updates, opt)
    assert not local._unpriced(dict(pool, admitted=[arm]), report, opt)
    assert not local._unpriced(dict(pool, decisions=[dict(arm, resource_rejections=["risk"])]), report, opt)


def test_queue_remains_verifiable_and_backend_failure_tries_prior(monkeypatch):
    first = dict(num_warps=1, trial=0, admitted=True, source="static", conservative_speedup=1.14,
                 scenario_speedups={"nominal": 1.14})
    peer = dict(first, trial=2)
    last = dict(first, num_warps=2, trial=1)
    q = [first, last, peer]
    binding = dict(normal_sha256="frozen", normal_with_abi_sha256="abi")
    report = {"wave_locality": {"candidate": binding}}
    monkeypatch.setattr(local, "choose", lambda *a, **k: peer)
    order = local.reorder(q, report, None, None, None, None, None)
    assert order[0]["locality_binding"] == binding and order[1:] == [first, last]
    assert q == [first, last, peer] and "normal_projection_sha256" not in peer
    seen = []

    def attempt(item):
        seen.append((item.key, item.normal_sha))
        return None if len(seen) == 1 else "success"

    assert resolve_wave(order, None, None, attempt) == ("success", None)
    assert seen == [((1, 2), "frozen"), ((1, 0), None)]


def test_branch_flag_and_cache(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    from triton.runtime._layout_model_context import bind_context
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    active = backend.bind_layout_num_warps(opts)
    assert active["layout_analytic_lane_locality"] and active["layout_analytic_width_issue"]
    assert active["layout_analytic_width_nonmatrix"] and active["layout_analytic_wave_risk"] == "reserve-service"
    assert not backend.bind_layout_num_warps(dict(opts, layout_analytic_width_issue=False))["layout_analytic_lane_locality"]
    enabled = backend.parse_options(dict(opts))
    disabled = backend.parse_options(dict(opts, layout_analytic_lane_locality=False))
    assert not disabled.layout_analytic_lane_locality and enabled.hash() != disabled.hash()
    assert not backend.parse_options({}).layout_analytic_lane_locality
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_lane_locality=1))
