"""Exercise exact, bounded, unbounded and incomparable ordering contracts."""

import pytest

from triton.backends.hcu.layout_default_source_cost import _heavy_loop_quote, freeze_source_order
from triton.backends.hcu.layout_heavy_load_order import (
    Affine, Visits, affine_visit_prices, certified_crossing, only_dynamic_axis, order_evidence, source_visit_domain,
)


def literal(value):
    return ["arith.constant", "i32", [["value", f"{value} : i32"]], []]


def signed(kind, *children):
    return [kind, "i32", [], list(children)]


def test_bound_from_sparse_data_and_signed_static_cap():
    runtime = signed("tt.load")
    ctx = dict(arguments=[dict(index=3, kind="integer", value=64)], grid=[8, 1, 1])
    cap = signed("arith.minsi", runtime, ["argument", 3, "i32"])
    assert source_visit_domain([literal(0), cap, literal(2)], ctx) == Visits(0, 32)
    assert source_visit_domain([literal(0), runtime, literal(1)], ctx) == Visits(0, None)
    assert source_visit_domain([literal(0), runtime, literal(2)], ctx) is None
    assert source_visit_domain([literal(0), literal(20), literal(4)], ctx) == Visits(5, 5)
    overflow = signed("arith.addi", literal((1 << 31) - 1), literal(1))
    assert source_visit_domain([literal(0), overflow, literal(2)], ctx) is None


def test_bound_propagates_grid_and_never_treats_hardware_scenarios_as_counts():
    axis = ["tt.get_program_id", "i32", [["axis", "0 : i32"]], []]
    grid = ["tt.get_num_programs", "i32", [["axis", "0 : i32"]], []]
    ctx = dict(arguments=[], grid=[8, 1, 1])
    assert source_visit_domain([axis, grid, literal(1)], ctx) == Visits(1, 8)
    reference = {"issue": Affine(10, 2), "serial": Affine(20, 6)}
    candidate = {"issue": Affine(25, 1), "serial": Affine(0, 4)}
    bounded = order_evidence(Visits(1, 8), reference, candidate, "same-fixed-default")
    assert bounded["worst_time_ratio"] == 33 / 26
    steady = order_evidence(Visits(1, None), reference, candidate, "same-fixed-default")
    assert steady["worst_time_ratio"] == 4 / 6
    assert order_evidence(Visits(8, 8), reference, candidate, "same-fixed-default") is None
    assert order_evidence(Visits(1, 8), reference, {"issue": candidate["issue"]}, "same-fixed-default") is None
    alt = order_evidence(Visits(1, 8), reference, reference, "same-fixed-default")
    assert alt["basis_sha256"] == bounded["basis_sha256"]
    renamed = order_evidence(Visits(1, 8), reference, reference, "different-fixed-default")
    assert renamed["basis_sha256"] != bounded["basis_sha256"]


def tree(trips=()):
    def loop(name, count, children):
        return dict(kind="loop", region_id=name, trip_count=count,
                    children=[dict(kind="sequence", region_id=name + "/work", children=children)])

    dynamic = loop("runtime", None, [loop("fixed", 3, [])])
    return dict(kind="root", region_id="base", children=[dynamic, *trips])


def test_affine_work_and_rejection_of_other_independent_visits():
    proof = tree()
    work = {"base": (2, 3), "runtime/work": (10, 11), "fixed/work": (2, 4)}
    assert affine_visit_prices(proof, work, "runtime", 0) == Affine(2, 16)
    assert affine_visit_prices(proof, work, "runtime", 1) == Affine(3, 23)
    assert only_dynamic_axis(tree([tree()["children"][0]])) is None
    branch = dict(kind="branch", region_id="predicate", taken_arm=None, children=[])
    with pytest.raises(ValueError, match="unresolved branch"):
        only_dynamic_axis(tree([branch]))
    proof["children"][0]["children"][0]["children"] = [tree()["children"][0]]
    with pytest.raises(ValueError, match="nested"):
        only_dynamic_axis(proof)


def test_crossing_must_be_provable_at_both_integer_sides():
    slow_start = (Affine(13, 1), Affine(14, 1))
    fast_start = (Affine(2, 3), Affine(3, 3))
    assert certified_crossing(Visits(0, 10), slow_start, fast_start) == dict(
        low_workload_winner="right", low_workload_through=4, high_workload_from=7)
    assert certified_crossing(Visits(0, 6), slow_start, fast_start) is None
    same_slope = order_evidence(Visits(1, None), {"m": Affine(10, 2)}, {"m": Affine(90, 2)}, "scope")
    assert same_slope["worst_time_ratio"] == 1
    assert same_slope["startup_ratio_correction"] == 40


def test_asymptotic_startup_tie_agrees_with_large_finite_work():
    default = {"issue": Affine(30, 8), "serial": Affine(60, 10)}
    early = {"issue": Affine(18, 4), "serial": Affine(32, 5)}
    late = {"issue": Affine(26, 4), "serial": Affine(33, 5)}
    order = lambda upper, candidate: order_evidence(Visits(1, upper), default, candidate, "scope")
    a, b = order(None, early), order(None, late)
    assert a["worst_time_ratio"] == b["worst_time_ratio"] == .5
    assert a["startup_ratio_correction"] < b["startup_ratio_correction"]
    assert order(1_000_000, early)["worst_time_ratio"] < order(1_000_000, late)["worst_time_ratio"]


def test_unpriced_work_is_not_zero(monkeypatch):
    source = dict(source_tree=tree(), dynamic_visit_domains={"loop": Visits(0, 16)})
    mapping = dict(private_attachments={}, signed_loops=True, nonempty_regions=["unpaid"],
                   shared_controls=[dict(source="loop", kind="loop", count=None)])
    arm = dict(balanced_ctas_per_cu=1)
    profile = dict(caps={"max_ctas_per_cu": 32})
    monkeypatch.setattr("triton.backends.hcu.layout_default_source_cost._supported_spill_modes",
                        lambda *_: ("none",))
    monkeypatch.setattr("triton.backends.hcu.layout_default_source_cost._regional_prices",
                        lambda *_: {})
    assert _heavy_loop_quote(arm, arm, [mapping, mapping], source, profile) is None


def test_mixed_evidence_does_not_reshuffle_legacy_or_other_shadow_domains():
    rows = [
        dict(num_warps=4, trial=trial, admitted=True, normal_sha256=f"normal-{trial}",
             reference_normal_sha256=default, control_sha256="scope",
             **({"heavy_loop_order": dict(basis_sha256=domain, worst_time_ratio=rank)} if domain else {}))
        for trial, default, domain, rank in [(0, "off", "shared", .9), (1, "off", None, 0.),
                                             (2, "off", "shared", .3), (3, "off", "other", .1),
                                             (4, "foreign", "shared", .005)]]
    events = [dict(num_warps=row["num_warps"], trial=row["trial"], materialized_input_sha256=str(row["trial"]),
                   comparable=False, blocked=False) for row in rows]
    outputs = []
    for candidates in ([rows[0], rows[2]], rows):
        evidence = dict(candidates=candidates, reference=dict(normal_sha256="off"))
        result = freeze_source_order(evidence, {"decisions": events}, events)
        assert [row["trial"] for row in result["admitted"]] == [row["trial"] for row in candidates]
        ordering = result["heavy_loop_shadow"]["groups"]
        outputs.append(next(group["order"] for group in ordering if group["basis_sha256"] == "shared"))
    assert outputs[0] == outputs[1] == [
        dict(key=(4, 2), worst_time_ratio=.3, startup_ratio_correction=0.),
        dict(key=(4, 0), worst_time_ratio=.9, startup_ratio_correction=0.),
    ]
