"""Native lane shifts and compares reuse matching operations, never a size-specific row."""

import pytest

from test_hcu_layout_semantic_services import native, run, quote, tasks, MODE


def graph(op, waves=1, groups=1, splat=False):
    count = 64 * waves * groups
    lane = f"tensor<{count}xi16, #blocked>"
    index = f"tensor<{count}xi32, #blocked>"
    setup = (f"%v = tt.splat %a0 : i16 -> {lane}" if splat else
             f"%r = tt.make_range {{start=0 : i32, end={count} : i32}} : {index}\n"
             f"%v = arith.trunci %r : {index} to {lane}")
    return f"""{setup}
    %b = arith.constant dense<7> : {lane}
    %answer = arith.{op} %v, %b : {lane}
    """


def calibrate(profile):
    profile["layout_opt_policy"] = "unified-v1"
    table = profile["semantic_services"]
    # Only for the independent input producer in this fixture.
    table["arith.trunci|tensor:i32->tensor:i16"] = dict(
        table["arith.andi|tensor:i32,tensor:i32->tensor:i32"], source="fixture: input lanes only")


def key(op):
    opcode = op.split()[0]
    target = "i1" if opcode == "cmpi" else "i32"
    return f"arith.{opcode}|tensor:i32,tensor:i32->tensor:{target}"


@pytest.mark.parametrize("waves,groups", [(1, 1), (2, 2), (8, 4), (16, 1)])
@pytest.mark.parametrize("op,family", [
    ("shrui", "word-logical-right-shift"), ("shrsi", "word-arithmetic-right-shift"),
    ("cmpi slt,", "compare-i16"), ("cmpi uge,", "compare-i16"), ("cmpi eq,", "compare-i16"),
])
def test_unpacked_lane_service_counts_one_group_at_a_time(run, waves, groups, op, family):
    from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog

    raw, profile = run(graph(op, waves, groups), mode=MODE, edit=calibrate, waves=waves)
    term = quote(raw)
    assert term["anchor_keys"] == [key(op)]
    assert term["register_work"]["family"] == family
    assert term["register_work"]["bits"] == 16 and term["issue_factor"] == term["latency_factor"] == 1
    cost = ServiceCatalog(profile).local_price(term["key"], term)
    assert cost.latency_ns == profile["semantic_services"][key(op)]["latency_ns"]
    demand = sum(s["duration_ns"] for t in tasks(raw, "arith." + op.split()[0]) for s in t["services"])
    assert demand == pytest.approx(waves * groups * cost.demands[0].interval_ns)


@pytest.mark.parametrize("op", ["shrui", "shrsi", "cmpi ne,"])
def test_unbound_shift_or_compare_does_not_borrow_another_price(run, op):
    def missing(profile):
        calibrate(profile)
        profile["semantic_services"].pop(key(op))
    for body, types, edit in ((graph(op), (), missing), (graph(op, splat=True), ("i16",), calibrate)):
        raw, _ = run(body, types, mode=MODE, edit=edit)
        assert not raw["score_available"]
        assert "arith." + op.split()[0] in raw["failure"]


def test_direct_halfword_price_has_priority(run):
    def exact(profile):
        calibrate(profile)
        table = profile["semantic_services"]
        table["arith.shrui|tensor:i16,tensor:i16->tensor:i16"] = dict(
            table[key("shrui")], latency_ns=29., source="fixture: exact price")
    raw, _ = run(graph("shrui"), mode=MODE, edit=exact)
    assert raw["score_available"] and "semantic_local_pricing" not in raw
    assert tasks(raw, "arith.shrui")[0]["latency_ns"] == 29.
