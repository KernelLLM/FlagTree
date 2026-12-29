"""End-to-end native port search and writeback on a masked copy."""
import json
import math
import os
import re
import subprocess

import pytest

from triton.backends.hcu.layout_wave_probe import packaged_probe


SOURCE = """#b = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [2, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32} {
  tt.func public @copy2d(%p: !tt.ptr<f32>, %q: !tt.ptr<f32>) {
    %src = tt.splat %p : !tt.ptr<f32> -> tensor<16x128x!tt.ptr<f32>, #b>
    %dst = tt.splat %q : !tt.ptr<f32> -> tensor<16x128x!tt.ptr<f32>, #b>
    %mask = arith.constant dense<true> : tensor<16x128xi1, #b>
    %other = arith.constant dense<0.0> : tensor<16x128xf32, #b>
    %v = tt.load %src, %mask, %other : tensor<16x128x!tt.ptr<f32>, #b>
    tt.store %dst, %v, %mask : tensor<16x128x!tt.ptr<f32>, #b>
    tt.return
  }
}
"""


def geometry(label):
    return tuple(tuple(int(i) for i in v.split(",")) for v in re.findall(r"\[([0-9, ]+)\]", label))


@pytest.mark.parametrize("width", [1, 4])
def test_memory_layout_catalogue_and_writeback(tmp_path, width):
    probe = packaged_probe()
    source = tmp_path / "source.ttgir"
    source.write_text(SOURCE.replace("[4, 1]", f"[{width}, 1]").replace('num-warps" = 4', f'num-warps" = {width}'))
    env = dict(os.environ, LAYOUT_MIXED_RANK_TWO_CAP="0", LAYOUT_BUDGET_CATALOGUE="1")
    raw = subprocess.check_output([probe, source, "--port-domains"], env=env)
    ops = json.loads(raw)["ops"]
    plan, domains = {}, {}
    for key, op in ops.items():
        ordinary = op["original"]
        if op["op"] not in ("tt.load", "tt.store"):
            assert len(op["legal"]) == 2
            domains[key] = [ordinary]
            continue
        assert op["status"] == "priced-rank-two"
        assert len(op["legal"]) == 2 * 16 * 7 * width.bit_length()
        assert set(op["legal"]) == set(op["unary"]) == set(op["unary_facts"])
        for label in op["legal"]:
            spt, tpw, wpc, order = geometry(label)
            assert math.prod(tpw) == 64 and math.prod(wpc) == width
            assert sorted(order) == [0, 1]
            assert math.isfinite(op["unary"][label]) and op["unary"][label] > 0
            if "wave_address_packet_equivalence" in op["unary_facts"][label]:
                assert geometry(ordinary)[:3] == (spt, tpw, wpc)
            if (spt, tpw, wpc, order) == ((2, 4), (4, 16), (1, width), (0, 1)):
                plan[key] = label
        domains[key] = [ordinary, plan[key]]
    assert len(plan) == 2
    selection, allowed = tmp_path / "plan.json", tmp_path / "domains.json"
    selection.write_text(json.dumps(plan))
    allowed.write_text(json.dumps(domains))
    env.pop("LAYOUT_BUDGET_CATALOGUE")
    env["LAYOUT_BUDGET_DOMAINS"] = str(allowed)
    result = subprocess.check_output([probe, source, selection], env=env, text=True)
    assert result.count("tt.load ") == result.count("tt.store ") == 1
    assert f'"ttg.num-warps" = {width}' in result
    assert next(iter(plan.values())) in result


def test_structural_demand_chain_and_writeback(tmp_path):
    from triton.backends.hcu.wave_generator import budgeted_search as search

    # Keep the ordinary data path but give its load an address chain with
    # a rank-one slice. The mask is shared by two competing requesters.
    program = SOURCE.replace("    %v = tt.load %src,", """    %idx = tt.make_range {end = 128 : i32, start = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #b}>>
    %wide = tt.expand_dims %idx {axis = 0 : i32} : tensor<128xi32, #ttg.slice<{dim = 0, parent = #b}>> -> tensor<1x128xi32, #b>
    %col = tt.broadcast %wide : tensor<1x128xi32, #b> -> tensor<16x128xi32, #b>
    %ptr = tt.addptr %src, %col : tensor<16x128x!tt.ptr<f32>, #b>, tensor<16x128xi32, #b>
    %dead = arith.constant dense<2.0> : tensor<16x128xf32, #b>
    %v = tt.load %ptr,""")
    probe = packaged_probe()
    src = tmp_path / "demand.ttgir"
    src.write_text(program)
    env = dict(os.environ, LAYOUT_MIXED_RANK_TWO_CAP="0", LAYOUT_BUDGET_CATALOGUE="1")
    graph = json.loads(subprocess.check_output([probe, src, "--port-domains"], env=env))
    ops = graph["ops"]
    load, = [n for n, op in ops.items() if op["op"] == "tt.load"]
    store, = [n for n, op in ops.items() if op["op"] == "tt.store"]
    leaf, = [n for n, op in ops.items() if op["op"] == "tt.make_range"]
    mask, = [g["producer"] for g in graph["groups"] if len(g["uses"]) == 2]
    dead, = set(ops) - {g["producer"] for g in graph["groups"]} - {store}
    targets = [label for label in ops[load]["legal"] if geometry(label)[:3] == ((2, 4), (4, 16), (1, 4))]
    assert len(targets) == 2
    audit = {n: dict(t0=op["original"], top=[], prices=op["unary"]) for n, op in ops.items()}
    audit[load]["top"], audit[store]["top"] = targets[:1], targets[::-1]
    reached = {n: {row["t0"], *row["top"]} for n, row in audit.items()}
    search.propagate_structural_demands(graph, audit, reached)
    assert set(audit[mask]["structural_demands"]) == set(targets)
    assert audit[leaf]["structural_demands"][targets[0]]["hops"] == 4
    assert targets[1] not in reached[leaf]
    assert "structural_demands" not in audit[dead]
    assert all(not row["prices"] and not row["top"] for n, row in audit.items() if n not in (load, store))
    selection, allowed = tmp_path / "plan.json", tmp_path / "domains.json"
    plan = {n: targets[0] for n in ops if n != dead}
    selection.write_text(json.dumps(plan))
    keep = {n: sorted(labels) for n, labels in reached.items()}
    allowed.write_text(json.dumps(keep))
    env.pop("LAYOUT_BUDGET_CATALOGUE")
    env["LAYOUT_BUDGET_DOMAINS"] = str(allowed)
    result = subprocess.check_output([probe, src, selection], env=env, text=True)
    assert "ttg.convert_layout" not in result and targets[0] in result
    assert "ttg.slice<{dim = 0," in result
    assert '"ttg.num-warps" = 4' in result

    # Retaining the leaf without a matching bridge must fail closed.
    bridge, = [n for n, op in ops.items() if op["op"] == "tt.broadcast"]
    allowed.write_text(json.dumps(keep | {bridge: [ops[bridge]["original"]]}))
    assert subprocess.run([probe, src, "--port-domains"], env=env).returncode == 7

    # A legal attribute elsewhere in the kernel is insufficient evidence.
    keep[dead].append(targets[0])
    allowed.write_text(json.dumps(keep))
    assert subprocess.run([probe, src, "--port-domains"], env=env).returncode == 7


def test_structural_demand_stops_at_priced_or_incompatible_ports():
    from triton.backends.hcu.wave_generator.budgeted_search import propagate_structural_demands

    ops = {n: dict(status="structural", legal=["t0"]) for n in ("a", "b", "c", "d", "e", "f")}
    for n in ("a", "c"):
        ops[n]["status"] = "priced-rank-two"
    audit = {n: dict(t0="t0", top=[], prices={}) for n in ops}
    audit["a"].update(top=["p"], prices={"t0": 1, "p": 2})
    audit["c"].update(prices={"t0": 2, "p": 3})
    graph = dict(ops=ops, groups=[
        dict(producer="a", uses=[dict(op="b", demand_edge=True), dict(op="e", demand_edge=False)]),
        dict(producer="b", uses=[dict(op="c", demand_edge=True)]),
        dict(producer="c", uses=[dict(op="d", demand_edge=True)]),
        dict(producer="b", uses=[dict(op="f", demand_edge=True)])])
    reached = {n: {"t0"} for n in ops}
    propagate_structural_demands(graph, audit, reached)
    assert "p" in reached["b"] and "p" in reached["f"]
    assert all("p" not in reached[n] for n in ("c", "d", "e"))


@pytest.mark.parametrize("status,prices,facts", [
    ("structural", {}, {}),
    ("priced-rank-two", {}, {}),
    ("priced-rank-two", {"p": 0}, {"p": {"layout_delta_only": True}}),
])
def test_structural_demand_requires_priced_origin(status, prices, facts):
    from triton.backends.hcu.wave_generator.budgeted_search import propagate_structural_demands

    ops = dict(src=dict(status=status, unary_facts=facts, legal=["p"]),
               dst=dict(status="structural", legal=["q"]))
    graph = dict(ops=ops, groups=[dict(producer="src", uses=[dict(op="dst", demand_edge=True)])])
    audit = dict(src=dict(t0="p", top=[], prices=prices), dst=dict(t0="q", top=[], prices={}))
    reached = dict(src={"p"}, dst={"q"})
    propagate_structural_demands(graph, audit, reached)
    assert reached["dst"] == {"q"}
