"""Exercise common-control path receipts without changing their admission."""

import pytest

from triton.backends.hcu.layout_path_cost_breakdown import path_cost_breakdown, shadow_summary


def node(kind, name, *children, **attrs):
    return dict(kind=kind, region_id=name, children=list(children), **attrs)


def focus(trips=3, active=None):
    repeat = node("loop", "loop", node("sequence", "body"), trip_count=trips)
    remainder = node("branch", "tail-test", node("sequence", "tail"), node("sequence", "no-tail"), taken_arm=0)
    branch = node("branch", "entry", node("sequence", "return"),
                  node("sequence", "active", repeat, remainder), taken_arm=active)
    tree = node("root", "entry-base", branch)
    tokens = ["entry-base", "return", "active", "body", "tail", "no-tail"]
    return dict(proved=True, control_sha256="source", region_tree=tree, priced_region_ids=tokens)


def scenarios(certificate, reference, candidate):
    signed = {}
    for name in certificate["priced_region_ids"]:
        lo, hi = reference.get(name, (0, 0))
        new_low, new_high = candidate.get(name, (0, 0))
        signed[name] = lo - new_high, hi - new_low
    return {"common": signed}, {"common": (reference, candidate)}


def test_exact_partition_of_active_tail_and_early_return():
    proof = focus()
    reference = {"entry-base": (5, 5), "return": (1, 1), "active": (7, 7), "body": (2, 2), "tail": (4, 4)}
    candidate = {"entry-base": (6, 6), "return": (2, 2), "active": (4, 4), "body": (1, 1), "tail": (3, 3)}
    signed, absolute = scenarios(proof, reference, candidate)
    result = path_cost_breakdown(proof, signed, absolute,
                                 entry_arms={0: "entry-return-cta", 1: "matrix-active-cta"})
    assert result["control"] == proof["region_tree"]
    assert [row["phase"] for row in result["regions"]] == [
        "fixed", "early_return", "fixed", "loop_body", "tail", "tail"]
    assert result["regions"][2]["fixed_region_spans_control"]
    group, = result["quote_groups"]
    assert group["paths"]["whole"]["total_ns"] == dict(
        reference=[6, 22], candidate=[8, 16], reference_minus_candidate=[-2, 6])
    active = group["paths"]["matrix-active-cta"]
    assert sum(term["reference"][0] for term in active["phases_ns"].values()) == active["total_ns"]["reference"][0]
    assert active["phases_ns"]["loop_body"]["reference"] == [6, 6]
    assert active["phases_ns"]["tail"]["reference"] == [4, 4]
    early = group["paths"]["entry-return-cta"]
    assert early["total_ns"]["reference_minus_candidate"] == [-2, -2]
    assert early["phases_ns"]["early_return"]["reference"] == [1, 1]


def test_unresolved_count_and_untaken_branch_remain_in_control():
    proof = focus(trips=None, active=1)
    signed, absolute = scenarios(proof, {"body": (1, 2), "return": (90, 100)}, {"body": (4, 5)})
    receipt = path_cost_breakdown(proof, signed, absolute)
    group, = receipt["quote_groups"]
    totals = group["paths"]["whole"]["total_ns"]
    assert totals == dict(reference=[0, None], candidate=[0, None], reference_minus_candidate=[None, 0])
    assert receipt["control"]["children"][0]["children"][1]["children"][0]["trip_count"] is None


def test_two_loops_keep_distinct_counts_and_charge_one_workset_per_region():
    proof = focus()
    whole = proof["region_tree"]
    whole["children"].append(node("loop", "second", node("sequence", "second-work"), trip_count=4))
    proof["priced_region_ids"].append("second-work")
    signed, absolute = scenarios(proof, {"body": (2, 2), "second-work": (3, 3)}, {"second-work": (2, 2)})
    result = path_cost_breakdown(proof, signed, absolute)
    assert {(row["region"], row["loops"]) for row in result["regions"] if row["loops"]} == {
        ("body", ("loop",)), ("second-work", ("second",))}
    assert result["quote_groups"][0]["paths"]["whole"]["total_ns"]["candidate"] == [8, 8]


def test_alias_cost_changes_cannot_be_hidden_in_decomposition():
    proof = focus()
    signed, absolute = scenarios(proof, {"body": (1, 1)}, {})
    signed["common"]["body"] = (0, 1)
    with pytest.raises(ValueError, match="authoritative-price"):
        path_cost_breakdown(proof, signed, absolute)
    proof["region_tree"]["children"][0]["children"][0]["region_id"] = "active"
    with pytest.raises(ValueError, match="repeated-path"):
        path_cost_breakdown(proof, signed, absolute)


def test_candidate_missing_quote_counts_without_adding_order_evidence():
    report = dict(candidates=[{}, {"path_cost_breakdown": {"available": False}},
                              {"path_cost_breakdown": {"available": True, "entry_arms": {}}}])
    info = shadow_summary(report)
    assert info["priced"] == 1 and info["missing"] == 2 and info["with_entry_split"] == 0
