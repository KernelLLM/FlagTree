"""Test symbolic same-source visits and their closed deployment boundary."""

import pytest

paired = pytest.importorskip("triton.backends.hcu.layout_shared_loop_cost")


def node(kind, region_id, children=(), **attrs):
    return dict(kind=kind, region_id=region_id, children=list(children), **attrs)


def receipt(root, priced, *, required=None):
    return dict(proved=True, control_sha256="same-tree", region_tree=root, priced_region_ids=priced,
                operations=[dict(name="arith.addi", region_id=region) for region in (required or priced)])


def test_one_unknown_count_consumes_all_sibling_costs_and_known_iterations():
    inner = node("loop", "k", [node("sequence", "compute")], trip_count=4)
    outer = node("loop", "n", [node("sequence", "before", [inner])], trip_count=None)
    cert = receipt(node("root", "root", [outer]), ["root", "before", "compute"])
    work = {"root": (0., 0.), "before": (-1., -1.), "compute": (2., 3.)}
    result = paired.compare_same_control(cert, {"same-supply": work})
    assert result["admitted"]
    scenario = result["scenarios"]["same-supply"]
    assert scenario["minimum_delta_ns"] == 0 and scenario["positive_unbounded"]
    assert scenario["modeled_positive_path_delta_ns"] == 7


def test_mutually_exclusive_branch_and_negative_fixed_overhead_reject():
    arms = [node("sequence", "fast"), node("sequence", "slow")]
    branch = node("branch", "if", arms, taken_arm=None)
    unknown = node("loop", "n", [node("sequence", "body", [branch])], trip_count=None)
    cert = receipt(node("root", "root", [unknown]), ["root", "body", "fast", "slow"])
    delta = {"root": (0., 0.), "body": (0., 0.), "fast": (5., 6.), "slow": (-1., 1.)}
    result = paired.compare_same_control(cert, {"supply": delta})
    assert result["reason"] == "possible-regression-under-shared-visits"
    assert result["scenarios"]["supply"]["negative_unbounded"]

    branch["taken_arm"] = 0
    assert paired.compare_same_control(cert, {"supply": delta})["admitted"]
    delta["root"] = (-0.1, -0.1)
    result = paired.compare_same_control(cert, {"supply": delta})
    assert not result["admitted"] and result["scenarios"]["supply"]["minimum_delta_ns"] == -0.1


@pytest.mark.parametrize("bad", [False, True, 0.0, -1])
def test_no_implicit_integer_conversion_for_loop_bounds(bad):
    cert = receipt(node("root", "root", [node("loop", "n", [node("sequence", "body")], trip_count=bad)]),
                   ["root", "body"])
    result = paired.compare_same_control(cert, {"same": {"root": (0., 0.), "body": (1., 1.)}})
    assert result["reason"] == "invalid-known-loop-visits"


def test_nonempty_region_cannot_default_to_zero_and_empty_region_can():
    loop = node("loop", "n", [node("sequence", "body")], trip_count=None)
    root = node("root", "root", [loop])
    delta = {"body": (2., 2.)}
    cert = receipt(root, ["root", "body"])
    assert paired.compare_same_control(cert, {"same": delta})["reason"] == "normal-region-is-unpriced"
    cert = receipt(root, ["root", "body"], required=["body"])
    assert paired.compare_same_control(cert, {"same": delta})["admitted"]
    cert["proved"] = False
    assert not paired.compare_same_control(cert, {"same": delta})["admitted"]


def test_compare_every_service_scenario():
    loop = node("loop", "n", [node("sequence", "body")], trip_count=None)
    cert = receipt(node("root", "root", [loop]), ["root", "body"])
    same = {"root": (0., 0.), "body": (1., 1.)}
    mixed = same | {"body": (-1., 2.)}
    result = paired.compare_same_control(cert, {"nominal": same, "segment-upper": mixed})
    assert not result["admitted"]
    assert result["scenarios"]["segment-upper"]["negative_unbounded"]


def test_priced_phase_must_match_the_actual_normal_transport():
    old = [dict(operation=10, dependency_group=2, read=True, vector_bits=32,
                frequency={"control_region": "a"}, relative_mapping=[1, 2])]
    actual = [old[0] | dict(operation=12, dependency_group=3)]
    paired.bind_priced_phases({"operations": old}, {"operations": actual})
    for field, value in (("vector_bits", 16), ("relative_mapping", [2, 1]),
                         ("frequency", {"control_region": "b"}), ("dependency_group", 12)):
        with pytest.raises(ValueError, match="priced-transport-phases-differ-from-normal"):
            paired.bind_priced_phases({"operations": old}, {"operations": [actual[0] | {field: value}]})


def test_no_override_of_fully_priced_or_hard_resource_conflict():
    event = dict(num_warps=8, trial=6, materialized_input_sha256="frozen", comparable=False, blocked=False)
    frozen = dict(decisions=[event | dict(source="unified-resource-traffic-tie-issue", blocked=True,
                                         resource_rejections=["unpriced-dot-atomic-or-layout"])])
    candidate = event | dict(paired_control_cost=dict(admitted=True, control_sha256="tree",
        normal_cost_binding=dict(candidate_normal_sha256="candidate", reference_normal_sha256="reference")))
    matrix = dict(candidates=[candidate])
    result = paired.order_for_deployment(matrix, frozen, [event])
    assert result["admitted"][0]["normal_projection_sha256"] == "candidate"
    assert "conservative_speedup" not in result["admitted"][0]
    frozen["decisions"][0]["resource_rejections"].append("lost-issue-partitions")
    assert not paired.order_for_deployment(matrix, frozen, [event])["admitted"]
    assert not paired.order_for_deployment(matrix, frozen, [event | {"comparable": True}])["admitted"]
