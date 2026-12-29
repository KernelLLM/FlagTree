"""Shared invocation bounds must depend on SSA identity, never on a kernel name."""
from copy import deepcopy
from math import inf

import pytest

from triton.backends.hcu.layout_opt.analysis.source_visits import _couple_siblings, _tree
from triton.backends.hcu.layout_opt.models.control.shared_loop_cost import (
    _can_skip_changes, _tree_bounds, active_minimum, compare_same_control,
)


def controls(kind, inputs, prefix="scope"):
    nodes, seen = [], {}
    for i, raw in enumerate(inputs):
        child = dict(kind=kind, key=f"control-{i}", count=None, guard="same-expression",
                     children=[dict(path=f"{i}-{arm}", children=[])
                               for arm in range(1 if kind == "loop" else 2)])
        _couple_siblings(seen, raw, child)
        nodes.append(child)
    return _tree(dict(path="entry", children=nodes), prefix, root=True)


@pytest.mark.parametrize("prefix", ["left", "namespace/renamed"])
def test_same_choice_cancels_only_compatible_arms(prefix):
    tree = controls("branch", [(17,), (17,)], prefix)
    costs = {f"{prefix}/0-0": (3., 4.), f"{prefix}/1-1": (5., 7.)}
    root, _ = _tree_bounds(tree, costs)
    assert (root.low, root.high) == (3., 7.)
    assert not _can_skip_changes(tree, costs)
    assert active_minimum(tree, lambda r: (costs.get(r, (0.,))[0], r in costs)) == 3.
    loose = controls("branch", [(17,), (18,)], prefix)
    assert _tree_bounds(loose, costs)[0].low == 0
    assert _can_skip_changes(loose, costs)


def test_same_induction_domain_summed_before_scaling():
    args = (3, 5, 7)
    tree = controls("loop", [args, args])
    costs = {"scope/entry": (1., 1.), "scope/0-0": (-9., -6.), "scope/1-0": (9., 12.)}
    low = _tree_bounds(tree, costs)[0]
    assert (low.low, low.high) == (1., inf)
    assert active_minimum(tree, lambda r: (costs[r][0], True)) == 1.
    unpaired = controls("loop", [args, (3, 5, 8)])
    assert _tree_bounds(unpaired, costs)[0].low == -inf
    private = deepcopy(tree)
    del private["children"][1]["common_control"]
    assert _tree_bounds(private, costs)[0].low == -inf
    bounded = deepcopy(tree)
    bounded["children"][0]["maximum_visits"] = 4
    assert _tree_bounds(bounded, costs)[0].low == -35.


def test_no_extra_credit_for_zero_common_trip_or_unpriced_body():
    tree = controls("loop", [(5, 6, 7)] * 2)
    costs = {"scope/0-0": (-3., -3.), "scope/1-0": (5., 5.)}
    assert _tree_bounds(tree, costs)[0].low == 0
    assert _can_skip_changes(tree, costs)
    cert = dict(proved=True, control_sha256="pair", region_tree=tree,
                priced_region_ids=list(costs), operations=[dict(region_id=k, name="arith.muli") for k in costs])
    result = compare_same_control(cert, {"scenario": {"scope/0-0": (-3., -3.)}})
    assert result["reason"] == "normal-region-is-unpriced"
