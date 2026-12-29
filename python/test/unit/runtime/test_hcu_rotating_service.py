"""Purely static, synthetic, shape-independent contract tests."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.models.control.active_path_cost import _cta_prices
from triton.backends.hcu.layout_opt.scheduling.exposed_wait import exposed_wait, lost_overlap
from triton.backends.hcu.layout_opt.scheduling.rotating_service import _evaluate, _hash, verify


def _pair():
    def arm(w):
        return dict(width=w, peak=1, resident=1, shared=128,
                    program=[[name, "type", [8, 8], [8, 8], [8, 8], 16] for name in ("loop", "a", "b")],
                    regions={"loop": [16, 4, 0, 8, 0, 0, 0, 4, 16, 4, 16]},
                    totals=[16, 4, 0, 8, 0, 0, 0, 4, 16, 4, 16],
                    normal_sha256=str(w), normal_with_abi_sha256=str(w) * 2)
    return [arm(2), arm(4), dict(depth=2, visits=4, loop="loop"),
            dict(parts=2, units=8, lanes=64, mmac=[2., 3.], shared_bandwidth=1.,
                 global_batch_interval=1., global_bandwidth=16., local_compute_rate=64.), 12]


def test_wait_supply_does_not_double_charge():
    assert exposed_wait(42., 50., 2, 2) == 42.
    assert exposed_wait(42., 50., 4, 2) == 0.
    assert lost_overlap(4, 2, 2, 42.) == 42.
    assert lost_overlap(4, 4, 2, 42.) == 0.
    assert lost_overlap(2, 1, 2, 42.) == 0.


def test_traffic_can_erase_parallelism():
    args = _pair()
    assert _evaluate(*args)["minimum"] > 1
    args[1]["regions"]["loop"][8] = args[1]["totals"][8] = 64
    assert _evaluate(*args)["minimum"] < 1


@pytest.mark.parametrize("change", ["visits", "residence", "grid", "payload", "shape"])
def test_refuse_partial_bindings(change):
    args = _pair()
    if change == "visits":
        args[2]["visits"] = 1
    if change == "residence":
        args[1]["peak"] = 2
    if change == "grid":
        args[-1] = 1
    if change == "payload":
        args[1]["regions"]["loop"][0] += 1
    if change == "shape":
        args[1]["program"][1][2][0] += 1
    with pytest.raises(ValueError):
        _evaluate(*args)


def test_terminal_recomputes_pricing_and_binds_abi():
    args = _pair()
    proof = _evaluate(*args)
    common = dict(num_warps=4, trial=0, materialized_input_sha256="input",
                  pressure_ratio=proof["minimum"])
    width = dict(reference=args[0], candidates=[dict(**common, admitted=True, inventory=args[1],
                 pipeline_service=proof, widening_review=dict(raw_safe=True))])
    item = dict(**common, baseline_normal_sha256="2", normal_projection_sha256="4",
                width_reference_abi="22", width_candidate_abi="44", pipeline_service_sha256=_hash(proof))
    base = dict(num_warps=2)
    assert verify(width, item, base)
    assert not verify(width, dict(item, width_candidate_abi="22"), base)
    bad = deepcopy(width)
    bad["candidates"][0]["pipeline_service"]["scenarios"][0]["ratio"] += 1
    assert not verify(bad, item, base)


def test_witness_cost_is_per_cta():
    path = dict(cta_visits=[dict(body=1), dict(body=2)])
    assert _cta_prices(path, {"mode": {"body": (2., 3.)}}, {"body"}) == {"mode": 2.}
    path["cta_visits"].append({})
    assert _cta_prices(path, {"mode": {"body": (2., 3.)}}, {"body"}) == {"mode": 2.}
    path["cta_visits"].append(dict(loss=1))
    with pytest.raises(ValueError):
        _cta_prices(path, {"mode": {"body": (2., 3.), "loss": (-1., -1.)}}, {"body", "loss"})
