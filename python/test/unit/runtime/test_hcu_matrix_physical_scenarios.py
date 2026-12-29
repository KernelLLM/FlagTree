import pytest

from triton.backends.hcu import layout_scoped_estimate as scoped
from triton.backends.hcu.layout_default_source_cost import _matrix_issue_per_partition, _operand_drain
from triton.backends.hcu.layout_transport_estimate import lds_phase


def test_high_conflict_write_extends_readiness_without_charging_issue_twice():
    packet = dict(vector_bits=16, logical_bank_rounds=16, read=False, physical_waves=4,
                  vector_groups=4, relative_mapping=())
    profile = dict(lds={}, caps=dict(wave_size=64), parameters=dict(shared_bandwidth=1000),
                   normal_lds_endpoint=0, normal_width=4)
    early = lds_phase(packet, profile, 4)
    serial = lds_phase(packet, profile | {"normal_lds_endpoint": 1}, 4)
    assert early[0] == pytest.approx(4 * 5.416666666666667)
    assert serial[0] == pytest.approx(4 * 38.66666666666667)
    assert serial[1] == pytest.approx(4 * (40 + 3 * 5.833333333333333))
    assert serial[2] == early[2] == 1


def matrix_row(width):
    visits = dict(proved=True, source_sha256="source", context_sha256="context", arm_id=f"W{width}",
                  source_tree=dict(kind="root", region_id="root", children=[]), private_attachments={},
                  region_map={"entry": [{"token": "root", "multiplier": 1}]}, nonempty_regions=["entry"])
    return dict(width=width, trial=0, launch_grid=(512,), visit_mapping=visits,
                transport_closure=dict(available=True, operations=[],
        scoped_work=dict(structured_control=[], matrix=dict(complete=True,
            dots=[dict(control_region="entry", services_per_cta=16)]))),
        projected=dict(physical=dict(per_control_region_invocation={"entry": {}})),
        resource_contract=dict(resources=dict(lds_current=dict(available=True, allocated_bytes=2048))))


def test_scoped_issue_uses_verified_residency_as_a_cap():
    row = matrix_row(1)
    profile = scoped.bundled_profile()
    old = scoped.score(row, profile)
    observed = scoped.score(row, profile, normal=dict(width=1, resident_cta_limit=2))
    assert old["ready"] == observed["early_ready"] == 4
    assert observed["ready"] == 2
    assert observed["regions"]["entry"]["matrix_ns"] == 2 * old["regions"]["entry"]["matrix_ns"]


def test_exact_ordinary_regression_is_a_shared_price_scenario(monkeypatch):
    def quote(row, profile, *, normal):
        return dict(ready=4, regions={"entry": dict(per_visit_ns=200 if row["width"] == 4 else 100,
                            matrix_instructions=8, cross_wave_reductions=int(row["width"] == 4))})

    monkeypatch.setattr(scoped, "score", quote)
    reference, candidate = matrix_row(4), matrix_row(1)
    observed = dict(num_warps=1, trial=0, path_cost_breakdown=dict(available=True, quote_groups=[
        dict(scenarios=["slots-1-1-1/nominal/serial-ready"],
             paths={"whole": {"total_ns": {"reference": [40, 40], "candidate": [38, 38]}}}),
        dict(scenarios=["slots-4-4-4/nominal/serial-ready"],
             paths={"whole": {"total_ns": {"reference": [70, 75], "candidate": [79, 90]}}}),
    ]))
    chosen, _, prices, _ = scoped.pick(reference, [candidate], dict(compute_units=80),
                                      describe_prices=True, ordinary=dict(candidates=[observed]))
    assert chosen is None
    assert dict(prices[1, 0].scenario_speedups) == {
        "early/shared-visits": 2, "ordinary/slots-1-1-1/nominal/serial-ready": 40 / 38,
        "ordinary/slots-4-4-4/nominal/serial-ready": 70 / 90,
    }
    chosen, _ = scoped.pick(reference, [candidate], dict(compute_units=80))
    assert chosen["key"] == (1, 0)


def test_unpriced_loss_of_real_matrix_supply_and_pressure():
    before = dict(matrix_issue_per_partition={"loop": {"f16": 4}},
                  register_pressure=dict(overflow_words_per_lane=(0, 7)))
    after = dict(first_block="projected-visit-price", matrix_issue_per_partition={"loop": {"f16": 8}},
                 register_pressure=dict(overflow_words_per_lane=(2, 9)))
    assert scoped._unpriced_matrix_supply(before, after, ())
    assert not scoped._unpriced_matrix_supply(before, after | {"matrix_issue_per_partition": {"loop": {"f16": 2}}}, ())
    assert not scoped._unpriced_matrix_supply(before, after, (("priced", 400, 330),))

def test_matrix_issue_partition_requires_positive_supply_evidence():
    arm = dict(resident_cta_limit=2, register_pressure=dict(active_matrix_waves=1),
               dot_regions={"loop": [(16, None, None, "f16"), (8, None, None, "f32")]})
    assert _matrix_issue_per_partition(arm, 4) == {"loop": {"f16": 8, "f32": 4}}
    for unavailable in (None, 0):
        assert _matrix_issue_per_partition(arm, unavailable) == {}
        assert _matrix_issue_per_partition(arm | {"resident_cta_limit": unavailable}, 4) == {}
        assert _matrix_issue_per_partition(arm | {"register_pressure": {"active_matrix_waves": unavailable}}, 4) == {}
    assert _matrix_issue_per_partition(arm | {"dot_regions": {}}, 4) == {}


def test_operand_drain_reuses_issue_and_fences_and_keeps_one_tail():
    def stage(op, issue, ready, barriers):
        return dict(operation=op, bounds=(None, dict(issue_ns=issue, dependency_ns=ready,
                                                    cta_barriers=barriers)))
    terms = [stage(1, 12., 36., 1), stage(2, 6., 27., 0), stage(3, 4., 100., 0)]
    assert _operand_drain(terms, (1, 2), 8.) == 21.
    assert _operand_drain(terms, (), 8.) == 0.


def test_operand_drain_needs_the_same_proved_visits_on_both_arms(monkeypatch):
    from triton.backends.hcu import layout_default_source_cost as costs

    def regional(arm, _profile, _slots, _memory, overlap, _spill):
        extra = 2. if overlap == "operand-ready" and arm["label"] == "reference" else 0.
        return {"base": (10., 10.), "loop": (20., 20.), "operand": (extra, extra)}

    monkeypatch.setattr(costs, "_regional_prices", regional)
    ref = dict(label="reference", resident_cta_limit=1, direct_operand_stages={"operand": (4, 5)})
    cand = dict(label="candidate", resident_cta_limit=1, direct_operand_stages={"operand": (8,)})
    paired = dict(priced_region_ids=("base", "active"))
    ref_map = dict(proved=True, region_map={
        "base": [{"token": "base", "multiplier": 1}],
        "loop": [{"token": "active", "multiplier": 1}],
        "operand": [{"token": "active", "multiplier": 1}],
    })
    cand_map = dict(proved=True, region_map={
        "base": [{"token": "base", "multiplier": 1}],
        "loop": [{"token": "active", "multiplier": 1}],
        "operand": [{"token": "base", "multiplier": 1}],
    })
    results = costs._project_pair(ref, cand, (ref_map, cand_map), paired, {})
    assert not any("operand-ready" in key for key in results)
    assert results["slots-1-1-1/nominal/serial-ready"]["active"] == (0., 0.)
    for invalid_map in (dict(ref_map, proved=False), dict(ref_map, region_map={"operand": []})):
        assert costs._operand_visit_axes(ref, invalid_map) is None
    mismatch = dict(ref_map, region_map=ref_map["region_map"] | {
        "operand": [{"token": "active", "multiplier": 2}]})
    assert not any("operand-ready" in key for key in costs._project_pair(ref, cand, (ref_map, mismatch), paired, {}))
    matches = costs._project_pair(ref, cand, (ref_map, ref_map), paired, {})
    assert matches["slots-1-1-1/nominal/operand-ready"]["active"] == (2., 2.)
