"""Relative Normal MMAC pricing. No target measurements or kernel identities."""
from copy import deepcopy

import pytest

supply = pytest.importorskip("triton.backends.hcu.layout_opt.models.control.matrix_supply")
price = pytest.importorskip("triton.backends.hcu.layout_opt.models.control.default_source_cost")
scope = pytest.importorskip("triton.backends.hcu.layout_opt.models.control.scoped_estimate")

TARIFF = {"test-dot": (1., 2., 3.)}
PROFILE = dict(partitions=4, caps=dict(wave_size=64, register_allocation_words_per_wave=256,
                                      register_words_per_cu=65536))
MAPPING = dict(proved=True, region_map={"body": [dict(token="source/loop", multiplier=1)]})


def dot(width, unique=1):
    repeats = 4 // unique
    d = dict(available=True, service="test-dot", lhs_shape=[16, 32], rhs_shape=[32, 64],
             result_shape=[16, 64], warps_per_cta=width, services_per_wave=2 * repeats,
             services_per_cta=width * repeats * 2, services_per_accumulator=2,
             independent_accumulators_per_wave=repeats, control_region="body")
    if unique < width:
        d["replicated_wave_work"] = dict(logical_waves=unique, logical_services_per_cta=8,
                                         unpredicated_services_per_cta=width * repeats * 2,
                                         output_wave_free_bit_mask=width - unique,
                                         canonical_output_waves=list(range(unique)),
                                         replica_execution_proved=False)
    return d


def arm(width, unique=1, peak=192, slots=4, blocks=11):
    pressure = dict(peak_words_per_lane=(peak, peak), overflow_words_per_lane=(max(0, peak - 256),) * 2,
                    maximum_operand_elements=(16, 32), maximum_accumulator_elements=16,
                    vgprs_per_lane=256, active_matrix_waves=width, spill_price_available=True,
                    spill_work={"packed_unaccounted_pressure_words": 0})
    return dict(matrix_geometry=supply.matrix_geometry([dot(width, unique)], width, TARIFF),
                synchronous_local_only=True, resident_cta_limit=slots, balanced_ctas_per_cu=blocks,
                grid_ctas=80 * blocks, register_pressure=pressure, width=width)


def compare(before, after, mapping=MAPPING):
    return supply.compare_supply(before, after, [MAPPING, mapping], PROFILE)


def test_template_work_is_not_a_proof_of_redundant_machine_execution():
    geometry, = arm(4)["matrix_geometry"]
    assert geometry["logical"] == 8 and geometry["template"] == 32
    assert geometry["logical_waves"] == 1 and not geometry["replica_execution_proved"]
    data = dot(4)
    data["replicated_wave_work"]["canonical_output_waves"] = [1]
    with pytest.raises(ValueError, match="ownership"):
        supply.matrix_geometry([data], 4, TARIFF)
    with pytest.raises(ValueError):
        supply.matrix_geometry([dot(4)], 1, TARIFF)


def test_replicas_and_real_tiling_have_opposite_supply_effects():
    old, new = arm(4), arm(1)
    comparison = compare(old, new)
    assert comparison["compensated"]
    assert comparison["rounds"]["capacity"] == [(11, 11), (11, 6), (11, 4), (11, 3)]
    assert not compare(arm(4, unique=4), new)["compensated"]
    assert not compare(arm(4, unique=2), new)["compensated"]
    assert not compare(arm(4, blocks=1), arm(1, blocks=1))["compensated"]
    assert not compare(old, arm(1, slots=1))["compensated"]


@pytest.mark.parametrize("changes", [
    dict(private_attachments={"source": ["branch"]}), dict(proved=False),
    dict(region_map={"body": [dict(token="other", multiplier=1)]}),
    dict(region_map={"body": [dict(token="source/loop", multiplier=2)]}),
])
def test_unsigned_private_or_different_visits_cannot_remove_guard(changes):
    assert not compare(arm(4), arm(1), MAPPING | changes)["compensated"]


def test_all_dots_and_regions_must_match():
    old, new = arm(4), arm(1)
    old["matrix_geometry"] *= 2
    assert not compare(old, new)["compensated"]
    new["matrix_geometry"].append(deepcopy(new["matrix_geometry"][0]))
    new["matrix_geometry"][1]["depth"] += 1
    assert not compare(old, new)["compensated"]
    assert not compare(arm(4), arm(1) | dict(synchronous_local_only=False))["compensated"]


def test_pressure_sensitivity_and_per_lane_risk_remain_independent():
    old, new = arm(4, peak=280), arm(1, peak=500)
    evidence = compare(old, new)
    assert evidence["compensated"] and not evidence["hardware_spill_count_known"]
    assert evidence["resident_scenarios"][0]["packed"] == 1
    assert evidence["resident_scenarios"][1]["packed"] == 4
    new["register_pressure"]["spill_work"]["packed_unaccounted_pressure_words"] = 1
    assert not compare(old, new)["compensated"]
    assert not compare(arm(4, peak=80), arm(1, peak=500))["compensated"]
    assert price._unpriced_spill_risk(old, new, [MAPPING, MAPPING], ("none",))["unbounded_extra_cost"]


def test_incomplete_batch_and_chain_are_not_two_additive_tariffs():
    issue, ready = supply.matrix_cost([(8, 2, 4, "test-dot")], TARIFF, 1, 4, 9, 4, 0)
    assert issue == pytest.approx(8 * 3 / 9) and ready == 6.
    assert supply.issue_rounds(11, 3, 2, 4) == 7
    with pytest.raises(ValueError):
        supply.issue_rounds(10, 0, 1, 4)


def test_normal_capacity_has_priority_even_if_it_is_unknown():
    legacy = dict(lds_current=dict(available=True, allocated_bytes=0))
    assert scope.wave_capacity(1, 128, 8, legacy) == 4
    for normal in [dict(available=False), dict(available=True, allocated_bytes=65536)]:
        assert scope.wave_capacity(1, 128, 8, legacy | dict(normal_lds_capacity=normal)) == 1
