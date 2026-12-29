"""Unit checks for profile-matched, conditional completion comparisons."""
import pytest
from triton.backends.hcu.layout_opt.policy.completion_delta import calendar, envelope, supply, verdict

RATES = dict(global_bandwidth=64., global_batch_interval=4.)


def point(duration, path, demand, packets=4, batches=2, width=2):
    counts = dict(primary_bytes=128, replica_bytes=0, wave_packets=packets, wave_batches=batches)
    return dict(predicted_ns=duration, critical_path_ns=path, resource_demand_ns=demand,
                partition_placement=dict(grid_ctas=2, compute_units=4, partitions=4, waves_per_cta=width),
                service_receipt=dict(memory=dict(wave_batches={}),
                                     buffer_domain=dict(counts=counts, proof_sha256="bound")))


def test_shorter_schedule_can_expose_a_longer_path():
    d = calendar(point(100, 20, 80), point(95, 40, 80, batches=4), RATES)
    assert d["nominal_ns"] == -5 and d["best_ns"] == -5
    assert d["endpoints_ns"]["critical_path"] == (80, 95)
    assert d["worst_ns"] == 15 and not d["non_regressing"]


def test_latent_pressure_that_fits_the_busy_gain_is_weak():
    d = calendar(point(100, 20, 80), point(95, 30, 70, batches=4), RATES)
    assert d["endpoints_ns"]["critical_path"] == (80, 80)
    assert d["worst_ns"] == 0 and d["non_regressing"]


def test_already_visible_path_growth_is_not_counted_twice():
    d = calendar(point(100, 80, 70), point(95, 85, 70), RATES)
    assert d["endpoints_ns"]["critical_path"] == (80, 85)
    assert d["worst_ns"] == 5


@pytest.mark.parametrize("other", [point(90, 81, 80), point(90, 30, 81), point(90, 50, 75, packets=120)])
def test_stress_reverses_nominal_gain(other):
    assert not calendar(point(100, 20, 80), other, RATES)["non_regressing"]


@pytest.mark.parametrize("pairs", [[], [(1, 0)], [(float("inf"), 1)], [(1, float("nan"))], [(1,)]])
def test_invalid_inputs(pairs):
    assert envelope(pairs) is None


@pytest.mark.parametrize("rates", [{}, dict(global_bandwidth=64, global_batch_interval=0)])
def test_missing_rates_are_not_zero_cost(rates):
    assert calendar(point(100, 20, 80), point(95, 30, 80), rates) is None


def test_same_grid_and_known_work_required():
    a, b = point(100, 20, 80), point(90, 10, 70)
    b["partition_placement"]["grid_ctas"] = 1
    assert calendar(a, b, RATES) is None
    b["partition_placement"]["grid_ctas"] = 2
    b["service_receipt"]["buffer_domain"]["counts"]["unknown"] = 1
    assert calendar(a, b, RATES) is None


def test_roundoff_is_not_a_speedup():
    assert not envelope([(1., 1. - 1e-11)])["non_regressing"]


def test_tail_and_packing():
    def model(cost, waves):
        return dict(core=cost, link=1, vm=0, collective=0, conversion=[0, 0], cost=[cost, cost],
                    request_recipe=dict(ready_base_ns=[cost, cost], latency_ns=0), waves=waves)
    profile = dict(partitions=4, caps=dict(compute_units=2))
    def compare(waves):
        return supply(dict(width=1), dict(width=2), model(10, [4, 4]), model(5, waves), 17, profile)
    assert compare([6, 6])["non_regressing"]
    assert not compare([6, 2])["non_regressing"]
    with pytest.raises(ValueError):
        compare([6, 3])


def test_top_level_outcomes():
    assert verdict(dict(hard=True)) == "invalid-candidate"
    assert verdict(dict(pair="p")) == "unbounded-performance-delta"
    assert verdict(dict(pair="p", direction="slower")) == "non-dominating-candidate"
