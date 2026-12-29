"""New deployment obligations require specific bound evidence from this pair."""
from copy import deepcopy

import pytest

from triton.backends.hcu.layout_opt.policy import qualification as q
from triton.backends.hcu.layout_opt.scheduling import service_coverage as coverage


def trace(waves=3):
    return dict(input_sha256="physical", profile_payload_sha256="profile", execution_context_sha256="launch",
                score_available=True, num_warps=waves, deployment_ineligible_reasons=[coverage.STATIC_MASK],
                buffer_concurrency=dict(source="test", completion_granularity="whole wave batch result",
                                        batches=[dict(direction="store", packets=1, active_ctas_per_cu=1,
                                                      lane_bytes=2, active_packet_lanes=7, waves_per_cta=waves,
                                                      wave_batches=waves * 2, packet_order="static-packet-offsets")]))


@pytest.mark.parametrize("waves", [1, 3, 6])
def test_static_lookup_is_local_and_bound(monkeypatch, waves):
    raw = trace(waves)
    original = deepcopy(raw)
    raw["deployment_ineligible_reasons"].append("unrelated")
    def observe(item, rates, *, upper):
        assert upper and q.deployment_limits(item) == {"unrelated"}
        return dict(wave_batches=2 * waves)
    monkeypatch.setattr(coverage.paired_service, "observe", observe)
    endpoint = coverage.observe_traced(raw, {}, upper=True)
    assert raw["deployment_ineligible_reasons"] == [coverage.STATIC_MASK, "unrelated"]
    assert raw["buffer_concurrency"] == original["buffer_concurrency"]
    p = dict(candidate=endpoint, covered_limits=endpoint["covered_limits"])
    binding = dict(input_sha256="physical", context_sha256="launch")
    required = {coverage.STATIC_MASK}
    assert q._covers(p, required, binding)
    assert not q._covers(p, required, dict(binding, input_sha256="different"))
    assert not q._covers(p, required, dict(binding, context_sha256="other"))
    assert not q._covers(p, required | {"unrelated"}, binding)
    endpoint["open_batch_tasks"] = {"load": 1}
    assert not q._covers(p, required, binding)


@pytest.mark.parametrize("delta", [dict(packet_order="compact-mask"), dict(packets=2), dict(active_ctas_per_cu=2),
                                   dict(active_packet_lanes=0), dict(wave_batches=1), dict(waves_per_cta=2)])
def test_inexact_inventory_does_not_cover_static_composition(delta):
    raw = trace()
    raw["buffer_concurrency"]["batches"][0].update(delta)
    assert not coverage._static_packets(raw)


def test_coverage_must_match_both_endpoint_and_offer():
    name = q.paired_service.LINEAR
    proof = dict(candidate=dict(covered_limits=[name]), covered_limits=[name])
    assert q._covers(proof, {name}, {})
    assert not q._covers(proof, {q.PACKETS}, {})
    proof["covered_limits"] = []
    assert not q._covers(proof, {name}, {})
    assert not q._covers(None, {name}, {})
