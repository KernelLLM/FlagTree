"""Unit contracts for local proofs. Nothing in this file samples device kernels."""

import json

import pytest

from triton.backends.hcu.layout_opt.core.failures import score_gap
from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
from triton.backends.hcu.layout_opt.core.service_domains import buffer_domain, launch_domain
from triton.backends.hcu.layout_opt.diagnostics.pricing import describe_pool


def conditional_profile():
    hw = dict(target="gfx936", wave_size=64, resources={"compute_units": {"value": 80}})
    return dict(layout_opt_policy="unified-v1", hardware_profile=hw,
                launch_argument_pricing=dict(status="assumption", scenario="warm-joint-low-v1",
                                             source="synthetic", completion_ns=11.))


def lookup(alias):
    return dict(table="launch_argument_pricing", missing=False,
                keys=[dict(scenario="warm-joint-low-v1", axis=1, same_axis_forwarded=alias)],
                witness=dict(warm_joint_assumption=True, same_axis_forwarded=alias,
                             source_packets_per_potential_wave=int(not alias)))


def test_alias_forwarding_binds_no_additional_price():
    payload = json.dumps(conditional_profile())
    sha = digest(payload)
    entry = dict(profile_sha256=sha, complete=True, proof_failures=[dict(reason="unresolved memory")],
                 lookups=[lookup(False), lookup(True)])
    row = dict(scenarios=[entry], num_warps=4, trial=0, input_sha256="example")
    audit = describe_pool([row], [(payload, sha, "test")])
    assert audit["scenario_counts"] == {"partial": 1}
    first, alias = audit["services"].values()
    assert first["price"]["latency_ns"] == 11.
    assert alias["price"]["latency_ns"] is None
    assert first["price"]["evidence"] == "assumption"
    assert score_gap("launch argument scope: multiple axes").code == "unproved"
    entry["lookups"].append(lookup(False))
    entry["lookups"][-1]["witness"]["source_packets_per_potential_wave"] = 0
    with pytest.raises(ValueError):
        describe_pool([row], [(payload, sha, "test")])


@pytest.mark.parametrize("field,value", [
    ("status", "measured"), ("completion_ns", 0), ("completion_ns", float("nan")),
    ("completion_ns", True), ("source", ""), ("scenario", "not-in-domain"),
])
def test_invalid_launch_endpoint_is_never_a_price(field, value):
    profile = conditional_profile()
    profile["launch_argument_pricing"][field] = value
    with pytest.raises(ValueError):
        ServiceCatalog(profile).quote(lookup(False))


def test_launch_receipt_counts_source_packets_and_forwards_separately():
    raw = dict(applicable=True, scenario="warm-joint-low-v1", source="synthetic",
               ordinary_joint_wait_proved=False, cold_entry_cache_proved=False,
               shared_issue_capacity_proved=False, deployment_eligible=False,
               hard_physical_rejection=False, target_candidate_timings_used=False,
               separate_issue_service_charged=False, separate_lgkm_wait_charged=False,
               width_independent_marginal_scenario=True, source_packets_per_potential_consumer_wave=1,
               conditional_completion_ns=11., axis_ids=[1], modeled_implicit_wave_packets=48,
               same_axis_forwarded_instances=24)
    catalog = ServiceCatalog(conditional_profile())
    priced = launch_domain(raw, catalog, scheduled=True)
    assert priced["wave_packets"] == 48 and priced["forwarded_instances"] == 24
    assert not priced["deployment_eligible"]
    assert "wave_packets" not in launch_domain(raw, catalog, scheduled=False)
    with pytest.raises(ValueError):
        launch_domain(dict(raw, separate_issue_service_charged=True), catalog, scheduled=True)


def test_reference_reuse_requires_separate_proofs():
    reuse = dict(hardware_cache_hits_claimed=False, cache_supply_price_qualified=False,
                 status="proved-affine-read-address-translation", equal_address_ctas_per_zero_stride_group=2,
                 translation_groups=4, read_write_storage_isolation_proved=False,
                 content_reuse_permitted_by_write_isolation=False,
                 logical_repeated_address_reference_bytes_within_groups=32)
    op = dict(operation=1, direction="load", reference_counts_available=True, wave_batches=8,
              wave_packets=16, primary_reference_bytes=64, replica_reference_bytes=0,
              cross_cta_read_reuse=reuse, packet_wait=dict(backend_wait_groups_known=False,
              packet_timing_measured=False, hardware_queue_capacity_claimed=False, whole_result_wave_batches=8,
              uniform_packet_progress_wave_batches=0, multi_packet_wave_batches=8))
    raw = dict(schema="gfx936-buffer-service-domain-diagnostics-v1", diagnostic_only=True,
               score_changed=False, target_candidate_timings_used=False, hardware_cache_hits_claimed=False,
               hardware_wait_groups_claimed=False, reference_bytes_are_hardware_transactions=False,
               grid_ctas=8, waves_per_cta=1, operations=[op], reference_bytes_scope="model", warnings=[])
    proof = buffer_domain(raw)
    assert proof["counts"]["equal_address_reads"] == 1 and not proof["cache_hits_claimed"]
    assert proof["counts"]["storage_isolated_reuse"] == 0
    with pytest.raises(ValueError):
        buffer_domain(dict(raw, operations=[op, op]))
    with pytest.raises(ValueError):
        buffer_domain(dict(raw, hardware_wait_groups_claimed=True))
    reuse["content_reuse_permitted_by_write_isolation"] = True
    with pytest.raises(ValueError):
        buffer_domain(raw)
