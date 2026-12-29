"""Pair-scoped resource review with no device input."""
from copy import deepcopy

import pytest

model = pytest.importorskip("triton.backends.hcu.layout_opt")
from triton.backends.hcu.layout_opt.core.cost import (RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_LOST_ISSUE_PARTITIONS,
                                                    RESOURCE_UNPRICED_WORK, effective_resource_gates)
from triton.backends.hcu.layout_opt.core.evidence import resource_evidence
from triton.backends.hcu.layout_opt.models.control.matrix_supply import issue_rounds
from triton.backends.hcu.layout_opt.policy.authority import requires_service_comparison, width_authority
from triton.backends.hcu.layout_opt.policy.resource_review import covers_groups, review_pairs


def supply():
    caps = dict(capacity=4, packed=3, unpacked=2)
    return dict(grid_ctas=256, compute_units=80, partitions=4, compensated=True, resident_scenarios=[caps, caps],
                group_rounds={str(group): {
                    mode: [(issue_rounds(group, s, 4, 4), issue_rounds(group, s, 1, 4))
                           for s in range(1, min(group, limit) + 1)]
                    for mode, limit in caps.items()} for group in (3, 4)})


def test_bound_every_joint_slot_including_incomplete_group():
    proof = supply()
    assert covers_groups(proof, 256, 80, 4)
    assert proof["group_rounds"]["3"]["capacity"] == [(3, 3), (3, 2), (3, 1)]
    assert not covers_groups(proof, 257, 80, 4)
    assert not covers_groups(proof, 256, 80, 2)
    bad = deepcopy(proof)
    bad["group_rounds"]["3"]["unpacked"][1] = (2, 3)
    assert not covers_groups(bad, 256, 80, 4)
    del proof["group_rounds"]["3"]
    assert not covers_groups(proof, 256, 80, 4)


def pair():
    def entry(width, key):
        return dict(num_warps=width, trial=0, physical_input_sha256=key, normal_ttgir_sha256=key + "-abi",
                    materialized_input_sha256=key + "-early", normal_lds_capacity=dict(
                        available=True, normal_sha256=key, normal_with_abi_sha256=key + "-abi"),
                    normal_resource_observation=dict(unresolved_physical_service=["matrix issue is outside this projection"]))
    scores = [entry(4, "base"), entry(1, "alt")]
    rows = {(x["num_warps"], 0): dict(x) for x in scores}
    candidate = dict(num_warps=1, trial=0, normal_sha256="alt", reference_normal_sha256="base",
                     path_cost_breakdown=dict(available=True), matrix_supply=supply(), control_sha256="control")
    report = dict(fixed_program_sha256="fixed", frozen_logical_lineage=dict(layout_only=True, fixed_program_sha256="fixed"),
                  default_source_cost=dict(candidates=[candidate], reference=dict(normal_sha256="base")))
    record = dict(num_warps=1, trial=0, physical_input_sha256="alt", cost_comparable=True,
                  rejected=[RESOURCE_UNPRICED_WORK, RESOURCE_LOST_ISSUE_PARTITIONS],
                  reference_scenarios_ns=[("nominal", 3.)], candidate_scenarios_ns=[("nominal", 2.)])
    profile = dict(hardware_profile=dict(resources=dict(compute_units=dict(value=80))),
                   compute_partitioning=dict(count=4))
    return report, [record], scores, rows, (4, 0), {}, (256, 1, 1), profile, 1.1


def test_scope_reopens_for_comparison_only():
    args = pair()
    review_pairs(*args)
    row = args[3][1, 0]
    record = args[1][0]
    assert RESOURCE_LOST_ISSUE_PARTITIONS in record["rejected"]
    assert effective_resource_gates(record) == [RESOURCE_UNPRICED_WORK]
    evidence = resource_evidence(row, record, {})
    assert not any(evidence[k] for k in ("admitted", "comparable", "blocked"))
    assert requires_service_comparison(evidence)
    assert width_authority(evidence) == "terminal"


@pytest.mark.parametrize("failure", ("bad-abi", "wrong-pair", "other-risk", "extra-service", "missing-path"))
def test_supply_proof_cannot_erase_other_obligations(failure):
    args = pair()
    candidate = args[0]["default_source_cost"]["candidates"][0]
    record = args[1][0]
    if failure == "bad-abi":
        args[3][1, 0]["normal_ttgir_sha256"] = "foreign"
    elif failure == "wrong-pair":
        candidate["reference_normal_sha256"] = "other"
    elif failure == "other-risk":
        record["rejected"].append(RESOURCE_CTA_DEMAND_INCREASE)
    elif failure == "missing-path":
        candidate.pop("path_cost_breakdown")
    else:
        args[2][0]["normal_resource_observation"]["unresolved_physical_service"].append("opaque")
    review_pairs(*args)
    assert effective_resource_gates(record) == record["rejected"]


def test_local_service_retains_the_weaker_of_two_margins():
    args = pair()
    record = args[1][0]
    record.update(rejected=[RESOURCE_UNPRICED_WORK], envelope_speedup=1.33,
                  service_review=dict(scope="scan", reference_sha256="base", candidate_sha256="alt",
                                      state="local-work-covered", difference=dict(proved=True, conservative_speedup=1.15)))
    evidence = resource_evidence(args[3][1, 0], record, {})
    assert evidence["admitted"] and evidence["conservative_speedup"] == 1.15
    assert evidence["whole_kernel_time"] is False
    record["envelope_speedup"] = 1.10
    too_small = resource_evidence(args[3][1, 0], record, {})
    assert not too_small["admitted"] and requires_service_comparison(too_small)
    record["envelope_speedup"] = 1.33
    del record["service_review"]["difference"]["conservative_speedup"]
    direction = resource_evidence(args[3][1, 0], record, {})
    assert not direction["admitted"] and requires_service_comparison(direction)
    record["rejected"].append(RESOURCE_CTA_DEMAND_INCREASE)
    assert not resource_evidence(args[3][1, 0], record, {})["admitted"]
