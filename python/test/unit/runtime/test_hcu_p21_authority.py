from types import SimpleNamespace

import pytest

pytest.importorskip("triton.backends.hcu.compiler_hcu")

from triton.backends.hcu.layout_opt.core.cost import (
    RESOURCE_ADMISSION_SOURCE, RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_LOST_ISSUE_PARTITIONS,
    RESOURCE_LOST_RESIDENT_WAVES, RESOURCE_UNPRICED_WORK,
)
from triton.backends.hcu.layout_opt.core.profiles import UNIFIED_V2
from triton.backends.hcu.layout_opt.models.matrix import conversion
from triton.backends.hcu.layout_opt.policy.authority import may_compare_normal_service
from triton.backends.hcu.layout_opt.policy.dispatch import WaveProposal, resolve_wave
from triton.backends.hcu.layout_opt.policy.nonmatrix_width import compare


def _missing_pair():
    key = dict(num_warps=8, trial=2, materialized_input_sha256="candidate-early")
    previous = key | dict(source=RESOURCE_ADMISSION_SOURCE, rejection=RESOURCE_CTA_DEMAND_INCREASE,
                          resource_rejections=[RESOURCE_CTA_DEMAND_INCREASE, RESOURCE_UNPRICED_WORK],
                          admitted=False, blocked=True, comparable=True, evidence_sources=[])
    event = key | dict(source="unified-event-calendar", rejection="missing-reference-cost",
                       admitted=False, blocked=False, comparable=False)
    return previous, event


def test_service_routing_respects_priced_and_physical_rejections():
    previous, event = _missing_pair()
    for scope in ("matrix", "nonmatrix"):
        assert may_compare_normal_service(previous, event, scope=scope)
        assert not may_compare_normal_service(previous, event | {"comparable": True}, scope=scope)
        assert not may_compare_normal_service(previous, event | {"materialized_input_sha256": "other"}, scope=scope)
        assert not may_compare_normal_service(previous | {"source": "hardware-launch-capacity"}, event, scope=scope)
        assert not may_compare_normal_service(previous | {"whole_kernel_time": True}, event, scope=scope)
    projected_partition = previous | {
        "resource_rejections": [*previous["resource_rejections"], RESOURCE_LOST_ISSUE_PARTITIONS]
    }
    assert may_compare_normal_service(projected_partition, event, scope="matrix")
    assert not may_compare_normal_service(projected_partition, event, scope="nonmatrix")
    lost_resident = projected_partition | {
        "resource_rejections": [*projected_partition["resource_rejections"], RESOURCE_LOST_RESIDENT_WAVES]
    }
    assert not may_compare_normal_service(lost_resident, event, scope="matrix")


def test_joint_conversion_binds_default_and_existing_transformed_candidate(monkeypatch):
    previous, event = _missing_pair()
    head = dict(num_warps=4, trial=0, physical_input_sha256="default", normal_ttgir_sha256="default-abi")
    peer = previous | dict(physical_input_sha256="candidate", normal_ttgir_sha256="candidate-abi")
    pool = dict(admitted=[], decisions=[previous], reference=(4, 0),
                reference_identity={"materialized_input_sha256": "default-early"}, uncovered=[(8, 2)])
    report = dict(layout_opt_policy=UNIFIED_V2, unified_baseline=head, unified_rows=[head, peer],
                  unified_event_evidence=[event], fixed_program_sha256="fixed",
                  frozen_logical_lineage=dict(layout_only=True, fixed_program_sha256="fixed"))

    def observe(row, *_, joint):
        assert joint
        return {"identity": {"normal_sha256": row["physical_input_sha256"],
                             "normal_with_abi_sha256": row["normal_ttgir_sha256"]}}

    def priced_pair(before, after, _, *, joint):
        assert joint and before["identity"]["normal_sha256"] == "default"
        assert after["identity"]["normal_sha256"] == "candidate"
        return {"minimum": 1.2}

    monkeypatch.setattr(conversion, "physical_profile", lambda _: {})
    monkeypatch.setattr(conversion, "_observe", observe)
    monkeypatch.setattr(conversion, "compare", priced_pair)
    options = SimpleNamespace(arch="gfx936", num_warps=4)

    def refine(axes):
        return conversion.refine_joint(pool, report, axes, options, (1, 1, 1), None, None, None)

    assert refine({(8, 0)}) is pool
    choice, = refine({(8, 2)})["admitted"]
    assert (choice["num_warps"], choice["trial"]) == (8, 2)
    assert choice["width_candidate_abi"] == "candidate-abi"
    assert choice["width_reference_abi"] == "default-abi"
    assert pool["admitted"] == []
    report["default_source_cost"] = {"candidates": [peer | {"physical_guard": "lost-normal-issue-partitions"}]}
    assert refine({(8, 2)}) is pool


def test_nonmatrix_reprice_uses_conservative_request_bounds():
    a = dict(domain=[], memory=[], stores="same", words=[10, 11], waves=[12, 12], cost=[600., 800.],
             request_bounds=[[350., 400.], [900., 950.]])
    b = a | dict(words=[8, 9], cost=[410., 420.], request_bounds=[[300., 370.], [475., 550.]])
    assert compare(a, b, 1.8) == pytest.approx(400. / 550.)


def test_joint_matrix_supply_checks_register_limits_and_partial_cta_group():
    reference = dict(arm=dict(grid_ctas=161, resident_cta_limit=3,
                              issue_residency=dict(capacity=3, packed=3, unpacked=3),
                              register_pressure=dict(active_matrix_waves=4)))
    candidate = dict(arm=dict(grid_ctas=161, resident_cta_limit=3,
                              issue_residency=dict(capacity=3, packed=2, unpacked=2),
                              register_pressure=dict(active_matrix_waves=8)))
    supply = conversion._joint_supply(reference, candidate, {"caps": {"compute_units": 80}})
    assert {row[0] for row in supply["packed"]["ready_waves"]} == {2, 3}
    candidate["arm"]["issue_residency"]["unpacked"] = 1
    with pytest.raises(ValueError, match="ready-wave supply"):
        conversion._joint_supply(reference, candidate, {"caps": {"compute_units": 80}})


def test_joint_cast_contract_pairs_logical_sites_independently_of_physical_packets():
    site = ("body", "load", True, False, 16)
    before = dict(logical_memory=("ssa", {1: (site, {"nominal": (8, 128), "empty": (0, 0)})}))
    after = dict(logical_memory=("ssa", {1: (site, {"nominal": (16, 192), "empty": (0, 0)})}))
    assert conversion._same_logical_memory(before, after)
    after["logical_memory"][1][1] = (("body", "load", False, False, 16), {"nominal": (16, 192)})
    assert not conversion._same_logical_memory(before, after)


def test_priced_post_layout_is_preserved_through_dispatch():
    parent = dict(normal_sha256="ordinary", normal_with_abi_sha256="ordinary-abi")
    binding = dict(normal_sha256="suffix", normal_with_abi_sha256="suffix-abi")
    suffix = conversion.MatrixCastSuffix(None, parent, binding, 32)
    row = dict(num_warps=8, trial=2, materialized_input_sha256="frozen-layout")
    option = WaveProposal((8, 2), conversion.JOINT_POLICY, normal_sha=parent["normal_sha256"], post_layout=suffix)
    assert option.backend_identity(row) == (8, "frozen-layout", "suffix-abi")
    kept, error = resolve_wave([], lambda: None, lambda: None, lambda item: item,
                               choose_width=lambda: ([option], None))
    assert kept is option and error is None
