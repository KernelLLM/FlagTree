from copy import deepcopy
import json
from types import SimpleNamespace

import pytest


overlap = pytest.importorskip("triton.backends.hcu.layout_row_overlap")
scoring = pytest.importorskip("triton.backends.hcu.layout_unified_scoring")


STAGES = {"3": {"partial_store": [0, 1], "result_read": [0, 1]}}


def graph(epochs=1):
    resources = [dict(id=f"cu0:slot0:wave{wave}:lgkm_issue", channels=1) for wave in range(2)]
    tasks = []

    def add(label, duration, dependencies, wave=None):
        services = [] if wave is None else [dict(resource=resources[wave]["id"], duration_ns=duration)]
        tasks.append(dict(id=len(tasks), label="cta0:reduce3:" + label, latency_ns=duration,
                          dependencies=dependencies, issue_dependencies=[], holds=[], services=services))
        return len(tasks) - 1

    previous = []
    for _ in range(epochs):
        writes = [add(f"w{wave}:row0:partial_store", 20, previous, wave) for wave in range(2)]
        barrier1 = add("barrier1", 5, writes)
        barrier2 = add("barrier2", 7, [barrier1])
        previous = [add(f"w{wave}:result_read0", 20, [barrier2], wave) for wave in range(2)]
    return dict(schema="early-service-graph-v2", unit="ns", resources=resources, tasks=tasks)


def test_common_and_per_wave_reservations_run_concurrently():
    hcu = pytest.importorskip("triton._C.libtriton").hcu
    original = graph()
    modified = deepcopy(original)
    assert overlap.add_row_stage_issue_constraints(modified, STAGES)
    independent, shared = [json.loads(hcu.schedule_early_services(json.dumps(g))) for g in (original, modified)]
    assert independent["available"] and shared["available"]
    assert independent["makespan_ns"] == 52
    assert shared["makespan_ns"] == 92
    for before, after in zip(original["tasks"], modified["tasks"], strict=True):
        assert before["latency_ns"] == after["latency_ns"]
        assert before["dependencies"] == after["dependencies"]
        assert before["services"] == after["services"][:len(before["services"])]


def test_constraints_use_barrier_ids_for_repeated_same_operation():
    repeated = graph(epochs=2)
    assert overlap.add_row_stage_issue_constraints(repeated, STAGES)
    assert [item["id"] for item in repeated["resources"][-4:]] == [
        "cta-row-issue:2", "cta-row-issue:3", "cta-row-issue:8", "cta-row-issue:9"]
    for epoch in (0, 6):
        assert repeated["tasks"][epoch]["services"][-1]["resource"] == f"cta-row-issue:{epoch + 2}"
        assert repeated["tasks"][epoch + 4]["services"][-1]["resource"] == f"cta-row-issue:{epoch + 3}"


def test_incomplete_epoch_keeps_original_graph_and_cannot_price_overlap():
    incomplete = graph()
    incomplete["tasks"][4]["dependencies"] = [2]
    original = deepcopy(incomplete)
    assert not overlap.add_row_stage_issue_constraints(incomplete, STAGES)
    assert incomplete == original


def test_recognizes_one_whole_row_and_single_merge_wave():
    def batches(active):
        return [dict(transferred_words=int(active), bank_rounds=int(active))]
    waves = [dict(partial_store=batches(True), result_read=batches(True),
                  partial_read=batches(wave == 0), merged_store=batches(wave == 0)) for wave in range(2)]
    reduction = dict(operation=3, wave_lds_batches=waves, register_packets_per_wave=1,
                     simultaneous_rows_per_packet=1)
    assert overlap.row_overlap_stages(dict(reduction_implementations=[reduction])) == STAGES
    assert overlap.row_overlap_stages(dict(reduction_implementations=[
        reduction | dict(simultaneous_rows_per_packet=2)])) == {}
    waves[1]["partial_read"] = batches(True)
    assert overlap.row_overlap_stages(dict(reduction_implementations=[reduction])) == {}


def candidate(waves, price, stages=None):
    return dict(num_warps=waves, trial=0, input_sha256=str(waves),
                materialized_input_sha256=str(waves),
                scenarios=[dict(profile_sha256="nominal", predicted_ns=price,
                                row_overlap_stages=stages)])


@pytest.mark.parametrize("endpoint,admitted", [(70, True), (92, False), (None, False)])
def test_additional_scenario_can_admit_robust_cross_wave_advantage(endpoint, admitted):
    evaluator = SimpleNamespace(has_partition_issue_bounds=True, partition_saturated_single_cta=True,
                                partitions=4, row_issue_endpoint=lambda *_: endpoint)
    before, after = candidate(1, 100), candidate(4, 60, STAGES)
    evidence = scoring.event_evidence(before, after, evaluator, lambda _: None)
    assert evidence["admitted"] is admitted
    assert evidence["blocked"] is not admitted
    assert evidence["calendar_speedups"] == [100 / 60]
    assert evidence["cta_row_issue_overlap"][0]["candidate_ns"] == endpoint
    if endpoint is not None:
        assert evidence["conservative_speedup"] == 100 / endpoint


def test_does_not_block_independent_fallback_when_nominal_event_price_is_missing():
    evaluator = SimpleNamespace(has_partition_issue_bounds=True, partition_saturated_single_cta=True, partitions=4)
    evidence = scoring.event_evidence(candidate(1, 100), candidate(4, None, STAGES), evaluator)
    assert not evidence["blocked"]
    assert "cta_row_issue_overlap" not in evidence


def test_no_new_overlap_comparison_for_saturated_default_or_already_matching_row():
    evaluator = SimpleNamespace(has_partition_issue_bounds=True, partition_saturated_single_cta=True, partitions=4)
    for before, after in [(candidate(4, 100), candidate(8, 70, STAGES)),
                          (candidate(2, 100, STAGES), candidate(4, 70, STAGES))]:
        evidence = scoring.event_evidence(before, after, evaluator)
        assert "cta_row_issue_overlap" not in evidence
