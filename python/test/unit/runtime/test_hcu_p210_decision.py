"""Matched comparisons, packet partitions and conditional width offers."""
from copy import deepcopy
from itertools import product

import pytest

from triton.backends.hcu.layout_opt.core.dominance import classify, comparison
from triton.backends.hcu.layout_opt.models.control.packet_partition import (
    _cells, _packet_basis, covers, observe,
)
from triton.backends.hcu.layout_opt.policy import coupled_width
from triton.backends.hcu.layout_opt.policy.completion_delta import envelope


@pytest.mark.parametrize("values, expected", [
    ([(1, 4), (0, 3)], "weak"), ([(1, 3)], "strict"), ([(0, 0)], "equivalent"),
    ([(0, 100)], "uncertain"), ([(-.00001, 30), (4, 6)], "uncertain"),
    ([(1, float("inf"))], "uncertain"), ([(3, 2)], "uncertain"),
    ([(True, 2)], "uncertain"), ([], "uncertain"),
])
def test_one_orientation(values, expected):
    assert classify(iter(values)) == expected


def test_worst_loss_and_strict_witness():
    for a, b, c in product([-1, 0, 1], repeat=3):
        changes = [a, b, c]
        r = comparison([(-x, -x) for x in changes])
        e = envelope([(2., 2. + x) for x in changes])
        assert r["worst"] == e["worst_ns"] == max(changes)
        assert r["best"] == e["best_ns"] == min(changes)
        assert e["non_regressing"] == (max(changes) <= 0 and min(changes) < 0)


def cells(size, waves=1, *, masked=False, align=128, start=0, vector=1):
    spec = ("#ttg.blocked<{sizePerThread = [%d], threadsPerWarp = [64], "
            "warpsPerCTA = [%d], order = [0]}>") % (size, waves)
    value = dict(shape=[256], type=f"tensor<256xf32, {spec}>", element_type="f32")
    values = {0: dict(type="!tt.ptr<f32>"), 1: dict(shape=[256], element_type="i32"),
              2: value, 3: dict(shape=[256], type="tensor<256xi1>", element_type="i1")}
    n = dict(operation="hcug.buffer_load", memory_effect="read", inputs=[0, 1] + ([3] if masked else []),
             outputs=[2], region_count=0)
    row = dict(elements=256, element_bytes=4, segment_bytes=128, copies=1,
               issue_capacity=4, packets=4 // vector)
    receipt = dict(vector_elements=vector, data_dependent_address=False,
                   effective_register_slots=4 // waves, logical_register_slots=4 // waves)
    producer = {1: dict(operation="tt.make_range", integer_attributes=dict(start=start, end=start + 256))}
    return _cells(n, row, receipt, {0: (0, align)}, values, producer, waves)


def test_each_vector_cap_including_scalar():
    wide = cells(4, vector=4, masked=True)
    split = cells(4, vector=1, masked=True)
    assert covers([split], [wide])
    assert not covers([wide], [split])
    assert len(wide["cells"]) == 3 and wide["cells"][-1]["fixed"] == 0
    assert all(c["segments"] is None for c in wide["cells"])


def test_counted_aligned_segment_fallback():
    a, b = cells(4), cells(1)
    assert [s["segments"] for s in a["cells"]] == [32] * 3
    assert [s["segments"] for s in b["cells"]] == [8] * 3
    assert covers([a], [b]) and not covers([b], [a])
    for c in [cells(4, masked=True), cells(4, align=16), cells(4, start=1)]:
        assert not covers([c], [b])
    assert not covers([a], [b, b])
    assert not covers([a], [dict(b, segment_bytes=64)])
    assert not covers([], [])


def test_sliced_encoding_respects_warp_split():
    fmt = ("#ttg.slice<{dim = 1, parent = #ttg.blocked<{sizePerThread = [1, 1], "
           "threadsPerWarp = [16, 4], warpsPerCTA = [2, %d], order = [1, 0]}>}>")
    assert _packet_basis(fmt % 1, [32]) == ([], [None, None, 0, 1, 2, 3], [4])
    with pytest.raises(ValueError):
        _packet_basis(fmt % 2, [32])
    with pytest.raises(ValueError):
        _packet_basis(fmt % 1, [30])
    assert observe({}, "", [], {}) is None


def setup():
    ref, arm = dict(normal_sha256="a", width=1), dict(normal_sha256="b", width=2)

    def model(cost):
        recipe = dict(ready_base_ns=[cost, cost], latency_ns=1., packet_ns=1., link_ns_per_byte=.01)
        return dict(core=cost, link=1., vm=0., collective=0., conversion=[0, 0], cost=[cost, cost],
                    request_recipe=recipe, waves=[4, 4], memory=[["load", 1024, True]], domain="d", stores=0)

    work = dict(packet_partitions=[[cells(4)], [cells(1)]], context_sha256="context", logical_sha256="logical",
                proved=True, sites=1, reference_normal_sha256="a", candidate_normal_sha256="b",
                projected_payload_difference_bytes=[0, 0],
                reference=dict(scalarized_link_upper_bytes=4096, issue_slots=[1, 4]),
                candidate=dict(scalarized_link_upper_bytes=4096, issue_slots=[1, 4]))
    profile = dict(partitions=4, caps=dict(compute_units=2))
    return ref, arm, model(40.), model(17.), work, profile, 17


def test_weak_offer_has_a_strict_witness_and_no_kernel_ratio():
    args = setup()
    proof = coupled_width.quote(*args)
    assert proof["conditional"] and proof["common_vector_cap"]
    assert "minimum_speedup" not in proof
    assert classify(s["delta"] for s in proof["scenarios"]) == "weak"
    ref, arm, a, b, work, profile, grid = args
    report = dict(fixed_program=dict(execution_context_sha256="context", grid=[grid, 1]),
                  width_cost=dict(nonmatrix_review=dict(bounded_reference=a)))
    check = dict(candidate=b, paired_requests=work, supply_profile=profile, paired_service=deepcopy(proof))
    assert coupled_width.verify(report, check, ref, arm)
    check["paired_service"]["scenarios"][0]["delta"][0] = 1.
    assert not coupled_width.verify(report, check, ref, arm)
    check["paired_service"] = proof
    report["fixed_program"]["grid"] = [1]
    assert not coupled_width.verify(report, check, ref, arm)


@pytest.mark.parametrize("change", [
    lambda m: m[4].update(proved=False), lambda m: m[4].update(packet_partitions=None),
    lambda m: m[4].update(candidate_normal_sha256="not-bound"),
    lambda m: m[4].update(projected_payload_difference_bytes=[-1, 1]),
    lambda m: m[4]["candidate"].update(issue_slots=[0, 99]),
    lambda m: m[3].update(domain="other"),
    lambda m: m[3]["request_recipe"].update(latency_ns=2.),
    lambda m: m[3]["request_recipe"].update(packet_ns=float("nan")),
    lambda m: m[3].update(waves=[2, 2]),
    lambda m: m[5]["caps"].update(compute_units=17),
])
def test_weak_offer_requires_all_matched_services(change):
    args = setup()
    change(args)
    assert coupled_width.quote(*args) is None
