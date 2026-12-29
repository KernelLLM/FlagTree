"""Matched grid endpoints require full coverage of both packing modes."""
from triton.backends.hcu.layout_opt.policy import supplement as s
from triton.backends.hcu.layout_opt.models.control.grid_completion import _batches
from triton.backends.hcu.layout_opt.models.control.width_service import POLICY


def test_queue_capacity_and_stress():
    old = dict(physical_input_sha256="x", normal_ttgir_sha256="a")
    row = dict(num_warps=2, trial=0, physical_input_sha256="y", normal_ttgir_sha256="b")
    mix = dict(load=4, load_bytes=32, store=1, store_bytes=8)
    issue = dict(num_warps=2, trial=0, safe=True, reference={"r": mix}, candidate={"r": dict(mix, load=2)})
    proof = dict(policy=POLICY, context_sha256="c", logical_sha256="l", qualifies=False,
                 reference_normal_sha256="x", candidate_normal_sha256="y",
                 reference_abi_sha256="a", candidate_abi_sha256="b",
                 grid_ctas=5, compute_units=2, reference_resident=dict(packed=2, unpacked=2),
                 candidate_resident=dict(packed=3, unpacked=3), scenarios=[])
    for packing in ("packed", "unpacked"):
        for quota in range(1, 4):
            for mode in ("overlap", "ordered"):
                proof["scenarios"].append(dict(packing=packing, quota=quota, mode=mode,
                                               reference=[4, 10], candidate=[5 if quota == 1 else 3, 9],
                                               batches=[_batches(5, 2, min(quota, n)) for n in (2, 3)]))
    width = dict(issue_read_checks=[issue],
                 nonmatrix_review=dict(checks=[dict(num_warps=2, paired_service=proof)]))
    report = dict(fixed_program=dict(grid=[5], execution_context_sha256="c"), width_cost=width)
    item = dict(resource_rejections=[s.RESOURCE_UNPRICED_WORK])
    assert len(s._narrow(report, old, row, item)) == 12
    assert not s._narrow(report, old, dict(row, normal_ttgir_sha256="other"), item)
    proof["scenarios"][0]["candidate"][1] = 11
    assert not s._narrow(report, old, row, item)
    proof["scenarios"][0]["candidate"][1] = 9
    proof["scenarios"][-1]["candidate"][0] = 5
    assert not s._narrow(report, old, row, item)
