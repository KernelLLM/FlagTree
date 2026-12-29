"""A missing placement model must not erase other deployment evidence."""

from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.policy.eligibility import POLICY, applicability, audit_widths
from triton.backends.hcu.layout_opt.models.partition_placement import placement_scope, UNKNOWN, UNRESOLVED
from triton.backends.hcu.layout_unified_scoring import event_evidence


@pytest.mark.parametrize("w,g,d,gap", [
    (1, 1, 1, None), (1, 80, 2, None), (2, 80, 2, None), (2, 81, None, UNRESOLVED),
    (1, 480, 1, UNRESOLVED), (1, 640, 1, UNRESOLVED), (2, 240, 1, UNRESOLVED),
    (2, 160, 0, None), (4, 320, 1, None), (8, 640, 1, None), (16, 960, 1, None),
    (3, 240, 1, UNKNOWN), (4, None, 1, UNKNOWN), (2, True, 1, UNKNOWN),
])
def test_placement_domain(w, g, d, gap):
    receipt = placement_scope(w, g, 80, 4, d)
    assert not receipt["hard_veto"] and receipt["gap"] == gap


def _row(w, ns, grid=512):
    scope = placement_scope(w, grid, 80, 4, 4.0)
    return dict(num_warps=w, trial=0, materialized_input_sha256=str(w),
                scenarios=[dict(profile_sha256="p", predicted_ns=ns, critical_path_ns=ns,
                                resource_demand_ns=ns, valu_partition_demand_ns=4., partition_placement=scope)])


@pytest.mark.parametrize("narrow_reference", [False, True])
@pytest.mark.parametrize("ns", [30, 150])
def test_unknown_partition_neither_admits_nor_vetoes(narrow_reference, ns):
    ref, arm = (_row(2, 100), _row(8, ns)) if narrow_reference else (_row(8, 100), _row(2, ns))
    evaluator = SimpleNamespace(policy=POLICY, has_partition_issue_bounds=True, partitions=4,
                                partition_saturated_single_cta=False)
    proof = event_evidence(ref, arm, evaluator)
    assert not proof["admitted"] and not proof["blocked"] and not proof["comparable"]
    assert proof["event_applicability"]["reference" if narrow_reference else "candidate"][0]["gap"] == UNRESOLVED
    assert ref["scenarios"][0]["predicted_ns"] == 100 and arm["scenarios"][0]["predicted_ns"] == ns


def test_preselection_preserves_all_narrow_alternatives():
    ref, arm = _row(4, 100), _row(2, 50)
    result = audit_widths(dict(state="single-width", best=2), [ref, arm], [2, 4])
    assert result["width_pool"] == [2, 4] and result["ordinary_scenarios"][2][0]["gap"] == UNRESOLVED
    assert applicability(ref["scenarios"][0]) is None
