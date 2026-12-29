"""Weak service offers must wait for all strict authorities and pass the same seals."""
import pytest

from triton.backends.hcu.layout_opt.core.dominance import classify, unique_winner
from triton.backends.hcu.layout_opt.policy import decision as d
from triton.backends.hcu.layout_opt.policy.dispatch import WaveProposal
from test_hcu_local_weak import _case


@pytest.mark.parametrize("pairs,expected", [
    ([], "uncertain"), ([(1, 2)], "strict"), ([(0, 0)], "equivalent"),
    ([(0, 20)], "uncertain"), ([(0, 1), (1, 7)], "weak"),
    ([(0, 0), (-1.e-24, 0), (5, 6)], "uncertain"),
    ([(2, 1)], "uncertain"), ([(False, 0), (1, 2)], "uncertain"),
    ([(0, float("inf"))], "uncertain"), ([(0, 0), (float("nan"), 2)], "uncertain"),
])
def test_relation(pairs, expected):
    assert classify(pairs) == classify(reversed(pairs)) == expected


def test_weak_peers_must_be_ordered_without_voting():
    x = dict(domain="D", bounds=dict(a=(0, 0), b=(2, 3)))
    y = dict(domain="D", bounds=dict(a=(0, 0), b=(1, 1.5)))
    touching = dict(domain="D", bounds=dict(a=(0, 0), b=(1, 2)))
    assert unique_winner({1: x, 2: touching}) is None
    assert unique_winner({1: x, 2: y}) == unique_winner({2: y, 1: x}) == 1
    assert unique_winner({1: x, 2: y | {"domain": "Z"}}) is None
    assert unique_winner({1: x, 2: x}) is None
    assert unique_winner({1: x, 2: x | {"resources": {"shared": 0}}}) is None
    z = dict(domain="D", bounds=dict(a=(0, 0), b=(2, 2)))
    assert unique_winner({1: z | {"resources": {"shared": 2}},
                          2: z | {"resources": {"shared": 1}}}) == 2


def empty_strict():
    report, base, row, item, proof, _ = _case()
    report.update(layout_opt_policy=d.UNIFIED_V2, unified_baseline=base, unified_rows=[base, row])
    d.begin(report)
    ref = dict(normal_sha256=base["physical_input_sha256"], normal_with_abi_sha256=base["normal_ttgir_sha256"],
               materialized_input_sha256=base["materialized_input_sha256"])
    pool = dict(reference=(4, 0), reference_identity=ref, admitted_sha256="before", decisions=[item],
                admitted=[item], uncovered=[])
    strict = d.resolve(report, pool)
    assert not strict["admitted"]
    return report, strict, proof


def test_direction_only_weak_permit_and_mutation():
    report, pool, _ = empty_strict()
    resolved = d.finish(report, pool)
    offer, = resolved["admitted"]
    assert offer["direction_only"] and offer["admission_rule"] == d.WEAK
    review, = report["decision_authority"]["reviews"]
    assert review["minimum_speedup"] is None and review["outcome"] == "proved-weak-dominance"
    report["wave_risk"] = dict(retained=[(4, 1)])
    d.seal(report, [offer])
    d.require_permit(report, WaveProposal.priced(offer))
    with pytest.raises(ValueError):
        d.require_permit(report, WaveProposal.priced(offer | {"dominance_sha256": "different"}))


@pytest.mark.parametrize("block", ["risk", "backend", "different-context", "unproved", "strict", "incomplete"])
def test_strict_and_negative_evidence_take_priority(block):
    report, pool, proof = empty_strict()
    if block == "risk":
        report["wave_risk"] = dict(removed=[(4, 1)])
    elif block == "backend":
        report["backend_attempts"] = [dict(reason="rejected")]
    elif block == "different-context":
        report["fixed_program"]["execution_context_sha256"] = "other"
    elif block == "unproved":
        proof["extra_moves"] = 1
    elif block == "strict":
        pool["admitted"] = [dict(num_warps=2, trial=0)]
    else:
        del proof["paired"]["scenarios"]["equal"]
    assert d.finish(report, pool)["admitted"] == pool["admitted"]
