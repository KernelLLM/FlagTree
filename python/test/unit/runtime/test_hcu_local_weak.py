"""Local weak dominance requires a covered improvement under shared visits."""

import pytest

from triton.backends.hcu.layout_opt.analysis.wave_visits import paired_cost
from triton.backends.hcu.layout_opt.core.cost import DIRECTION_ADMISSION
from triton.backends.hcu.layout_opt.core.path_comparison import compare_paths
from triton.backends.hcu.layout_opt.policy.qualification import LOCAL, local_dominance, local_weak_dominance


def _case():
    ref = dict(normal_sha256="left", normal_with_abi_sha256="left-with-abi")
    alt = dict(normal_sha256="right", normal_with_abi_sha256="right-with-abi")
    pair = dict(reference=ref, candidate=alt)
    base, row = [
        dict(num_warps=4, trial=trial, physical_input_sha256=identity["normal_sha256"],
             normal_ttgir_sha256=identity["normal_with_abi_sha256"], materialized_input_sha256=identity["normal_sha256"])
        for trial, identity in enumerate((ref, alt))
    ]
    previous = dict(num_warps=4, trial=1, materialized_input_sha256="right", comparable=False, blocked=False,
                    admitted=False, rejection="missing-reference-cost")
    item = previous | dict(source=LOCAL, comparable=True, admitted=True, rejection=None, locality_binding=alt,
                           baseline_normal_sha256="left", normal_projection_sha256="right",
                           width_reference_abi="left-with-abi", width_candidate_abi="right-with-abi")
    groups = {((("main", 1),),): 8, ((("main", 1),), (("tail", 1),)): 4}
    reference = {"main": 32, "tail": 16}
    scenarios = dict(equal=paired_cost(groups, reference, reference),
                     improvement=paired_cost(groups, reference, {"main": 29, "tail": 16}))
    paired = dict(grid=12, uncertain_ctas=4, paired_identity=pair, expected_scenarios=sorted(scenarios),
                  scenarios=scenarios)
    proof = dict(key=(4, 1), accepted=True, before=[8, 9], after=[7, 9], improved_regions=["reduce"],
                 saved_moves=2, extra_moves=0, removed=1, paired=paired)
    report = dict(fixed_program_sha256="program", fixed_program=dict(execution_context_sha256="context", grid=[3, 4]),
                  frozen_logical_lineage=dict(layout_only=True, context_sha256="context", fixed_program_sha256="program"),
                  wave_locality=dict(policy=LOCAL, tie=False, reference=(4, 0), winner=(4, 1), baseline=ref,
                                     candidate=alt, checks=[proof], previous=previous))
    return report, base, row, item, proof, pair


def _check(paired, pair):
    return compare_paths(paired, pair, admission=DIRECTION_ADMISSION)


def test_local_weak_requires_a_positive_lower_bound_and_leaves_strict_rule_intact():
    report, base, row, item, proof, pair = _case()
    paired = proof["paired"]
    check = _check(paired, pair)
    assert check.direction == "non-regressing"
    assert not local_dominance(report, base, row, item, check)
    assert local_weak_dominance(report, base, row, item, check)["bounds"] == {
        "equal": [0, 0],
        "improvement": [2, 3],
    }

    paired["scenarios"]["equal"] = paired["scenarios"]["improvement"]
    check = _check(paired, pair)
    assert local_dominance(report, base, row, item, check)
    assert local_weak_dominance(report, base, row, item, check) is None


def test_local_possible_gain_does_not_replace_guaranteed_gain():
    report, base, row, item, proof, pair = _case()
    paired = proof["paired"]
    groups = {((("main", 1),),): 8, ((("main", 1),), (("tail", 1),)): 4}
    paired["scenarios"]["improvement"] = paired_cost(
        groups, {"main": 32, "tail": 16}, {"main": 32, "tail": 13})
    check = _check(paired, pair)
    assert check.direction == "non-regressing" and check.delta_ns == (0, 1)
    assert local_weak_dominance(report, base, row, item, check) is None


@pytest.mark.parametrize("override", [
    {"accepted": False}, {"extra_moves": 1}, {"extra_moves": False}, {"saved_moves": 0},
    {"removed": 0}, {"improved_regions": []}, {"after": [9, 9]},
])
def test_local_weak_requires_structural_proof(override):
    report, base, row, item, proof, pair = _case()
    check = _check(proof["paired"], pair)
    proof.update(override)
    assert local_weak_dominance(report, base, row, item, check) is None


def test_local_weak_rejects_changed_bindings_and_risk_veto():
    report, base, row, item, proof, pair = _case()
    check = _check(proof["paired"], pair)
    for variant in (item | {"post_layout_binding": {"normal_sha256": "different"}},
                    item | {"width_candidate_abi": "different"}):
        assert local_weak_dominance(report, base, row, variant, check) is None
    for changes in ({"wave_risk": {"removed": [(4, 1)]}}, {"wave_risk": {"errors": ["unavailable"]}},
                    {"fixed_program": {"execution_context_sha256": "context", "grid": [4, 4]}},
                    {"fixed_program": {"execution_context_sha256": "different", "grid": [3, 4]}}):
        assert local_weak_dominance(report | changes, base, row, item, check) is None
    report["wave_locality"]["previous"]["resource_rejections"] = ["resident-cta-capacity"]
    assert local_weak_dominance(report, base, row, item, check) is None


def test_local_weak_rechecks_paths_instead_of_trusting_a_previous_comparison():
    report, base, row, item, proof, pair = _case()
    paired = proof["paired"]
    check = _check(paired, pair)
    paired["scenarios"]["equal"]["coupled_paths"] = [(8, [(32, 33)]), (4, [(32, 32), (16, 16)])]
    assert local_weak_dominance(report, base, row, item, check) is None
    paired["scenarios"].pop("equal")
    assert local_weak_dominance(report, base, row, item, check) is None


def test_local_weak_rejects_scenarios_with_different_cta_partitions():
    report, base, row, item, proof, pair = _case()
    paired = proof["paired"]
    groups = {((("main", 1),),): 5, ((("other", 1),),): 3, ((("main", 1),), (("tail", 1),)): 4}
    prices = {"main": 32, "tail": 16, "other": 32}
    paired["scenarios"]["equal"] = paired_cost(groups, prices, prices)
    check = _check(paired, pair)
    assert check.comparable
    assert local_weak_dominance(report, base, row, item, check) is None
