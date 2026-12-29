"""The same CTA cannot take different sides of a branch under two layouts."""
from itertools import product
from random import Random

import pytest

from triton.backends.hcu.layout_opt.analysis.wave_visits import paired_cost
from triton.backends.hcu.layout_opt.core.path_comparison import compare_paths
from triton.backends.hcu.layout_opt.policy import decision as d, qualification as q


A = dict(normal_sha256="r", normal_with_abi_sha256="r-abi")
B = dict(normal_sha256="c", normal_with_abi_sha256="c-abi")
PAIR = dict(reference=A, candidate=B)


def example():
    group = {( (("small", 1),), (("large", 1),) ): 3}
    point = paired_cost(group, {"small": 10, "large": 100}, {"small": 10, "large": 98})
    return dict(grid=3, uncertain_ctas=3, scenarios={"p": point}, expected_scenarios=["p"], paired_identity=PAIR)


def test_no_fictitious_pessimism_or_guaranteed_gain():
    p = example()
    pt = p["scenarios"]["p"]
    assert pt["reference_bounds"][0] < pt["candidate_bounds"][1]
    v = compare_paths(p, PAIR)
    assert v.direction == "non-regressing" and v.delta_ns == (0, 2)
    assert v.minimum_speedup == 1 and not v.qualifies
    assert v.margin_ns == pytest.approx(-7.8)


@pytest.mark.parametrize("missing", [None, {}, PAIR | dict(reference=None),
                                     PAIR | dict(candidate={"normal_sha256": "c"})])
def test_analysis_without_abi_binding_stays_diagnostic(missing):
    unbound = example() | dict(paired_identity=missing)
    for expected in [missing, PAIR]:
        result = compare_paths(unbound, expected)
        assert not result.comparable and not result.qualifies
        assert result.reason == "unmatched-coupled-visit-proof"


def test_check_shapes_identity_endpoints_and_branch_regressions():
    for change in [dict(grid=5), dict(uncertain_ctas=0), dict(paired_identity={}),
                   dict(expected_scenarios=["q"]), dict(expected_scenarios=["p", "q"])]:
        assert not compare_paths(example() | change, PAIR).comparable
    for a in (0, -1, float("nan"), True, 1000, None):
        p = example()
        p["scenarios"]["p"]["coupled_paths"] = [(3, ((10, a), (100, 98)))]
        assert not compare_paths(p, PAIR).comparable
    with pytest.raises(ValueError):
        paired_cost({((("regress", 1),),): 1}, {"regress": 1}, {"regress": 2})


def test_grouped_path_bounds_against_exhaustive_joint_assignments():
    rng = Random(9235)
    for _ in range(80):
        groups, left, right = {}, {}, {}
        for i in range(rng.randint(1, 5)):
            keys = [f"{i}/{j}" for j in range(2)]
            for key in keys:
                right[key] = rng.randint(1, 100)
                left[key] = right[key] + rng.randint(0, 10)
            groups[tuple(((k, 1),) for k in keys)] = rng.randint(1, 4)
        pt = paired_cost(groups, left, right)
        n = sum(groups.values())
        v = compare_paths(example() | dict(grid=n, uncertain_ctas=n, scenarios={"p": pt}), PAIR)
        feasible = []
        for selection in product(*[[(count*x, count*y) for x, y in choices]
                                   for count, choices in pt["coupled_paths"]]):
            x, y = map(sum, zip(*selection))
            feasible.append((x / y, (x - y) / n, (x - 1.10*y) / n))
        assert v.comparable and v.minimum_speedup <= min(x[0] for x in feasible) + 1e-12
        assert v.delta_ns == pytest.approx((min(x[1] for x in feasible), max(x[1] for x in feasible)))
        assert v.margin_ns == pytest.approx(min(x[2] for x in feasible))


def local_fixture():
    def arm(key, i):
        return dict(num_warps=2, trial=i, input_sha256=key+"e", materialized_input_sha256=key+"m",
                    physical_input_sha256=key, normal_ttgir_sha256=key+"-abi")
    base, trial = arm("r", 0), arm("c", 1)
    item = dict(num_warps=2, trial=1, source=q.LOCAL, comparable=True, admitted=True, blocked=False,
                materialized_input_sha256="cm", locality_binding=B, baseline_normal_sha256="r",
                normal_projection_sha256="c", width_reference_abi="r-abi", width_candidate_abi="c-abi")
    proof = dict(accepted=True, key=[2, 1], saved_moves=3, removed=1, extra_moves=0, improved_regions=["x"],
                 before=[18, 19], after=[17, 19], paired=example())
    proof["paired"]["scenarios"]["p"] = paired_cost(
        {((("small", 1),), (("large", 1),)): 3}, {"small": 10, "large": 100}, {"small": 9.9, "large": 98})
    report = dict(unified_baseline=base, unified_rows=[base, trial], layout_opt_policy=d.UNIFIED_V2,
                  fixed_program_sha256="program", frozen_logical_lineage={"layout_only": True},
                  wave_locality=dict(winner=[2, 1], reference=[2, 0], candidate=B, baseline=A, checks=[proof], tie=False))
    pool = dict(reference=[2, 0], reference_identity=A | dict(input_sha256="re", materialized_input_sha256="rm"),
                decisions=[item], admitted=[item], admitted_sha256="previous")
    d.begin(report)
    return report, pool, proof


def test_pareto_choice_does_not_fabricate_a_ratio():
    report, pool, proof = local_fixture()
    assert d.resolve(report, pool)["admitted"]
    check, = report["decision_authority"]["reviews"]
    assert check["rule"] == q.DOMINANCE and check["minimum_speedup"] is None and check["paired_floor"] > 1
    for change in [dict(after=[17, 22]), dict(improved_regions=[]), dict(removed=0), dict(extra_moves=1),
                   dict(saved_moves=0), dict(paired={}), dict(paired=example()), dict(accepted=False)]:
        report, pool, proof = local_fixture()
        proof.update(change)
        assert not d.resolve(report, pool)["admitted"]
    report, pool, _ = local_fixture()
    report["wave_locality"]["baseline"] = A | dict(normal_sha256="different")
    assert not d.resolve(report, pool)["admitted"]
