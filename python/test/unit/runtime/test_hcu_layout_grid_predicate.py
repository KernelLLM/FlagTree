from types import SimpleNamespace

import pytest

grid_predicate = pytest.importorskip("triton.backends.hcu.layout_grid_predicate")


PROGRAM = """
module {
  tt.func public @kernel(%arg0: i32, %arg1: i1) {
    %c0 = arith.constant 0 : i32
    %c2147483647 = arith.constant 2147483647 : i32
    %pid = tt.get_program_id x : i32
    %uniform = arith.cmpi slt, %pid, %arg0 : i32
    %split = arith.cmpi eq, %pid, %c0 : i32
    %may_overflow = arith.addi %pid, %c2147483647 : i32
    %may_wrap = arith.cmpi sge, %may_overflow, %c0 : i32
    %true_bit = arith.constant true
    %false_bit = arith.constant false
    %signed_bit = arith.cmpi sgt, %true_bit, %false_bit : i1
    tt.return
  }
}
"""


def row(w, t, original, proved, *, proof=True, original_limit=None, proved_limit=None):
    def model(value, limit):
        return dict(predicted_kernel_time_ns=value, deployment_ineligible_reason=limit,
                    deployment_ineligible_reasons=[limit] if limit else [])

    return dict(w=w, t=t, normal=f"normal-{w}-{t}", early=f"early-{w}-{t}", proof=[{}] if proof else [],
                models=dict(original=model(original, original_limit), proved=model(proved, proved_limit)))


def test_proof_rewrites_only_uniform_in_range_values():
    binding = dict(grid=(4, 1, 1), arguments=[dict(kind="integer", index=0, value=4, bits=32)])
    specialized, proof = grid_predicate.specialize(PROGRAM, binding)
    assert [(entry["result"], entry["value"]) for entry in proof] == [("%uniform", True)]
    assert "%uniform = arith.constant true" in specialized
    for unchanged in ("%split", "%may_wrap", "%signed_bit"):
        original_line = next(line for line in PROGRAM.splitlines() if line.strip().startswith(f"{unchanged} ="))
        assert original_line in specialized


def test_multiple_function_binding_is_refused():
    program = PROGRAM + "tt.func @helper() {}"
    assert grid_predicate.specialize(program, dict(grid=(4, 1, 1), arguments=[])) == (program, [])


@pytest.mark.parametrize(("original", "proved", "selected"), [
    (99, 95, True),
    (101, 95, False),  # The original copy prefers the compiler layout.
    (95, 90, False),   # The original copy already admitted this same choice.
    (99, 99, False),   # The proved gain misses the pre-frozen gate.
])
def test_score_direction_uses_both_copies(original, proved, selected):
    proposal = row(8, 0, original, proved)
    choice, record = grid_predicate.choose_scores([row(4, 0, 100, 100), proposal], (4, 0))
    assert (choice is proposal) == selected
    assert (record["decision"] == grid_predicate.POLICY) == selected


def test_missing_proof_and_different_deployment_constraints_are_excluded():
    baseline = row(4, 0, 100, 100)
    unproved = row(1, 0, 65, 65, proof=False)
    restricted = row(2, 0, 80, 60, proved_limit="different resource restriction")
    candidate = row(8, 0, 99, 92)
    choice, _ = grid_predicate.choose_scores([unproved, restricted, candidate, baseline], (4, 0))
    assert choice is candidate
    assert grid_predicate.choose_scores([candidate], (4, 0))[0] is None


def test_same_width_prefers_the_lower_trial_inside_one_percent():
    baseline = row(4, 0, 100, 100)
    untied_width = row(2, 0, 99, 90.1)
    fastest = row(8, 2, 99, 90)
    earlier = row(8, 0, 99, 90.8)
    choice, _ = grid_predicate.choose_scores([baseline, untied_width, fastest, earlier], (4, 0))
    assert choice is earlier


def test_policy_is_opt_in(monkeypatch):
    monkeypatch.delenv(grid_predicate.ENVIRONMENT, raising=False)
    assert grid_predicate.selected_policy() is None
    monkeypatch.setenv(grid_predicate.ENVIRONMENT, "0")
    assert grid_predicate.selected_policy() is None
    monkeypatch.setenv(grid_predicate.ENVIRONMENT, "1")
    assert grid_predicate.selected_policy() == grid_predicate.POLICY


def test_unbound_context_never_requests_a_normal_candidate(tmp_path):
    options = SimpleNamespace(arch="gfx936", layout_execution_context=None)

    def load_normal(*_args):
        pytest.fail("the unbound grid policy requested a candidate")

    choice, evidence = grid_predicate.choose(4, {"4": [{}]}, options, (4, 1, 1), None, load_normal, tmp_path)
    assert choice is None
    assert evidence["decision"] == "compiler-default"
