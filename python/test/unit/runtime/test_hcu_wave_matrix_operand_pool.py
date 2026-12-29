"""Check the matrix endpoint position within a bounded ordinary Wave prefix."""

from types import SimpleNamespace

import pytest


pipeline = pytest.importorskip("triton.backends.hcu.layout_wave_pipeline")
scoring = pytest.importorskip("triton.backends.hcu.layout_unified_scoring")


def candidate(name, *, stage=1, role="price-topk", **extra):
    return dict(early_sha256=name, prefix_stage=stage, proposal_role=role, **extra)


def names(rows):
    return [row["early_sha256"] for row in rows]


def test_matrix_endpoint_stays_in_prefix_without_expanding_budget():
    head = candidate("head", stage=0, role="t0")
    first_stage = [candidate(f"early-{num}") for num in range(1, 5)]
    later = [candidate(f"late-{num}", stage=5) for num in range(1, 6)]
    axis = candidate("axis", role="matrix-axis", matrix_warp_split=[2, 2])
    duplicate = candidate("duplicate", role="matrix-operand", matrix_operand_proof={"operand": 1})
    endpoint = candidate("endpoint", role="matrix-epilogue", matrix_operand_proof={"store": 3})

    def normalize(row):
        return "axis" if row is duplicate else row["early_sha256"]

    def run(x, rows, axes=()):
        kept, audit = pipeline._ttgir_members(
            8, [head, *rows], normalize, x, retain_prefix_stage=True,
            axis_rows=axes, matrix_operand_rows=(duplicate, endpoint),
        )
        assert len(kept) <= x + 1
        return names(kept), audit

    small, _ = run(1, first_stage)
    medium, audit = run(4, first_stage, [axis])
    large, _ = run(8, first_stage + later, [axis])
    assert small == medium[:len(small)]
    assert medium == large[:len(medium)]
    assert medium == ["head", "early-1", "axis", "early-2", "endpoint"]
    assert [row for row in large if row != "endpoint"] == [
        "head", "early-1", "axis", "early-2", "early-3", "early-4", "late-1", "late-2"
    ]
    assert [point for point in audit if point.get("trial") == 4][0]["matrix_operand_proof"] == {"store": 3}


@pytest.mark.parametrize("fixed_k", [None, 8])
def test_sparse_first_stage_keeps_x_prefix(fixed_k):
    t0 = candidate("head", stage=0, role="t0")
    first = [candidate("early")]
    later = [candidate(f"late-{index}", stage=5) for index in range(1, 6)]
    endpoint = candidate("endpoint", role="matrix-operand", matrix_operand_proof={"operand": 0})

    def normalize(row):
        return row["early_sha256"]

    previous = []
    for x in range(1, 9):
        k = fixed_k or x
        rows = [t0, *first, *(later if k >= 5 else [])]
        kept, _ = pipeline._ttgir_members(4, rows, normalize, x, matrix_operand_rows=[endpoint])
        current = names(kept)
        assert current[:len(previous)] == previous
        assert len(current) <= x + 1
        if "endpoint" in current:
            assert current[4] == "endpoint"
        previous = current
    assert "endpoint" in previous


def test_matrix_endpoint_cannot_claim_a_trial_outside_x():
    stages = {(4, 4): ("endpoint", 1), (4, 5): ("hidden", 1)}
    options = SimpleNamespace(layout_wave_budget=(4, 4), num_warps=4)
    assert scoring.visible_budget_fields(stages, options, 4, "endpoint") == {"first_visible_wave_budget": 4}
    assert not scoring.visible_budget_fields(stages, options, 5, "hidden")


@pytest.mark.parametrize("x", [3, 4, 5, 8])
def test_one_distinct_endpoint_leaves_remaining_slots_to_ordinary(x):
    ordinary = [candidate("t0", role="t0")] + [candidate(str(i)) for i in range(1, 10)]
    endpoint = lambda name: candidate(name, role="matrix-operand", matrix_operand_proof={"operand": 0})

    def normalize(row):
        if row["early_sha256"] == "invalid":
            raise ValueError("bad suffix")
        return row["early_sha256"]

    rows, _ = pipeline._ttgir_members(
        4, ordinary, normalize, x, matrix_operand_rows=[endpoint("invalid"), endpoint("A"), endpoint("B")])
    assert names(rows) == ["t0", "1", "2", "3", "A", "4", "5", "6", "7"][:x + 1]


def test_dot_only_invokes_the_operand_probe(tmp_path, monkeypatch):
    from triton.backends.hcu.wave_generator import matrix_operand_pool as matrix

    calls = []
    def run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout=b'{"candidates":[]}')

    monkeypatch.setattr(matrix.subprocess, "run", run)
    source = tmp_path / "ordinary.ttgir"
    source.write_text(" %a = tt.load %p")
    assert matrix.matrix_operand_proposals("probe", source, tmp_path, timeout=None) == ((), None)
    source.write_text(" %c = tt.dot %a, %b, %acc")
    matrix.matrix_operand_proposals("probe", source, tmp_path, timeout=None)
    assert calls == [("probe", source, "--matrix-operand-candidates", tmp_path / "ordinary-matrix-operands")]
