"""Physical admission, binding and fallback for register-local reductions."""
from copy import deepcopy
from types import SimpleNamespace
import pytest

from triton.backends.hcu import layout_register_reduction as rr
from triton.backends.hcu.layout_wave_risk import RESERVE, filter_queue


def sample():
    a = [1024, 16, 0, 110, 64, 2, 1, 16, 512, 4, 32]
    b = [1024, 16, 0, 100, 32, 0, 0, 0, 0, 0, 0]
    def arm(w, row):
        return dict(width=w, resident=8, peak=8, shared=64 if w > 1 else 0, regions={"A": row},
                    totals=row, program=[], normal_sha256=str(w), normal_with_abi_sha256="abi" + str(w))
    return arm(4, a), arm(1, b)


def test_credit_only_for_the_weakest_affected_service():
    a, b = sample()
    assert rr._credit(a, b, 4) == 1.1
    a["regions"]["B"] = list(a["totals"])
    b["regions"]["B"] = list(b["totals"])
    a["regions"]["B"][4] = 34
    assert rr._credit(a, b, 4) == 34 / 32
    a["regions"]["B"][4] = 33
    assert rr._credit(a, b, 4) is None


@pytest.mark.parametrize("field,value", [(0, 512), (1, 15), (2, 1), (3, 105), (4, 61), (5, 1), (6, 1),
                                         (7, 1), (8, 1), (9, 1), (10, 1), (4, 0), (3, 0)])
def test_no_regional_compensation(field, value):
    a, b = sample()
    b["totals"][field] = value
    assert rr._credit(a, b, 4) is None


@pytest.mark.parametrize("field,value", [("program", [1]), ("shared", 1), ("width", 4), ("resident", 7)])
def test_original_supply_rules_still_apply(field, value):
    a, b = sample()
    b[field] = value
    assert rr._credit(a, b, 4) is None


def make(monkeypatch):
    a, b = sample()
    seed = dict(num_warps=4, trial=0, materialized_input_sha256="seed")
    alt = dict(num_warps=1, trial=0, materialized_input_sha256="alt")
    margin = dict(alt, source=rr.RESOURCE_ADMISSION_SOURCE, rejection=rr.RESOURCE_NOMINAL_MARGIN,
                  resource_rejections=[rr.RESOURCE_NOMINAL_MARGIN], admitted=False, comparable=True,
                  conservative_speedup=1.01, evidence_sources=["resource"])
    pool = dict(reference=(4, 0), reference_identity="id", admitted=[], decisions=[margin], uncovered=[[1, 0]])
    opts = SimpleNamespace(num_warps=4, num_ctas=1, layout_analytic_width_secondary=True,
                           layout_analytic_width_issue=True, layout_analytic_wave_risk="reserve-service")
    candidate = dict(alt, pressure_ratio=1.0, inventory=b, comparable=True, admitted=False)
    rep = dict(unified_cost=pool, unified_rows=[seed, alt], initial_num_warps=4,
               width_cost=dict(reference=a, candidates=[candidate]))
    ops = [dict(operation=0, kind="load", bound_available=True, charged_wave_packets=16, charged_payload_bytes=1024,
                control_region="A", segment_bytes=64, maximum_wave_issue_slots=16,
                maximum_aligned_segment_requests=16)]
    memory = dict(schema="hcu-early-region-memory-request-bounds-v1", operations=ops)
    obs = {4: deepcopy(a) | dict(issue_requests=deepcopy(memory)), 1: deepcopy(b) | dict(issue_requests=memory)}
    monkeypatch.setattr(rr.width, "physical_profile", lambda _: dict(target="gfx936", partitions=4))
    monkeypatch.setattr(rr.width, "_observe", lambda r, *args: obs[r["num_warps"]])
    return pool, rep, opts, obs


def call(pool, report, opts):
    return rr.refine(pool, report, opts, (64,), None, None, None)


def test_refine_and_review(monkeypatch):
    pool, report, opts, obs = make(monkeypatch)
    original = deepcopy(pool)
    new = call(pool, report, opts)
    assert original == pool and not new["uncovered"]
    winner, = new["admitted"]
    assert winner["source"] == rr.POLICY and winner["trial"] == 0
    assert winner["width_candidate_abi"] == "abi1" and winner["width_reference_abi"] == "abi4"
    assert report["register_reduction"]["admitted"]
    kept, dropped = filter_queue([winner], {(1, 0): {"physical_guard": RESERVE}}, {}, "reserve-service")
    assert not kept and dropped[0]["reason"] == RESERVE


@pytest.mark.parametrize("field,value", [("source", "event"), ("trial", 2), ("admitted", True), ("comparable", False),
                                         ("conservative_speedup", 0.99), ("resource_rejections", ["unknown"]),
                                         ("materialized_input_sha256", "different")])
def test_requires_recorded_resource_tie(monkeypatch, field, value):
    pool, rep, opts, obs = make(monkeypatch)
    pool["decisions"][0][field] = value
    assert call(pool, rep, opts) is pool


@pytest.mark.parametrize("condition", ["previous", "failed", "removed", "secondary", "mode", "missing", "binding",
                                       "multiple", "issue", "direction", "slots", "segments", "invalid"])
def test_all_missing_or_contradictory_evidence_falls_back(monkeypatch, condition):
    pool, rep, opts, obs = make(monkeypatch)
    m = obs[1]["issue_requests"]["operations"][0]
    if condition == "previous":
        pool["admitted"] = [dict(num_warps=4, trial=1)]
    elif condition == "failed":
        rep["backend_attempts"] = [dict(status="backend-rejected")]
    elif condition == "removed":
        rep["wave_risk"] = dict(removed=[[1, 0]])
    elif condition == "secondary":
        rep["wave_secondary"] = {}
    elif condition == "mode":
        opts.layout_analytic_wave_risk = "off"
    elif condition == "missing":
        del obs[1]["issue_requests"]
    elif condition == "binding":
        obs[1]["normal_sha256"] = "other"
    elif condition == "multiple":
        rep["width_cost"]["candidates"] *= 2
    elif condition == "issue":
        opts.layout_analytic_width_issue = False
    elif condition == "direction":
        m["kind"] = "store"
    elif condition == "slots":
        m["maximum_wave_issue_slots"] += 1
    elif condition == "segments":
        m["maximum_aligned_segment_requests"] += 1
    else:
        m["bound_available"] = False
    assert call(pool, rep, opts) is pool


def test_backend_proof():
    asm = ".sgpr_spill_count: 0\n.vgpr_spill_count: 0\n.private_segment_fixed_size: 0\n"
    stages = lambda text: {"amdgcn": ("", text)}
    rr.check_backend(stages(asm), 0)
    for b, shared in [(asm, 4), (asm, None), (asm + asm, 0), ("", 0), (asm.replace("0", "1"), 0)]:
        with pytest.raises(ValueError):
            rr.check_backend(stages(b), shared)
