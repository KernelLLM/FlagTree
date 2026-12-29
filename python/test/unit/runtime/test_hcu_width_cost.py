from copy import deepcopy
from types import SimpleNamespace

import pytest

width = pytest.importorskip("triton.backends.hcu.layout_width_cost")


def arm(w, grid_ctas, dot=False):
    row = {k: 0 for k in width._COUNTERS}
    row.update(global_payload_bytes=256 + 64 * (w - 1), duplicate_read_bytes=64 * (w - 1),
               global_wave_packets=4 + w, valu_wave_groups=12 + w)
    for k in ["lds_read", "lds_write"]:
        row[k] = dict(wave_packets=0, issued_lane_bytes=0)
    work = dict(complete=True, unresolved=[], per_control_region_invocation={"region": row})
    caps = dict(compute_units=16, max_ctas_per_cu=32, max_waves_per_cu=32,
                shared_allocation_bytes_per_cta=256, shared_bytes_per_cu=65536)
    dots = []
    if dot:
        row.update(global_payload_bytes=2048, global_wave_packets=16, duplicate_read_bytes=0)
        dots = [dict(available=True, warps_per_cta=w, services_per_cta=64, services_per_wave=64 // w,
                     control_region="region", service="service", lhs_shape=[8, 64], rhs_shape=[64, 32],
                     result_shape=[8, 32], accumulator_elements_per_lane=32 // w,
                     lhs_elements_per_lane=128 // w, rhs_elements_per_lane=128 // w)]
        work.update(complete=False, unresolved=["matrix issue is outside this projection"])
    closure = dict(available=True, scoped_work=dict(matrix=dict(complete=True, dots=dots)))
    return width.inventory(w, 0, dict(physical_wave_work=work), closure, (grid_ctas,), {"caps": caps})


def test_duplicate_read_dominance():
    assert width.compare(arm(4, 256), arm(1, 256), 4) > 1.10
    assert width.compare(arm(4, 64), arm(1, 64), 4) is None
    assert width.compare(arm(1, 256), arm(4, 256), 4) is None


@pytest.mark.parametrize("i", [0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
def test_narrowing_protects_each_control_region(i):
    other = arm(1, 256)
    other["regions"]["region"][i] += 4096
    assert width.compare(arm(4, 256), other, 4) is None


def test_matrix_supply_and_grid_tail():
    assert width.compare(arm(4, 16, True), arm(8, 16, True), 4) > 1.1
    assert width.compare(arm(4, 17, True), arm(8, 17, True), 4) is None
    assert width.compare(arm(8, 16, True), arm(4, 16, True), 4) is None


def test_matrix_vetoes():
    base, alt = arm(4, 16, True), arm(8, 16, True)
    assert width.compare(base, alt | dict(shared=256), 4) is None
    assert width.compare(base, alt | dict(program=[]), 4) is None
    assert width.compare(base, alt | dict(elements_per_lane=[128]), 4) < 1
    alt["totals"][1] *= 2
    assert width.compare(base, alt, 4) <= 1


def test_options_and_cache(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.runtime._layout_model_context import bind_context

    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    active = backend.parse_options(dict(opts))
    off = backend.parse_options(dict(opts, layout_analytic_width_cost=False))
    assert active.layout_analytic_width_cost and active.hash() != off.hash()
    assert active.layout_analytic_wave_risk == off.layout_analytic_wave_risk == "reserve-service"
    assert not backend.parse_options({}).layout_analytic_width_cost
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_width_cost=1))


def test_freeze_and_risk(monkeypatch):
    from triton.backends.hcu.layout_wave_risk import filter_queue, RESERVE

    def row(w, t):
        return dict(num_warps=w, trial=t, materialized_input_sha256=str(w),
                    evidence_sources=["old"], rejection="missing-reference-cost")

    ref, target, layout = row(4, 0), row(1, 0), row(2, 1)
    pool = dict(reference=[4, 0], reference_identity={}, decisions=[target, layout],
                admitted=[], uncovered=[[1, 0], [2, 1]])
    report = dict(unified_baseline=ref, unified_event_evidence=[target, layout], unified_rows=[ref, target, layout])
    monkeypatch.setattr(width, "physical_profile", lambda opts: {"partitions": 4})

    def observe(r, *args):
        assert r["trial"] == 0
        return arm(r["num_warps"], 256) | dict(normal_sha256="sha", normal_with_abi_sha256="abi")

    monkeypatch.setattr(width, "_observe", observe)
    args = (report, SimpleNamespace(num_warps=4), [256], None, None, None)
    saved = deepcopy(pool)
    selected = width.refine(pool, *args)
    assert pool == saved and selected["uncovered"] == [[2, 1]] and selected["decisions"][1] == layout
    assert selected["admitted"][0]["source"] == width.POLICY
    kept, rejected = filter_queue(selected["admitted"], {(1, 0): {"physical_guard": RESERVE}}, {}, "reserve-service")
    assert not kept and rejected[0]["reason"] == RESERVE
    assert width.refine(selected, *args) is selected
    report["unified_event_evidence"] = [target | dict(rejection="priced"), layout]
    assert width.refine(pool, *args) is pool


def test_width_priority_and_veto():
    from triton.backends.hcu.layout_wave_decision import WaveProposal, resolve_wave

    choice = dict(num_warps=2, trial=0, source=width.POLICY)
    original = WaveProposal((4, 2), "existing")

    def unreachable():
        pytest.fail("must not invoke width fallback")

    def attempt(p):
        return p.key

    empty = lambda: None
    assert resolve_wave([], empty, lambda: original, attempt, choose_width=unreachable) == ((4, 2), None)
    assert resolve_wave([], lambda: choice, empty, lambda _: None, choose_width=unreachable)[1].startswith("r17-")
    assert resolve_wave([choice], empty, empty, attempt, choose_width=unreachable) == ((2, 0), None)
    veto = lambda: ([], "wave-risk-filtered-all")
    assert resolve_wave([], empty, empty, attempt, choose_width=veto) == (None, "wave-risk-filtered-all")
    assert resolve_wave([], empty, empty, attempt, choose_width=lambda: ([choice], None)) == ((2, 0), None)


@pytest.mark.parametrize("packets,allow", [(31, True), (32, False), (33, False)])
def test_widening_uses_joint_issue_and_strict_relief(packets, allow):
    base, wide = arm(4, 16, True), arm(8, 16, True)
    base["totals"][7] = 8
    wide["totals"][1], wide["totals"][7] = packets - 12, 12
    base["elements_per_lane"], wide["elements_per_lane"] = [64], [48]
    assert width.compare(base, wide, 4) > 1.10
    saved = deepcopy((base, wide))
    result = width.widening_review(base, wide)
    assert result["safe"] is allow and result["packet_growth"] == packets / 24
    assert (base, wide) == saved


def test_widening_requires_all_dots_and_valid_binding():
    base, wide = arm(2, 16, True), arm(4, 16, True)
    base["program"] *= 2
    wide["program"] *= 2
    base["elements_per_lane"], wide["elements_per_lane"] = [80, 36], [40, 32]
    wide["totals"][1] = 20
    assert not width.widening_review(base, wide)["safe"]
    wide["totals"][1] = 16
    assert width.widening_review(base, wide)["safe"]
    for missing in ([], [32], [32, 0]):
        with pytest.raises(ValueError):
            width.widening_review(base, wide | dict(elements_per_lane=missing))


def test_widening_zero_traffic():
    base, wide = arm(2, 16, True), arm(4, 16, True)
    base["totals"][1] = 0
    assert not width.widening_review(base, wide)["safe"]
    wide["totals"][1] = 0
    assert width.widening_review(base, wide)["safe"]


def test_widening_filter_precedes_queue_and_leaves_narrowing_alone(monkeypatch):
    def row(w):
        return dict(num_warps=w, trial=0, materialized_input_sha256=str(w),
                    evidence_sources=["existing"], rejection="missing-reference-cost")

    ref, target = row(4), row(8)
    pool = dict(reference=[4, 0], reference_identity={}, decisions=[target],
                admitted=[], uncovered=[[8, 0]])
    report = dict(unified_baseline=ref, unified_event_evidence=[target], unified_rows=[ref, target])
    monkeypatch.setattr(width, "physical_profile", lambda opts: {"partitions": 4})
    base, wide = arm(4, 16, True), arm(8, 16, True)
    base["elements_per_lane"], wide["elements_per_lane"] = [56], [40]
    wide["totals"][1] = 24

    def observe(r, *args):
        a = base if r["num_warps"] == 4 else wide
        return a | dict(normal_sha256="sha", normal_with_abi_sha256="abi")

    monkeypatch.setattr(width, "_observe", observe)
    args = (report, SimpleNamespace(num_warps=4), [16], None, None, None)
    assert width.refine(pool, *args) is pool
    rejected = report["width_cost"]["candidates"][0]
    assert rejected["reason"] == "width-matrix-feed-pressure"
    assert rejected["pressure_ratio"] > 1.10 and not rejected["admitted"]
    wide["totals"][1] = 20
    assert width.refine(pool, *args)["admitted"][0]["num_warps"] == 8
    monkeypatch.setattr(width, "widening_review", lambda *args: pytest.fail("narrowing reviewed"))
    target["num_warps"] = 1
    pool["uncovered"] = [[1, 0]]
    base, wide = arm(4, 256), arm(1, 256)
    assert width.refine(pool, *args)["admitted"][0]["num_warps"] == 1


def test_only_independent_validated_matrix_services():
    dot = dict(available=True, warps_per_cta=4, independent_accumulators_per_wave=3,
               services_per_accumulator=4, services_per_wave=12, services_per_cta=48)
    assert width._independent_services(dot) == 32
    for invalid in [dict(replicated_wave_work={}), dict(services_per_cta=40),
                    dict(services_per_wave=8), dict(services_per_accumulator=False),
                    dict(independent_accumulators_per_wave=0), dict(available=False)]:
        assert width._independent_services(dot | invalid) == 0
    assert width._independent_services({}) == 0
    assert width._independent_services(dot | dict(independent_accumulators_per_wave=1,
                                                 services_per_accumulator=12)) == 0


def matrix_pair():
    base, wide = arm(4, 16, True), arm(8, 16, True)
    for x, q, work, elements in [(base, 16, 56, 5), (wide, 24, 48, 4)]:
        x["totals"][1] = x["regions"]["region"][1] = q
        x["independent_services"] = [work]
        x["elements_per_lane"] = [elements]
    return base, wide


def test_matrix_credit_has_two_bounds():
    a, b = matrix_pair()
    assert width.compare(a, b, 4) > 1.1
    review = width.widening_review(a, b)
    assert not review["raw_safe"] and review["safe"]
    assert review["matrix_credit"] == 6 and review["exposed_packets"] == 18
    # Four packets of credit leave exactly 5/4 pressure, so the strict gate vetoes.
    a["independent_services"] = [20]
    review = width.widening_review(a, b)
    assert review["matrix_credit"] == 4 and not review["safe"]


@pytest.mark.parametrize("service", [None, [], [0], [16], [64], [-1], [True], [16, 16]])
def test_no_credit_without_headroom_on_both_arms(service):
    a, b = matrix_pair()
    if service is None:
        del b["independent_services"]
    else:
        b["independent_services"] = service
    review = width.widening_review(a, b)
    assert not review["safe"] and review["matrix_credit"] == 0


def test_no_credit_from_unrelated_region_or_different_program():
    a, b = matrix_pair()
    b["program"][0][1] = "different"
    assert not width.widening_review(a, b)["safe"]
    a, b = matrix_pair()
    for z in (a, b):
        z["program"][0][0] = "branch"
        z["regions"]["branch"] = [0] * len(z["totals"])
    assert not width.widening_review(a, b)["safe"]


def test_matrix_credit_matches_each_dot_before_aggregation():
    a, b = matrix_pair()
    for z in (a, b):
        z["program"] *= 2
        z["elements_per_lane"] *= 2
    a["independent_services"], b["independent_services"] = [48, 0], [0, 48]
    assert not width.widening_review(a, b)["safe"]
    a["independent_services"] = [48, 48]
    assert width.widening_review(a, b)["safe"]
    b["elements_per_lane"][1] = 5
    assert not width.widening_review(a, b)["safe"]


def test_already_safe_prefix_needs_no_credit(monkeypatch):
    a, b = matrix_pair()
    b["totals"][1] = b["regions"]["region"][1] = 18
    monkeypatch.setattr(width, "_matrix_credit", lambda *args: pytest.fail("already safe"))
    assert width.widening_review(a, b)["raw_safe"]
