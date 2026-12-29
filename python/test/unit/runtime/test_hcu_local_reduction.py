"""Spare X slots, cross-wave coverage, traffic, costs and rollback for the local reduction proposal."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_local_reduction as model
from triton.backends.hcu import layout_nonmatrix_width as nm, layout_width_cost as width
from triton.backends.hcu.layout_wave_pipeline import _ttgir_members
from triton.backends.hcu.wave_generator.wave_local import proposal


def example(axis):
    def pair(x, y):
        return [x, y] if axis else [y, x]

    def label(m, n):
        return (f"#ttg.blocked<{{sizePerThread = [1, 1], threadsPerWarp = {pair(2, 32)}, "
                f"warpsPerCTA = {pair(m, n)}, order = {pair(1, 0)}}}>")

    a, b = label(2, 2), label(4, 1)
    edge = dict(producer="p", result={a: 1, b: 2}, uses=[dict(op="r", port={a: 1, b: 2})])
    result = dict(producer="r", result={a: 3, b: 4}, uses=[])
    facts = dict(shape_elements=1024, element_type="f16", element_bits=16, register_slots=4,
                 distinct_register_slots=4, distinct_lane_slots=64, distinct_wave_slots=4,
                 reduction_axis_elements=64, reduction_local_slots=1, reduction_lane_slots=32, reduction_wave_slots=2)
    producer = dict(block=1, op="math.absf", legal=[a, b], original=a)
    reduction = dict(producer, op="tt.reduce", unary_facts={a: facts, b: dict(facts, reduction_local_slots=2,
                                                                            reduction_wave_slots=1)})
    return dict(ops={"p": producer, "r": reduction}, groups=[edge, result],
                types={3: f"tensor<16xf16, #ttg.slice<{{dim = {axis}, parent = {a}}}>>"}), b


@pytest.mark.parametrize("axis", [0, 1])
def test_local_proposal(axis):
    c, label = example(axis)
    before = deepcopy(c)
    assert proposal(c) == dict(p=label, r=label)
    assert before == c


@pytest.mark.parametrize("fault", ["atom", "dot", "copies", "shared", "traffic", "order", "owner", "legal", "path"])
def test_unsupported_proposal(fault):
    c, label = example(1)
    edge = c["groups"][0]
    if fault in ("atom", "dot"):
        c["ops"]["later"] = {"op": "tt.dot" if fault == "dot" else "tt.atomic_rmw"}
    if fault == "copies":
        c["ops"]["r"]["unary_facts"][label]["distinct_wave_slots"] = 2
    if fault == "shared":
        edge["uses"].append(dict(op="other"))
    if fault == "traffic":
        c["ops"]["r"]["unary_facts"][label]["register_slots"] = 8
    if fault == "order":
        c["ops"]["r"]["unary_facts"][label]["reduction_lane_slots"] = 16
    if fault == "owner":
        edge["uses"][0]["port"][label] = 5
    if fault == "legal":
        c["ops"]["p"]["legal"] = []
    if fault == "path":
        c["ops"]["p"]["op"] = "tt.load"
    assert not proposal(c)


def run_pool(ids, limit):
    rows = [dict(early_sha256=str(k), proposal_role="t0" if not k else "price-topk") for k in range(3)]
    rows.append(dict(early_sha256="extra", proposal_role="wave-local-reduction"))
    seen = []

    def norm(row):
        source = row["early_sha256"]
        seen.append(source)
        return ids[source]

    kept, audit = _ttgir_members(4, rows, norm, limit)
    return kept, audit, seen


def test_spare_slot_and_existing_prefix():
    ids = {"0": "a", "1": "b", "2": "c", "extra": "d"}
    _, audit, seen = run_pool(ids, 2)
    assert seen == ["0", "1", "2"] and not any(x.get("local_reduction") for x in audit)
    ids["2"] = "b"
    kept, audit, seen = run_pool(ids, 2)
    assert len(kept) == 3 and audit[-1]["local_reduction"] and audit[-1]["trial"] == 2
    ids["extra"] = "b"
    kept, audit, seen = run_pool(ids, 2)
    assert len(kept) == 2 and "trial" not in audit[-1]


def test_change_only_wave_ownership(monkeypatch):
    site = dict(operation="tt.reduce", axis=0, axis_elements=64, axis_groups=16, lane_axis_rank=5,
                warp_axis_rank=1, register_axis_rank=0)
    new = dict(site, warp_axis_rank=0, register_axis_rank=1)
    other = dict(new, axis=1)
    row = [("arith.maxnumf", True), ("arith.minnumf", True)]
    pair = {"a": ([site, other], row, ["store"]), "b": ([new, other.copy()], row, ["store"])}
    monkeypatch.setattr(model, "_sites", lambda m, _: pair[m])
    model.check_rewrite("a", "b", None)
    for body in [("arith.addf", True), ("arith.maxnumf", False), ("arith.minimumf", True)]:
        row[0] = body
        with pytest.raises(ValueError):
            model.check_rewrite("a", "b", None)
    row[0] = ("arith.maxnumf", True)
    for edit in [dict(axis=1), dict(lane_axis_rank=4), dict(register_axis_rank=0), dict(warp_axis_rank=2)]:
        pair["b"][0][0] = dict(new, **edit)
        with pytest.raises(ValueError):
            model.check_rewrite("a", "b", None)
    pair["b"][0][0] = new
    pair["b"][0][1]["register_axis_rank"] += 1
    with pytest.raises(ValueError):
        model.check_rewrite("a", "b", None)


def work():
    left = dict(width=4, program=[], totals=[64, 4, 8, 16, 12, 2, 1, 4, 8, 4, 8], regions={"r": {}})
    right = dict(left, totals=[64, 4, 8, 15, 11, 0, 0, 0, 0, 0, 0])
    common = (0, 128, 24, (32,), "arith.maxnumf")
    a = dict(memory=[("load", 32, False)], stores="write", total_barriers=3, waves=[8, 4], words=[32, 44],
             cost=[120, 150], domain=[common + (1, (1, 5))])
    b = dict(a, total_barriers=1, cost=[80, 100], domain=[common + (0, ())])
    return left, right, a, b


def test_paired_endpoints():
    left, right, a, b = work()
    proof = model.compare(left, right, a, b)
    assert proof["mean"] == 1.5 and proof["minimum"] == 1.2
    # A good midpoint alone cannot release a layout.
    b["cost"] = [64, 112]
    with pytest.raises(ValueError, match="margin"):
        model.compare(left, right, a, b)


@pytest.mark.parametrize("edit", [dict(words=[31, 45]), dict(waves=[4, 8]), dict(memory=[]),
                                  dict(total_barriers=3), dict(stores="other"), dict(domain=[]),
                                  dict(cost=[0, 90]), dict(cost=[80, float("nan")])])
def test_resource_and_output_guards(edit):
    l, r, a, b = work()
    with pytest.raises(ValueError):
        model.compare(l, r, a, b | edit)


@pytest.mark.parametrize("counter", range(11))
def test_growth_of_a_physical_term_is_not_paid_by_others(counter):
    l, r, a, b = work()
    r["totals"][counter] = l["totals"][counter] + 1
    with pytest.raises(ValueError):
        model.compare(l, r, a, b)


def test_only_previous_nonmatrix_head_can_grant_a_retry(monkeypatch):
    l, r, a, b = work()
    opts = SimpleNamespace(num_warps=2)
    head = dict(source=width.POLICY, num_warps=4, trial=0, admitted=True, baseline_normal_sha256="orig",
                width_reference_abi="start", width_candidate_abi="unchanged")
    trial = dict(num_warps=4, trial=3, source=nm.RESOURCE_ADMISSION_SOURCE, admitted=False, evidence_sources=[],
                 materialized_input_sha256="material", resource_rejections=[nm.RESOURCE_CTA_DEMAND_INCREASE],
                 rejection=nm.RESOURCE_CTA_DEMAND_INCREASE)
    pool = dict(decisions=[head, trial], admitted=[head], reference_identity={}, uncovered=[])
    report = {"width_cost": dict(reference=dict(normal_with_abi_sha256="start"), candidates=[
        dict(num_warps=4, trial=0, admitted=True, inventory=dict(l, normal_with_abi_sha256="unchanged"))],
        nonmatrix_review=dict(checks=[dict(accepted=True, num_warps=4, candidate=a)]))}
    args = (report, {(4, 3)}, opts, [1], None, None, None)
    monkeypatch.setattr(model, "physical_profile", lambda _: {})
    monkeypatch.setattr(width, "_observe", lambda *_: dict(r, _nonmatrix=(), normal_sha256="new",
                                                         normal_with_abi_sha256="newabi"))
    monkeypatch.setattr(nm, "observe", lambda *_: b)
    assert model.refine(pool, [], *args) is pool
    assert model.refine(pool, [dict(head, trial=1)], *args) is pool
    assert model.refine(pool, [dict(head, width_candidate_abi="bad")], *args) is pool
    opts.num_warps = 8
    assert model.refine(pool, [head], *args) is pool
    opts.num_warps = 2
    assert not nm._eligible(trial)
    out = model.refine(pool, [head], *args)
    assert out["admitted"][1:] == [head] and out["admitted"][0]["width_candidate_abi"] == "newabi"
    assert not trial["admitted"]
    trial["resource_rejections"].append("lost-issue-partitions")
    assert model.refine(pool, [head], *args) is pool


def test_cache_flag(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    from triton.runtime._layout_model_context import bind_context
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    default = backend.parse_options(opts.copy())
    assert default.layout_analytic_local_reduction and default.layout_analytic_wave_risk == "reserve-service"
    disabled = backend.parse_options(dict(opts, layout_analytic_local_reduction=False))
    assert not disabled.layout_analytic_local_reduction and default.hash() != disabled.hash()
    assert not backend.parse_options(dict(opts, layout_analytic_width_nonmatrix=False)).layout_analytic_local_reduction
    assert not backend.parse_options({}).layout_analytic_local_reduction
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_local_reduction=1))
