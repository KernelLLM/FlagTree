"""Normal matrix conversion work, paired service, and invariants on the existing width winner."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_matrix_conversion as model
from triton.backends.hcu.layout_wave_cost import (
    RESOURCE_ADMISSION_SOURCE, RESOURCE_ENVELOPE_REGRESSION, RESOURCE_LOST_ISSUE_PARTITIONS, RESOURCE_UNPRICED_WORK,
)
from triton.backends.hcu.layout_wave_decision import resolve_wave
from triton.backends.hcu.layout_wave_risk import RESERVE, filter_queue


def facts(side):
    other = "rhs" if side == "lhs" else "lhs"
    dot = dict(available=True, warps_per_cta=8, service="f16_f32_16x16x16",
               lhs_shape=[16, 32], rhs_shape=[32, 16], matrix_warps_per_cta=[2, 4],
               lhs_elements_per_lane=4, rhs_elements_per_lane=2)
    path = {side: {"chain": [{"operation": "tt.trans"}, {"operation": "tt.fp_to_fp"}]},
            other: {"chain": [{"operation": "tt.load"}]}}
    return dict(available=True, complete=True, input_unchanged=True, dots=[dot, deepcopy(dot)],
                operand_paths=[path, deepcopy(path)])


@pytest.mark.parametrize("side,copies", [("lhs", 4), ("rhs", 2)])
def test_unrolled_dot_reuses_one_invariant_conversion(side, copies):
    assert model._operand(facts(side), 8, 64) == (side, 512, copies, 8 * copies)


@pytest.mark.parametrize("fault", ["length", "alias", "count", "tile", "map", "type", "two", "none", "bad"])
def test_unproved_conversions(fault):
    a = facts("lhs")
    dot = a["dots"][-1]
    paths = a["operand_paths"]
    cast = paths[1]["lhs"]["chain"]
    if fault == "length":
        paths.pop()
    elif fault == "alias":
        cast.insert(0, {"operation": "ttg.convert_layout"})
    elif fault == "count":
        dot["lhs_elements_per_lane"] += 1
    elif fault == "tile":
        dot["matrix_warps_per_cta"] = [2, 4, 1]
    elif fault == "map":
        dot.update(lhs_elements_per_lane=2, matrix_warps_per_cta=[4, 2])
    elif fault == "type":
        dot["service"] = "i8_i32"
    elif fault == "two":
        paths[1]["rhs"]["chain"] = cast
    elif fault == "none":
        cast.pop()
    else:
        cast.append({"operation": "tt.fp_to_fp"})
    with pytest.raises(ValueError):
        model._operand(a, 8, 64)


def test_cta_releases_are_not_charged_twice():
    op = dict(operation=2, transport_kind="explicit-local", dependency_mode="cta-write-before-read",
              dependency_group=0, read=True)
    proof = dict(normal_sha256="s", allocated_shared_bytes=16,
                 fences=[dict(site=i, inserted=i > 1) for i in range(1, 5)])
    arm = dict(normal_sha256="s", normal_shared_bytes=16, closure={
        "operations": [dict(op, operation=1, read=False), op],
        "conversion_routes": [dict(requires_lds=True, cta_barriers=2)]})
    assert model._fences(arm, proof) == (2, 5)
    proof["fences"][1]["inserted"] = False
    with pytest.raises(ValueError):
        model._fences(arm, proof)
    proof["normal_sha256"] = "other"
    with pytest.raises(ValueError):
        model._fences(arm, proof)


def arm(copies, credit):
    p = dict(global_wave_packets=12, global_payload_bytes=256, duplicate_read_bytes=8, valu_ns_cu=credit)
    r = dict(active_matrix_waves=8, peak_words_per_lane=(100, 200), maximum_accumulator_elements=64,
             maximum_operand_elements=(12, 32), overflow_words_per_lane=(0, 0))
    raw = dict(physical_regions={"body": p}, width=8, grid_ctas=1, register_pressure=r, resident_cta_limit=2,
               normal_shared_bytes=256, dot_regions={"body": []})
    return dict(operand=("lhs", 512, copies, copies * 8), region="body", desc=[], arm=raw,
                fences=(1, 3), stores=[1], reductions=[])


@pytest.mark.parametrize("fault", ["unique", "vm", "fences", "regs", "mmac", "cta", "stores", "reduce", "copies"])
def test_same_width_guards(fault):
    a, b = arm(4, 12), arm(2, 15)
    raw = b["arm"]
    if fault == "unique":
        raw["physical_regions"]["body"]["duplicate_read_bytes"] += 1
    elif fault == "vm":
        raw["physical_regions"]["body"]["global_wave_packets"] += 1
    elif fault == "fences":
        b["fences"] = (2, 4)
    elif fault == "regs":
        raw["register_pressure"]["peak_words_per_lane"] = (80, 201)
    elif fault == "mmac":
        raw["register_pressure"]["active_matrix_waves"] = 1
    elif fault == "cta":
        raw["grid_ctas"] = 2
    elif fault == "stores":
        b["stores"] = [0]
    elif fault == "reduce":
        b["reductions"] = [0]
    else:
        b["operand"] = a["operand"]
    with pytest.raises(ValueError):
        model._relative(a, b, {"partitions": 4})


def test_tariff_credit_is_incremental_and_admission_is_paired(monkeypatch):
    a, b = arm(4, 12), arm(2, 15)
    profile = dict(partitions=4, caps=dict(wave_size=64, compute_units=64),
                   parameters=dict(local_compute_rate=64, barrier_latency=7))
    calls = []

    def price(row, p, count, memory, schedule, *, spill_mode):
        v = row["physical_regions"]["body"]["valu_ns_cu"]
        calls.append((v, count, memory, schedule, spill_mode))
        return {"body": (v, v)}

    monkeypatch.setattr(model, "price_normal_regions", price)
    monkeypatch.setattr(model, "_supported_spill_modes", lambda *_: ("none", "packed"))
    result = model.compare(a, b, profile)
    assert len(calls) == 2 * 2 * 3 * 2 * 2 * 2
    assert {item[0] for item in calls} == {12 + 15 * 32, 12 + 23 * 32, 15 + 15 * 16, 15 + 23 * 16}
    assert result["mean"] == pytest.approx((12 + 19 * 32 + 7) / (15 + 19 * 16 + 7))
    assert result["minimum"] == pytest.approx((12 + 15 * 32 + 7) / (15 + 15 * 16 + 7))
    assert a["arm"]["physical_regions"]["body"]["valu_ns_cu"] == 12
    # The midpoint would still pass, but the low endpoint loses its margin.
    b["arm"]["physical_regions"]["body"]["valu_ns_cu"] = 220
    with pytest.raises(ValueError, match="margin"):
        model.compare(a, b, profile)


def pool():
    head = dict(source=model.WIDTH, trial=0, num_warps=8, width_candidate_abi="aba",
                normal_projection_sha256="na", width_reference_abi="std", baseline_normal_sha256="orig")
    peer = dict(source=RESOURCE_ADMISSION_SOURCE, trial=1, num_warps=8, admitted=False, comparable=True,
                blocked=True, rejection=RESOURCE_ENVELOPE_REGRESSION, evidence_sources=[RESOURCE_ADMISSION_SOURCE],
                resource_rejections=[RESOURCE_UNPRICED_WORK, RESOURCE_ENVELOPE_REGRESSION],
                materialized_input_sha256="m")
    return dict(decisions=[head, peer], admitted=[head], reference_identity={}, uncovered=[])


@pytest.mark.parametrize("fault", ["available", "capacity", "other", "priced"])
def test_unpriced_dot_is_required(fault):
    item = pool()["decisions"][1]
    if fault == "capacity":
        item["resource_rejections"].append(RESOURCE_LOST_ISSUE_PARTITIONS)
    if fault == "other":
        item["source"] = "unified-event-calendar"
    if fault == "priced":
        item["resource_rejections"].remove(RESOURCE_UNPRICED_WORK)
    assert model._eligible(item) == (fault == "available")


def test_refine_after_admission_preserves_failover_and_reserve(monkeypatch):
    p = pool()
    saved = deepcopy(p)
    report = {}
    opts = SimpleNamespace(num_warps=4, arch="gfx936")
    monkeypatch.setattr(model, "physical_profile", lambda _: {})

    def observe(row, *_):
        x = "b" if row["trial"] else "a"
        return dict(identity=dict(normal_sha256="n" + x, normal_with_abi_sha256="ab" + x))

    monkeypatch.setattr(model, "_observe", observe)
    def paired_price(*args, admission):
        assert admission == model.DEFAULT_ADMISSION  # legacy mode
        return dict(minimum=1.12, mean=1.16)

    monkeypatch.setattr(model, "compare", paired_price)
    args = (report, {(8, 1)}, opts, [1], None, None, None)
    assert model.refine(p, [], *args) is p
    assert model.refine(p, [dict(p["admitted"][0], width_candidate_abi="bad")], *args) is p
    assert model.refine(p, [dict(p["admitted"][0], trial=4)], *args) is p
    opts.num_warps = 8
    assert model.refine(p, p["admitted"], *args) is p
    opts.num_warps = 4
    out = model.refine(p, p["admitted"], *args)
    assert p == saved and report["matrix_conversion"]["winner"] == (8, 1)
    q = out["admitted"]
    assert q[0]["width_candidate_abi"] == "abb" and q[1:] == p["admitted"]
    assert filter_queue(q, {(8, 1): dict(physical_guard=RESERVE)}, {}, "reserve-service")[0] == q[1:]
    seen = []

    def attempt(item):
        seen.append((item.key, item.normal_sha))
        return "ok" if len(seen) == 2 else None

    assert resolve_wave(q, None, None, attempt) == ("ok", None)
    assert seen == [((8, 1), "nb"), ((8, 0), "na")]


def test_switch_is_independent_and_inactive_for_ordinary_jit(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend, hcu
    from triton.runtime._layout_model_context import bind_context
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    enabled = backend.parse_options(dict(opts))
    assert enabled.layout_analytic_matrix_conversion == hasattr(hcu.passes.ttgpuir, "matrix_conversion_warp_splits")
    assert enabled.layout_analytic_wave_risk == "reserve-service"
    off = backend.parse_options(dict(opts, layout_analytic_matrix_conversion=False))
    assert not off.layout_analytic_matrix_conversion and off.layout_analytic_lane_locality
    assert not backend.parse_options({}).layout_analytic_matrix_conversion
    assert not backend.parse_options(dict(opts, layout_analytic_width_cost=False)).layout_analytic_matrix_conversion
    if enabled.layout_analytic_matrix_conversion:
        assert enabled.hash() != off.hash()
    with pytest.raises(ValueError):
        backend.parse_options(dict(opts, layout_analytic_matrix_conversion="yes"))
