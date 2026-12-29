from copy import deepcopy
import json
from types import SimpleNamespace

import pytest


loop = pytest.importorskip("triton.backends.hcu.layout_loop_exchange")
fallback = pytest.importorskip("triton.backends.hcu.layout_collective_fallback")


def reduction(count, cross=True):
    return dict(operation_name="tt.reduce", axis=1, payload_and_storage_bits=[32], cross_warp=cross,
                frequency=count, frequency_available=True, geometry_available=True, available=True,
                lowering_path="HCU-generic-cross-warp" if cross else "HCU-warp-only-no-shared",
                per_invocation={loop.SYNC_SITES: 2 if cross else 0},
                frequency_weighted={loop.SYNC_SITES: 2 * count if cross else 0})


def arm(sites, *, projected, legacy, base=(100, 200), floor=(100, 200), other_sync=0):
    nominal, repeated = floor
    cross_count = sum(site["frequency"] for site in sites if site["cross_warp"])
    work = dict(available=True, execution_context_sha256="context", service_demand_ns=nominal, eight_trip_demand_ns=repeated,
                wave_exposure=dict(base_method="hcu-early-service-demand-v1", base_service_demand_ns=base[0],
                                   base_eight_trip_demand_ns=base[1], dependency_window_ns=10,
                                   optimistic_resident_ctas_per_cu=8),
                physical_wave_work=dict(method="hcu-early-physical-wave-work-v1"))
    for field, unit in (("per_cta", 3), ("eight_trip_per_cta", 4)):
        work[field] = dict(barriers=legacy+other_sync, global_payload_bytes=10, compute_service_ns_cu=10,
                           lds_bytes=legacy, vmem_wave_packets=10+legacy)
        work["physical_wave_work"][field] = dict(cta_barriers=projected+other_sync, cross_wave_reduce_invocations=cross_count,
                                                 projected_services_ns=dict(cta_sync=(projected+other_sync)*unit))
    values = {loop.SYNC_SITES: projected, "collective_shared_read_active_warp_issues": projected,
              "collective_shared_write_active_warp_issues": projected}
    return dict(plan=dict(available=True, operations=sites, values=values), work=work, warps=4, grid=[320, 1, 1])


def test_replaces_repeated_sync_and_preserves_independent_floors():
    ref = arm([reduction(2), reduction(3), reduction(1)], projected=12, legacy=6, base=(100, 200),
              floor=(115, 300), other_sync=7)
    old = deepcopy(ref)
    nominal, eight = loop.synchronization_prices(ref)
    assert nominal == dict(scenario="nominal", legacy_sync_per_cta=13, corrected_sync_per_cta=18,
                           existing_other_sync_per_cta=8, missing_sync_per_cta=5, added_sync_ns=15,
                           raw_legacy_ns=100, legacy_ns=115, corrected_ns=115)
    assert eight["added_sync_ns"] == 20 and eight["corrected_ns"] == 300
    assert ref == old


def test_both_arms_use_paired_corrected_prices():
    ref = arm([reduction(4), reduction(6)], projected=20, legacy=10)
    candidate = arm([reduction(4, False), reduction(6)], projected=12, legacy=6)
    metrics, price = loop.price_repeated_exchange(candidate, ref)
    assert metrics["possible_without_pressure"]
    assert metrics["service_prices_ns"]["reference"] == {"nominal":130, "eight-trip":240}
    assert metrics["service_prices_ns"]["candidate"] == {"nominal":118, "eight-trip":224}
    assert list(dict(price.scenario_speedups).values()) == metrics["predicted"] == [130 / 118, 240 / 224]


@pytest.mark.parametrize("bad", ["already-counted", "aggregate", "frequency", "missing", "invalid-price", "invalid-floor"])
def test_uncertain_sync_keeps_both_legacy_prices(bad):
    reference = arm([reduction(4), reduction(6)], projected=20, legacy=10)
    candidate = arm([reduction(4, False), reduction(6)], projected=12, legacy=6)
    work = candidate["work"]
    if bad == "already-counted":
        work["per_cta"]["barriers"] = 12
    elif bad == "aggregate":
        work["physical_wave_work"]["eight_trip_per_cta"]["cta_barriers"] += 1
    elif bad == "frequency":
        candidate["plan"]["operations"][-1]["frequency_available"] = False
    elif bad == "missing":
        del work["physical_wave_work"]["eight_trip_per_cta"]
    elif bad == "invalid-price":
        work["physical_wave_work"]["per_cta"]["projected_services_ns"]["cta_sync"] = float("nan")
    elif bad == "invalid-floor":
        work["wave_exposure"]["base_service_demand_ns"] = 110
    price, quote = loop.compare_services(candidate, reference, 1.02)
    assert not price.qualifies and price.minimum_speedup == 1
    assert quote["synchronization_unavailable"] == ["candidate"]
    assert quote["reference"] == quote["candidate"] == {"nominal":100, "eight-trip":200}


def test_synchronization_cannot_bypass_existing_guards():
    baseline = arm([reduction(5)], projected=10, legacy=5)
    retained = arm([reduction(5)], projected=10, legacy=5)
    metrics, price = loop.price_repeated_exchange(retained, baseline)
    assert price is None and "removed shared stage" in metrics["reason"]
    candidate = arm([reduction(5, False)], projected=0, legacy=0)
    candidate["work"]["per_cta"]["vmem_wave_packets"] = 100
    metrics, price = loop.price_repeated_exchange(candidate, baseline)
    assert price.qualifies and not metrics["possible_without_pressure"]
    assert metrics["reason"] == "whole-CTA exchange or issue demand does not fall"
    candidate["work"]["per_cta"]["vmem_wave_packets"] = 0
    candidate["work"]["wave_exposure"]["dependency_window_ns"] = 11
    metrics, price = loop.price_repeated_exchange(candidate, baseline)
    assert price.qualifies and not metrics["possible_without_pressure"]
    assert metrics["reason"] == "longer dependency window"


@pytest.mark.parametrize("count", [None, float("nan"), float("inf"), "5", True, 2.5])
def test_complete_repeated_site_cannot_mask_an_unproved_collective(count):
    default = arm([reduction(5), reduction(6)], projected=22, legacy=11)
    candidate = arm([reduction(5, False), reduction(6, False)], projected=0, legacy=0)
    for arm_record in (default, candidate):
        arm_record["plan"]["operations"][-1]["frequency"] = count
    metrics, price = loop.price_repeated_exchange(candidate, default)
    assert not metrics["possible_without_pressure"] and price is None
    assert metrics["reason"] == "collective execution frequency is unavailable"


def test_unpriced_or_malformed_work_is_never_admitted():
    default = arm([reduction(5)], projected=10, legacy=5)
    candidate = arm([reduction(5, False)], projected=0, legacy=0)
    candidate["work"]["eight_trip_demand_ns"] = None
    metrics, price = loop.price_repeated_exchange(candidate, default)
    assert not metrics["possible_without_pressure"] and not price.comparable
    assert metrics["reason"] == "structural service unavailable"
    candidate["work"]["eight_trip_demand_ns"] = 200
    candidate["work"]["eight_trip_per_cta"]["compute_service_ns_cu"] = float("inf")
    metrics, price = loop.price_repeated_exchange(candidate, default)
    assert not metrics["possible_without_pressure"] and price.qualifies
    assert metrics["reason"] == "whole-CTA exchange or issue demand is unavailable"


def test_actual_collective_queue_uses_the_same_pair_as_the_loop_guard(monkeypatch):
    from hashlib import sha256
    from triton._C.libtriton import hcu
    from triton.backends.hcu import layout_sector_search

    default, reduced = arm([reduction(5)], projected=10, legacy=5), arm([reduction(5, False)], projected=0, legacy=0)
    records = {"default":default, "candidate":reduced}
    as_json = lambda item: json.dumps(item)
    fake = lambda module, field: as_json(records[module.str_nodebug()][field])
    monkeypatch.setattr(layout_sector_search, "project", lambda *_: None)
    monkeypatch.setattr(hcu, "early_collective_supply_facts", lambda _: as_json(dict(collective_sites=[dict(operation="tt.reduce", axis=1)])))
    monkeypatch.setattr(hcu, "analyze_current_layout_collective_facts", lambda module, _: fake(module, "plan"))
    monkeypatch.setattr(hcu, "projected_structural_service", lambda module, *_: fake(module, "work"))
    monkeypatch.setattr(hcu, "early_wave_supply_resources", lambda module: as_json(dict(
        input_sha256=sha256(module.str_nodebug().encode()).hexdigest())))
    monkeypatch.setattr(loop, "apply_capacity", lambda metrics, *_: dict(metrics, qualified=True))
    resources = dict(hardware_profile=dict(resources={}, wave_size=64), compute_partitioning=dict(count=4))
    options = SimpleNamespace(layout_execution_context="context")
    rows = [dict(num_warps=width, trial=0, materialized_input_sha256=sha256(name.encode()).hexdigest())
            for width, name in ((4,"default"),(1,"candidate"))]
    def load(width, _):
        return SimpleNamespace(str_nodebug=lambda: "default" if width == 4 else "candidate"), options

    _, evidence = fallback.choose(rows, 4, [320,1,1], as_json(resources), load, loop_exchange=True, collect_admission=True)
    detail, = evidence["admission"]
    assert detail["admitted"]
    assert detail["conservative_speedup"] == pytest.approx(1.10)
    assert detail["scenario_speedups"] == {"nominal":1.15, "eight-trip":1.10}
    # The same proof also gates the pre-existing supplemental R17 queue.
    pick, _ = fallback.choose(rows, 4, [320,1,1], as_json(resources), load, loop_exchange=True)
    assert pick == rows[1]
    compatibility = loop.compare(reduced, default, {})
    assert compatibility["qualified"] and compatibility["predicted"] == pytest.approx([1.15, 1.10])
