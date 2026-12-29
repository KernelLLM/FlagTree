"""Service prices, native inventory contracts and diagnostic isolation."""

from copy import deepcopy
import json

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.pricing import ResourceDemand, ServiceCatalog, ServicePrice
from triton.backends.hcu.layout_opt.diagnostics.pricing import classify_failure, describe_pool


PROFILE = dict(hardware_profile=dict(wave_size=64), compute_partitioning=dict(pipelines=["valu"], count=4),
               semantic_services={
                   name: dict(pipeline=name, rate_elements_per_ns_cu=32, latency_ns=1,
                              source="test", status="assumption")
                   for name in ("scalar_alu", "valu")
               })


def lookup(name, missing=False):
    return dict(table="semantic_services", keys=[name], missing=missing, observations=4,
                witness=dict(operation=7))


def scenario(*lookups, complete=True, blocks=()):
    return dict(profile_sha256=digest(json.dumps(PROFILE)), complete=complete, lookups=list(lookups),
                proof_failures=[dict(reason=b) for b in blocks])


def describe(*scenarios):
    payload = json.dumps(PROFILE)
    rows = [dict(num_warps=2, trial=i, input_sha256=str(i), scenarios=[s]) for i, s in enumerate(scenarios)]
    original = deepcopy(rows)
    result = describe_pool(rows, [(payload, digest(payload), "test")])
    assert rows == original
    return result


def test_aggregate_rate_and_partition_interval():
    catalog = ServiceCatalog(PROFILE)
    assert catalog.quote(lookup("valu")).demands == (ResourceDemand("valu", "partition", 8, "wave_group"),)
    price = catalog.quote(lookup("scalar_alu"))
    assert price.demands == (ResourceDemand("scalar_alu", "cu", 2, "wave_group"),)
    assert price.latency_ns == 1 and price.evidence == "assumption"
    with pytest.raises(ValueError):
        catalog.quote(lookup("valu", True))


@pytest.mark.parametrize("fields", [
    dict(evidence="unknown", latency_ns=0), dict(evidence="bounded", latency_bounds_ns=(2, 1)),
    dict(evidence="measured", latency_ns=float("nan")), dict(evidence="measured", latency_ns=-1),
    dict(evidence="assumption", latency_ns=1, covered_operations=(3, 3)),
    dict(evidence="assumption", latency_ns=1, covered_operations=(3,), dependencies=(3,)),
])
def test_invalid_prices(fields):
    with pytest.raises(ValueError):
        ServicePrice(source="test", **fields)


def test_alternatives_count_once_and_keep_later_gaps():
    buffer = dict(table="buffer_concurrency.cases", keys=[dict(order="a"), dict(order="b")], missing=True)
    s = scenario(lookup("subi", True), lookup("valu"), buffer)
    report = describe(s, s, scenario(lookup("valu")))
    assert report["scenario_counts"] == {"missing": 2, "covered": 1}
    assert len(report["services"]) == 3
    result = report["candidates"][0]["scenarios"][0]
    assert result["gaps"] == [dict(kind="operation", lookup=0), dict(kind="service", lookup=2)]
    price = report["services"][result["services"][0]]["price"]
    assert price["evidence"] == "unknown" and price["latency_ns"] is None


def test_partial_is_distinct_from_complete_missing_and_not_a_price():
    s = scenario(lookup("subi", True), blocks=["unresolved memory access", "unknown reason"])
    report = describe(s, scenario(complete=False))
    assert report["scenario_counts"] == {"partial": 2}
    assert [g["kind"] for g in report["candidates"][0]["scenarios"][0]["gaps"]] == [
        "operation", "execution", "unclassified"]
    assert classify_failure("reduction requires a single input") == "implementation"
    assert classify_failure("service task budget exceeded") == "budget"
    assert classify_failure("current-attribute capacity unavailable") == "capacity"


def test_unverified_scenario_is_rejected():
    s = scenario()
    s["profile_sha256"] = "stale"
    with pytest.raises(ValueError, match="roster"):
        describe(s)


@pytest.mark.parametrize("value,expected", [("1", "1"), ("shadow", "shadow"), ("0", None), ("true", None)])
def test_inventory_mode(monkeypatch, value, expected):
    from triton.backends.hcu.layout_opt.config.analytic import price_inventory_mode

    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS", value)
    assert price_inventory_mode() == expected


def test_inventory_service_reference_is_not_an_inferred_time():
    item = dict(table="buffer_concurrency.cases", keys=[{"waves_per_cta": 4}], missing=False)
    doc = describe(scenario(item))
    service, = doc["services"].values()
    assert service["price"]["evidence"] == "native"
    assert service["price"]["latency_ns"] is None and service["keys"] == item["keys"]
