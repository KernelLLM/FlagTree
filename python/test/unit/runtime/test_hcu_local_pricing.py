"""Invariant checks for the opt-in local price resolver."""
from copy import deepcopy
import json

import pytest

from triton.backends.hcu.layout_opt.config.analytic import price_inventory_mode
from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.local_pricing import RegionQuote, bind_instances
from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog, ResourceDemand, ServicePrice
from triton.backends.hcu.layout_opt.diagnostics.pricing import describe_pool
from triton.backends.hcu.layout_opt.diagnostics.semantic_probes import semantic_probe


KEY = "arith.andi|scalar:i1,scalar:i1->scalar:i1"
ANCHOR = "arith.addi|scalar:i32,scalar:i32->scalar:i32"
PROFILE = dict(hardware_profile=dict(wave_size=64), semantic_services={
    ANCHOR: dict(pipeline="scalar_alu", source="fixture", rate_elements_per_ns_cu=32, latency_ns=3,
                 status="measured")
})
CATALOG = ServiceCatalog(PROFILE)
REGION = ServicePrice("bounded", "fixture", latency_bounds_ns=(3, 6))


def trace():
    nodes = [dict(cta=0, index=i, operation=i % 2, scene=i // 2, dependencies=[i - 1] if i else [],
                  lookups=[k], proofs=[]) for i, k in enumerate((0, 1, 1, 0))]
    return dict(lookups=[dict(table="semantic_services", keys=[k], missing=k == KEY)
                         for k in (ANCHOR, KEY)], instances=nodes, proof_failures=[], complete=True)


def bind(raw, *regions):
    return bind_instances(raw, ("known", "gap"), CATALOG, supplement=semantic_probe,
                          region_provider=lambda *_: regions)


def events(raw, *regions):
    return bind(raw, *regions)["templates"][0]["events"]


def test_local_probe_preserves_native_inventory_and_production_receipt(monkeypatch):
    monkeypatch.setenv("FLAGTREE_EARLY_ANALYTIC_COLLECT_PRICE_KEYS", "local")
    assert price_inventory_mode() == "local"
    payload = json.dumps(PROFILE)
    raw = dict(trace(), profile_sha256=digest(payload))
    original = deepcopy(raw)
    row = dict(num_warps=4, trial=1, input_sha256="input", scenarios=[raw])
    result = describe_pool([row], [(payload, digest(payload), "test")])
    scenario = result["candidates"][0]["scenarios"][0]
    assert raw == original and scenario["status"] == "missing"
    assert len(scenario["gaps"]) == 1
    assert scenario["bindings"]["states"] == dict(referenced=2, supplemented=2)
    assert "predicted_ns" not in scenario["bindings"]
    for i, event in enumerate(events(raw)):
        assert event["covered_operations"] == [i]
        term, = event["services"]
        if i in (1, 2):
            assert term["fallback"]["latency_bounds_ns"] == (3, 6)
            assert term["fallback"]["demands"][0]["interval_bounds_ns"] == (2, 4)
            assert term["fallback"]["dependencies"] == (i - 1,)
        else:
            assert term == {"service": "known", "lookup": 0}


def test_multi_instance_region_rewires_all_consumers():
    raw = trace()
    raw["instances"][3]["dependencies"] = [1, 2]
    a, b, c = events(raw, RegionQuote(1, 2, REGION))
    assert b["covered_operations"] == [1, 2] and b["region"]["dependencies"] == (0,)
    assert c["dependencies"] == [1] and b["state"] == "region"


def test_joint_divrem_is_one_owner():
    r = trace()
    r["instances"][1].update(lookups=[], joint_with=0)
    a, b, c = events(r)
    assert a["covered_operations"] == [0, 1] and b["dependencies"] == [0]
    with pytest.raises(ValueError, match="splits"):
        bind(r, RegionQuote(1, 2, REGION))


def test_ctas_are_separate():
    r = trace()
    r["instances"] += [dict(n, cta=7) for n in r["instances"]]
    assert [t["cta"] for t in bind(r)["templates"]] == [0, 7]
    assert bind(r)["states"]["supplemented"] == 4


@pytest.mark.parametrize("a,z", [(0, 2), (1, 3), (2, 1), (-1, 0), (0, 4)])
def test_bad_or_already_priced_region(a, z):
    with pytest.raises(ValueError):
        bind(trace(), RegionQuote(a, z, REGION))


def test_proofs_and_unbound_services_stay_visible():
    r = trace()
    r["proof_failures"] = [dict(reason="unresolved memory access")]
    r["instances"][1]["proofs"] = [0]
    assert bind(r)["status"] == "proof_blocked"
    assert events(r)[1]["unresolved"] == [1] and events(r)[2]["state"] == "supplemented"
    with pytest.raises(ValueError, match="proof"):
        bind(r, RegionQuote(1, 2, REGION))
    r["complete"] = False
    r["instances"] = []
    assert bind(r)["status"] == "walk_incomplete" and bind(r)["unbound_lookups"] == [0, 1]


def test_no_fake_fallback_or_double_charge():
    r = trace()
    with pytest.raises(ValueError, match="overlapping"):
        bind(r, RegionQuote(1, 2, REGION), RegionQuote(2, 2, REGION))
    r["lookups"][1]["keys"] = ["unknown"]
    assert bind(r)["states"] == dict(referenced=2, unresolved=2)
    r["instances"][1]["lookups"] = []
    assert events(r)[1]["state"] == "opaque"
    r["instances"][1]["view"] = True
    assert events(r)[1]["state"] == "view"


@pytest.mark.parametrize("change", [dict(dependencies=[2]), dict(lookups=[-1]), dict(index=5), dict(proofs=[0]),
                                    dict(joint_with=1), dict(view=True)])
def test_invalid_instance(change):
    r = trace()
    r["instances"][1].update(change)
    with pytest.raises(ValueError):
        bind(r)


def test_resource_bounds_are_checked():
    with pytest.raises(ValueError):
        ResourceDemand("alu", "cu", 2, "wave_group", (3, 4))


def test_trace_limit_keeps_complete_inventory_and_never_claims_complete_ownership():
    raw = trace()
    raw.update(instances=raw["instances"][:1], instances_truncated=True)
    result = bind(raw)
    assert result["instances_truncated"] and result["status"] == "trace_truncated"
    assert result["unbound_lookups"] == [1] and raw["complete"]
    raw["proof_failures"] = [dict(reason="late proof")]
    assert bind(raw)["status"] == "proof_blocked" and bind(raw)["instances_truncated"]
