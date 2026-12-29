"""Agreement of native local terms with the typed service catalog."""
import pytest

from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
from triton.backends.hcu.layout_opt.diagnostics.pricing import describe_pool
from triton.backends.hcu.layout_opt.core.identity import digest

import json


def substitution():
    anchor = dict(pipeline="valu", rate_elements_per_ns_cu=16, latency_ns=2,
                  source="independent measurements", status="measured")
    profile = dict(hardware_profile=dict(wave_size=64, target="gfx936", resources=dict(compute_units=dict(value=80))),
                   semantic_local_pricing="gfx936-wave64-v1", semantic_services={"known": anchor},
                   compute_partitioning=dict(count=4, pipelines=["valu"]))
    terms = dict(key="missing", waves_per_cta=4, rule="pair", source="gfx936-wave64-v1: pair",
                 anchor_keys=["known"], anchor_status=["measured"], anchor_sources=[anchor["source"]],
                 evidence="assumption", pipeline="valu", scope="partition", unit="wave_group",
                 latency_ns=4, latency_factor=2, issue_factor=2, independent_words=False, interval_ns=32, rate_elements_per_ns_cu=8)
    lookup = dict(table="semantic_local_pricing", keys=["missing"], missing=False, witness=dict(local_price=terms))
    return profile, lookup, terms


def test_checked_semantic_terms_are_local():
    profile, lookup, terms = substitution()
    catalog = ServiceCatalog(profile)
    price = catalog.quote(lookup)
    assert price.evidence == "assumption" and price.latency_ns == 4
    assert price.demands[0].interval_ns == 32 and price.demands[0].scope == "partition"
    assert catalog.semantic("known").demands[0].interval_ns == 16
    assert catalog.semantic("missing").evidence == "unknown"
    profile["semantic_services"]["missing"] = profile["semantic_services"]["known"]
    with pytest.raises(ValueError):
        ServiceCatalog(profile).quote(lookup)


@pytest.mark.parametrize("field, value", [
    ("independent_words", 1), ("latency_factor", 2.0), ("issue_factor", True),
    ("key", "different"), ("waves_per_cta", True), ("pipeline", "other"), ("interval_ns", 8),
    ("unit", "ns"), ("scope", "cu"), ("latency_factor", 0), ("latency_ns", 3),
    ("anchor_keys", []), ("anchor_status", ["assumption"]), ("anchor_sources", ["unverified"]),
    ("issue_factor", 4), ("rate_elements_per_ns_cu", float("nan")), ("evidence", "measured"),
])
def test_invalid_substitution(field, value):
    profile, lookup, terms = substitution()
    terms[field] = value
    with pytest.raises(ValueError):
        ServiceCatalog(profile).quote(lookup)


def test_different_local_receipts_do_not_alias():
    profile, lookup, terms = substitution()
    payload = json.dumps(profile)
    sha = digest(payload)
    variants = [lookup, dict(lookup, witness=dict(local_price=dict(terms, waves_per_cta=8)))]
    inventory = [dict(num_warps=q["witness"]["local_price"]["waves_per_cta"], trial=0, input_sha256="a",
                      scenarios=[dict(profile_sha256=sha, lookups=[q], complete=True, proof_failures=[])])
                 for q in variants]
    result = describe_pool(inventory, [(payload, sha, "test")])
    assert len(result["services"]) == 2


def test_independent_words_issue_separately():
    profile, lookup, terms = substitution()
    terms.update(independent_words=True, latency_factor=1, latency_ns=18)
    assert ServiceCatalog(profile).quote(lookup).latency_ns == 18
    terms.update(latency_ns=2)
    with pytest.raises(ValueError):
        ServiceCatalog(profile).quote(lookup)
