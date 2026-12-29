"""Local reuse of a complete schedule under an unused LDS tariff.

The native policy switch touches two resource families: layout LDS phases
and row reduction partial/merge phases. A successful legacy receipt reports
both. Without either phase the graph, edge times and price lookups do not
depend on this switch. Never extend this to failures or inferred absence.
"""
from copy import deepcopy
from ..core.profiles import is_preset_payload
from ..core.receipts import _fingerprint


def aliases(profiles):
    """Match byte-identical in-process presets except the accounting flag."""
    key = '"layout_exchange_capacity_accounting":'
    legacy = key + '"legacy"'
    wave = key + '"wave-only"'
    preceding = {}
    result = {}
    for payload, sha, version in profiles:
        if not is_preset_payload(payload) or payload.count(key) != 1:
            continue
        if legacy in payload:
            preceding[(payload, version)] = sha
        elif wave in payload:
            source = preceding.get((payload.replace(wave, legacy), version))
            if source:
                result[sha] = source
    return result


def empty_accounting(raw, result):
    """Only the enumerated empty geometry proves an unused capacity tariff."""
    source = raw.get("layout_exchange_capacity_accounting") or {}
    proof = result.get("service_receipt") or {}
    exchange = proof.get("exchange") or {}
    if (raw.get("score_available") is True and not raw.get("failure")
            and raw.get("profile_payload_sha256") == result["profile_sha256"]
            and proof.get("status") == "scheduled" and result.get("predicted_ns") is not None
            and "calendar_demand_pruned" not in raw and "original_task_limit_failure" not in result
            and "row_reduction_capacity_accounting" not in raw
            and source.get("policy") == "legacy" and source.get("geometries") == []
            and source.get("unpriced_capacity_is_unknown") is True
            and exchange.get("proof_sha256") == _fingerprint(source)
            and exchange.get("scenario") == "legacy" and exchange.get("geometries") == 0
            and "schedule_reuse" not in result):
        return dict(source, policy="wave-only")
    return None


def transfer(source, sha, empty):
    """Rebind only the profile and empty policy ledger, retaining all checks."""
    result = deepcopy(source)
    result["profile_sha256"] = sha
    receipt = result["service_receipt"]
    receipt["profile_sha256"] = sha
    receipt["exchange"].update(scenario=empty["policy"], proof_sha256=_fingerprint(empty))
    return result


def consume(previous, key, scenario, binding):
    """Reconstruct only the unused accounting field of an identical graph."""
    import json

    if not previous or previous[:3] != (key, scenario, binding):
        return None
    _, _, _, text, empty = previous
    return dict(json.loads(text), profile_payload_sha256=scenario["profile_sha256"],
                layout_exchange_capacity_accounting=empty)
