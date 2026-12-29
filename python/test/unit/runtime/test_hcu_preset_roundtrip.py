"""The preset shortcut is valid only for the exact bytes produced by the resolver."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json

import pytest

from triton.backends.hcu.layout_opt.config.analytic import validate_comparison_payloads
from triton.backends.hcu.layout_opt.config.experiment import SCENARIOS
from triton.backends.hcu.layout_opt.core import profiles as prices


def sample(seed):
    profile = {"schema": "early-analytic-service-profile-v3", "layout_opt_policy": "unified-v2",
               "buffer_concurrency": {"cases": [seed]}, "semantic_services": {"test": [seed]},
               "unknown": [-0.0, 1e-25, "addr\n测试", [{"nested": {}}]],
               "buffer_phase_supplement": {"old": True}, "layout_exchange_capacity_accounting": "old"}
    phases = {str(p): {"scenario": str(p), "values": [None, seed, False]} for p, _ in SCENARIOS}
    return profile, phases


def expected(profile, phases):
    return tuple(json.dumps(dict(profile, buffer_phase_supplement=phases[str(p)],
                                 layout_exchange_capacity_accounting=accounting),
                            sort_keys=True, separators=(",", ":"), allow_nan=False)
                 for p, accounting in SCENARIOS)


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    monkeypatch.setattr(prices, "_current_preset", prices._current_preset)
    validate_comparison_payloads.cache_clear()
    yield
    validate_comparison_payloads.cache_clear()


def test_producer_roundtrip_and_isolation(monkeypatch):
    profile, phases = sample(0)
    raw = expected(profile, phases)
    original = tuple(prices._event_profile(v) for v in raw)
    a = prices._prepare_preset(profile, phases, SCENARIOS, 65536)
    assert a == raw
    profile["semantic_services"]["test"].append("invalid")
    phases["0"]["scenario"] = "stale"
    with pytest.raises(TypeError):
        prices._current_preset[a[0]] = None
    with monkeypatch.context() as m:
        m.setattr(prices, "_event_profile", lambda *_: pytest.fail("unexpected reparse"))
        assert prices.event_profile_inputs(a[0], a[1:] + a) == original
        assert prices.model_version_for(a[0]) == prices.OWNERSHIP_MODEL_VERSION
        assert all(prices.is_preset_payload(v) for v in a)
        with m.context() as nested:
            nested.setattr(json, "loads", lambda *_: pytest.fail("unexpected validation"))
            validate_comparison_payloads(a)
    external = json.dumps(json.loads(a[0]), indent=2, ensure_ascii=False)
    assert not prices.is_preset_payload(external)
    assert prices._lookup_event(external) == original[0]
    assert prices.model_version_for(bytearray(a[0].encode())) == prices.OWNERSHIP_MODEL_VERSION
    changed = a[0].replace("unified-v2", "unified-v1")
    assert not prices.is_preset_payload(changed)
    assert prices._lookup_event(changed).phase_hashes[0] != original[0].phase_hashes[0]
    assert json.loads(prices._lookup_event(changed).evaluator_json)["layout_opt_policy"] == "unified-v1"
    prices._prepare_preset(*sample(1), SCENARIOS, 65536)
    assert not prices.is_preset_payload(a[0])
    assert prices.event_profile_inputs(a[0], a[1:]) == original


@pytest.mark.parametrize("invalid", ["read_windows", "compact_cases", "nan", "size", "duplicate", "key"])
def test_rejected_preset_does_not_publish_partial_state(invalid):
    profile, phases = sample(2)
    prices._prepare_preset(*sample(1), SCENARIOS, 65536)
    old = prices._current_preset
    if invalid in {"read_windows", "compact_cases"}:
        profile["buffer_concurrency"][invalid] = []
    if invalid == "nan":
        phases["64"]["values"].append(float("nan"))
    if invalid == "key":
        profile[999] = True
    scenarios = SCENARIOS * (2 if invalid == "duplicate" else 1)
    with pytest.raises(ValueError):
        prices._prepare_preset(profile, phases, scenarios, 5 if invalid == "size" else 65536)
    assert prices._current_preset is old


@pytest.mark.parametrize("payload", ["[]", "null", "1", "bad", "{"])
def test_invalid_comparison_preserves_json_errors(payload):
    a = prices._prepare_preset(*sample(3), SCENARIOS, 65536)
    with pytest.raises(ValueError):
        validate_comparison_payloads(a + (payload,))


def test_concurrent_switches_match_the_original_resolver():
    def check(seed):
        base, phases = sample(seed)
        raw = expected(deepcopy(base), deepcopy(phases))
        a = prices._prepare_preset(base, phases, SCENARIOS, 65536)
        assert a == raw
        assert prices.event_profile_inputs(a[0], a[1:]) == tuple(prices._event_profile(x) for x in raw)

    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(check, range(60)))
