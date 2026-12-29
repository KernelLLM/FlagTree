"""An immutable evaluator view must represent exactly the normalized payload."""
from copy import deepcopy
import json

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.profiles import (
    event_profile_inputs, model_version, model_version_for, unified_event_profile, unified_profile_set,
)
from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
from triton.backends.hcu.layout_opt.scheduling import phase_basis as basis


def encode(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), allow_nan=False)


def example():
    return {"schema": "early-analytic-service-profile-v3", "layout_opt_policy": "unified-v2",
            "hardware_profile": {"target": "gfx936", "wave_size": 64,
                                 "resources": {"compute_units": {"value": 80}}},
            "compute_partitioning": {"count": 4}, "semantic_local_pricing": {"lane": [0]},
            "launch_argument_pricing": {"x": "opaque"}, "semantic_services": {"test": [4.0]},
            "buffer_concurrency": {"cases": [1], "read_windows": [], "compact_cases": [1]},
            "buffer_phase_supplement": {"scenario": "s", "cases": [{"k": -0.0}]},
            "unknown": [None, {}, "'{}\"", {"buffer_phase_supplement": "测试"}, 0.001, 1e23]}


@pytest.mark.parametrize("value", [{}, {"": 1}, {"buffer_concurrency": "legacy"},
                                   {"buffer_phase_supplement": None}, example()])
def test_all_bytes_and_catalog_fields_are_unchanged(value):
    original = json.dumps(value, ensure_ascii=False, indent=2)
    normalized = deepcopy(value)
    if isinstance(normalized.get("buffer_concurrency"), dict):
        normalized["buffer_concurrency"].pop("read_windows", None)
        normalized["buffer_concurrency"].pop("compact_cases", None)
    p, = event_profile_inputs(original, ())
    small = json.loads(p.evaluator_json)
    assert p.payload == unified_event_profile(original) == encode(normalized)
    assert vars(ServiceCatalog(small)) == vars(ServiceCatalog(normalized))
    assert model_version(small) == model_version_for(p.payload)
    if "buffer_phase_supplement" in normalized:
        phase = normalized.pop("buffer_phase_supplement")
        assert p.phase_hashes == (digest(encode(normalized)), digest(encode(phase)))
    else:
        assert p.phase_hashes is None


def test_no_unverified_or_cross_profile_phase(monkeypatch):
    a = example()
    b = deepcopy(a)
    b["buffer_phase_supplement"]["scenario"] = "other"
    c = deepcopy(a)
    c["unknown"][1]["scale"] = 16
    raw = [encode(x) for x in (a, b, c)]
    results = event_profile_inputs(raw[0], raw[1:])
    assert len(results) == 3
    assert results[0].phase_hashes[0] == results[1].phase_hashes[0] != results[2].phase_hashes[0]
    before = results[0].phase_hashes[1]
    monkeypatch.setattr(basis, "_verified_phases", lambda: {before: "verified"})
    assert basis.verified_phase_basis(results[0].phase_hashes) == (results[0].phase_hashes[0], "verified")
    assert basis.verified_phase_basis(results[1].phase_hashes) is None
    assert basis.verified_phase_basis(None) is None


def test_duplicate_order_and_mutation_isolation():
    a = example()
    b = deepcopy(a)
    b["buffer_concurrency"]["read_windows"] = [2]
    c = deepcopy(b)
    c["compute_partitioning"]["count"] = 8
    inputs = [json.dumps(x) for x in (a, b, c, a)]
    x, y = event_profile_inputs(inputs[0], inputs[1:])
    assert unified_profile_set(inputs[0], inputs[1:]) == (x.payload, y.payload)
    parsed = json.loads(x.evaluator_json)
    parsed["semantic_services"]["test"].append("pollution")
    assert json.loads(event_profile_inputs(inputs[0], ())[0].evaluator_json)["semantic_services"]["test"] == [4.0]
    assert json.loads(y.evaluator_json)["compute_partitioning"]["count"] == 8


@pytest.mark.parametrize("bad", ['{"x": NaN}', '{"x":Infinity}', '{"bad":}', '{"key":1e400}'])
def test_malformed_profiles_still_rejected(bad):
    with pytest.raises(ValueError):
        unified_event_profile(bad)
