"""Check the provenance and invalidation of the optional quick paths."""
from copy import deepcopy
import json

import pytest

from triton.backends.hcu.layout_opt.core import profiles
from triton.backends.hcu.layout_opt.models.control.packet_partition import covers
from triton.backends.hcu.layout_opt.scheduling import capacity_reuse


def test_compact_fields_only_for_current_canonical_presets(monkeypatch):
    v = {"hardware_profile": {"target": "gfx936"}, "layout_opt_policy": "v2", "x": 1}
    payload = json.dumps(v, sort_keys=True)
    event = profiles._assemble_event({k: profiles._encode(v[k]) for k in sorted(v)})
    monkeypatch.setattr(profiles, "_current_preset", {event.payload: event})
    assert profiles.evaluator_fields(payload) == v
    data = profiles.evaluator_fields(event.payload)
    assert "x" not in data and data["layout_opt_policy"] == v["layout_opt_policy"]
    data["hardware_profile"].clear()
    assert profiles.evaluator_fields(event.payload)["hardware_profile"] == v["hardware_profile"]
    with pytest.raises(ValueError):
        profiles.evaluator_fields("{bad}")


def test_trace_is_bound_to_budget_fingerprint_abi_price_and_work():
    key = ("normal", "abi", "per-wave", 400, True, 2)
    frozen = dict(profile_sha256="per-wave", predicted_ns=4, service_receipt=dict(a=1))
    binding = dict(normal_sha256="normal", visits=3)
    raw = dict(service_graph={"tasks": [1]}, profile_payload_sha256="legacy")
    expected = dict(policy="wave-only", geometries=[])
    state = key, deepcopy(frozen), deepcopy(binding), json.dumps(raw), expected
    data = capacity_reuse.consume(state, key, frozen, binding)
    assert data["profile_payload_sha256"] == "per-wave"
    assert data["layout_exchange_capacity_accounting"] == expected
    assert data["service_graph"] == raw["service_graph"]
    for i in range(len(key)):
        assert capacity_reuse.consume(state, key[:i]+(None,)+key[i+1:], frozen, binding) is None
    assert capacity_reuse.consume(state, key, frozen, {}) is None
    assert capacity_reuse.consume(state, key, dict(frozen, predicted_ns=3), binding) is None
    assert capacity_reuse.consume(state, key, dict(frozen, service_receipt={}), binding) is None
    assert capacity_reuse.consume(None, key, frozen, binding) is None


def test_invalid_cell_coordinates_do_not_establish_coupling():
    x = dict(shape=[256], bytes=4, copies=1, segment_bytes=128,
             cells=[dict(fixed=3, segments=None) for _ in range(3)])
    assert covers([x], [x])
    for invalid in [dict(fixed=-1), dict(fixed=256), dict(fixed=True),
                    dict(segments=0), dict(segments=float("nan"))]:
        a = deepcopy(x)
        a["cells"][0].update(invalid)
        assert not covers([a], [a])
    assert not covers([dict(x, cells=x["cells"][:1])], [dict(x, cells=x["cells"][:1])])
