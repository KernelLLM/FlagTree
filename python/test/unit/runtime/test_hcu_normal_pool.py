"""Physical-input contracts, using no compiler or device feedback."""
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest, ordinary_event_identity, physical_input_identity
from triton.backends.hcu.layout_opt.core.physical import PhysicalAnalysis, PhysicalInputs, normal_policy


class Module:
    def __init__(self, text):
        self.text = text

    def verify(self):
        return True

    def get_int_attr(self, name):
        assert name == "ttg.num-warps"
        return 4

    def str_nodebug(self):
        return self.text


def pool(missing=None):
    mods = [Module("normal-base"), Module("normal-alt"), Module("normal-next")]
    def normal(w, t, meta, *, compiler_default):
        assert compiler_default == (t == 0)
        meta["tensordesc_meta"] = [t]
        return mods[t] if missing != t else None

    run = NS(options=NS(num_warps=4), report={}, metadata={}, measure_local=Mock(return_value=128),
             describe_verified_event=lambda r: ordinary_event_identity(mods[r["trial"]], [r["trial"]]),
             frozen_normal=Mock(side_effect=normal), load_cost_input=Mock(return_value="legacy"))
    rows = [dict(num_warps=4, trial=i, materialized_input_sha256=digest("early" + str(i)),
                 input_sha256=digest("projected"), failure="early-only", scenarios=[]) for i in range(3)]
    return PhysicalInputs(run), rows, mods


def test_bound_inputs_are_always_normal_and_keep_the_early_lineage():
    physical, rows, mods = pool()
    assert physical.read(rows[0]) == "legacy"
    physical.bind(rows)
    for row, mod in zip(rows, mods):
        assert physical.read(row, False) is physical.read(row, True) is mod
        assert row["input_sha256"] == physical_input_identity(row) == digest(mod.text)
        assert row["materialized_input_sha256"] == digest("early" + str(row["trial"]))
        assert row["early_input_sha256"] == digest("projected")
        assert row["failure"] is None and row["early_failure"] == "early-only"
        assert physical.event(row) == (mod, [row["trial"]])
        physical.check_decision(rows[0], row, row, row["input_sha256"], None)
    assert physical.run.frozen_normal.call_count == 3
    assert physical.run.load_cost_input.call_count == 1
    assert physical.normal(4, 0, {}, compiler_default=False) is None
    assert physical.normal(4, 1, {}, compiler_default=True) is None
    with pytest.raises(ValueError):
        physical.read(dict(rows[1], materialized_input_sha256="changed"))
    with pytest.raises(ValueError):
        physical.read(dict(rows[1], normal_ttgir_sha256="wrong-abi"))
    with pytest.raises(ValueError):
        physical.check_decision(rows[0], rows[1], rows[1], "changed", None)
    mods[0].text = "modified"
    with pytest.raises(ValueError):
        physical.verify()


def test_missing_arm_never_mixes_stages_and_does_not_hide_peers():
    physical, rows, mods = pool(1)
    physical.bind(rows)
    assert physical_input_identity(rows[1]) is None
    assert rows[1]["ordinary_event_identity_conflict"]
    with pytest.raises(ValueError):
        physical.read(rows[1])
    assert physical.read(rows[2]) is mods[2]
    assert not physical.run.load_cost_input.called
    physical, rows, _ = pool(0)
    physical.bind(rows)
    assert all(r["ordinary_event_identity_conflict"] == "normal-reference-unavailable" for r in rows)


def test_abi_mismatch_and_logical_mismatch_are_not_prices():
    physical, rows, mods = pool()
    physical.run.describe_verified_event = lambda r: ordinary_event_identity(mods[r["trial"]], [0])
    rows[2]["failure"] = "candidate changed logical shapes, types, attributes or SSA"
    physical.bind(rows)
    assert physical.stats["bound"] == 1
    assert all(row["physical_input_sha256"] is None for row in rows[1:])


def test_only_cache_the_frozen_inputs_and_isolate_mutable_results():
    physical, rows, mods = pool()
    physical.bind(rows)
    native = NS(analyze_current_layout_transport_closure=Mock(return_value="immutable"))
    analysis = PhysicalAnalysis(native, physical)
    read = Mock(return_value={"x": [1]})
    for _ in range(2):
        assert physical.measure(mods[0]) == 128
        assert analysis.analyze_current_layout_transport_closure(mods[0], "ctx") == "immutable"
        result = analysis.cached_normal_service(mods[0], "ctx", "profile", [1], read)
        assert result["x"] == [1]
        result["x"].append(2)
    assert physical.run.measure_local.call_count == read.call_count == 1
    analysis.analyze_current_layout_transport_closure(mods[0], "other")
    analysis.analyze_current_layout_transport_closure(Module(mods[0].text), "ctx")
    assert native.analyze_current_layout_transport_closure.call_count == 3
    analysis.cached_normal_service(mods[0], "ctx", "profile", [2], read)
    assert read.call_count == 2


def test_version_gate_preserves_the_old_reference_policy():
    for version in ("unified-v1", "unified-v2"):
        payload = json.dumps(dict(layout_opt_policy=version))
        assert normal_policy(NS(layout_analytic_profile=payload)) is (version == "unified-v2")
    assert not normal_policy(NS())
    assert not normal_policy(NS(layout_analytic_profile="invalid"))
