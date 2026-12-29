"""Behavior and dependency boundaries of the HCU layout optimization contracts."""

import ast
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from triton.backends.hcu import (
    compiler_hcu, layout_analytic, layout_sector_search, layout_unified_scoring,
    layout_wave_cost, layout_wave_evidence, layout_wave_risk,
)
from triton.backends.hcu.layout_opt.backend import addressing
from triton.backends.hcu.layout_opt.core import budget, cost, evidence, identity, observations, profiles


def test_legacy_paths_share_the_same_contracts():
    assert layout_wave_cost.WaveCost is cost.WaveCost
    assert layout_wave_cost.DEFAULT_ADMISSION is cost.DEFAULT_ADMISSION
    assert layout_wave_cost.SECONDARY_ADMISSION is cost.SECONDARY_ADMISSION
    assert layout_analytic.digest is layout_unified_scoring.digest is identity.digest
    assert layout_analytic.fixed_program_identity is identity.fixed_program_identity
    assert layout_analytic.unified_profile_set is profiles.unified_profile_set
    assert layout_unified_scoring.candidate_key is identity.candidate_key
    assert layout_unified_scoring.unified_task_budget is budget.unified_task_budget
    assert layout_unified_scoring.comparison_evidence is evidence.comparison_evidence
    assert layout_unified_scoring.resource_evidence is evidence.resource_evidence
    assert layout_wave_evidence._read_model is layout_wave_risk._read_model is observations.read_model


def test_descriptor_order_is_canonical_but_abi_changes_identity():
    mod = SimpleNamespace(str_nodebug=lambda: "ttgir")
    first = identity.ordinary_event_identity(mod, {"z": 1, "a": [2]})
    assert first == identity.ordinary_event_identity(mod, {"a": [2], "z": 1})
    assert first["normal_with_abi_sha256"] == sha256(b'{"a":[2],"z":1}\nttgir').hexdigest()
    changed = identity.ordinary_event_identity(mod, {"a": [3], "z": 1})
    assert first["normal_sha256"] == changed["normal_sha256"]
    assert first["normal_with_abi_sha256"] != changed["normal_with_abi_sha256"]


def test_risk_and_receipt_reject_unbound_resource_records():
    rows = {(2, 0): dict(materialized_input_sha256="frozen")}
    model = dict(scores=[dict(num_warps=2, trial=0, materialized_input_sha256="other")])
    with pytest.raises(ValueError, match="materialization differs"):
        observations.read_model("resource_fallback", model, rows, "review")
    model["scores"][0].update(materialized_input_sha256="frozen", failure="no price")
    live = observations.read_model("resource_fallback", model, rows, "live")[(2, 0)]
    review = observations.read_model("resource_fallback", model, rows, "review")[(2, 0)]
    assert live["verdict"] == "unknown" and live["reasons"] == ["no price"]
    assert review == dict(live, origin="review")


def test_shared_address_pipeline_and_price_location():
    assert compiler_hcu.HIPBackend._layout_address_options is addressing.address_options
    assert compiler_hcu.HIPBackend._add_ttgir_address_passes is addressing.add_address_passes
    assert layout_sector_search.tensor_reads_map_to_buffer is addressing.tensor_reads_map_to_buffer
    root = Path(compiler_hcu.__file__).parent
    assert profiles.bundled_layout_price("PROFILE.json") == (root / "layout_prices/PROFILE.json").read_text()


def test_contracts_do_not_import_models_or_backend_even_lazily():
    core = Path(identity.__file__).parent
    for path in core.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                assert node.level <= 1, path
                assert not (node.module or "").startswith("triton"), path
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "triton" for alias in node.names), path
