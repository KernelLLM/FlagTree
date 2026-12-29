"""Exercise proved structural resource endpoints on synthetic HCU TTGIR."""

from hashlib import sha256
import json
from pathlib import Path

import pytest


@pytest.fixture
def projection(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    root = Path(__file__).resolve().parents[4]
    profile = (root / "third_party/hcu/backend/layout_prices/PROFILE.json").read_text()
    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    grid = [1, 1, 1]
    launch = json.dumps({
        "schema": "hcu-layout-execution-context-v1",
        "origin": "jit.bound_args+grid",
        "launch_arity": 1,
        "grid": grid,
        "arguments": [
            {"index": 0, "kind": "pointer", "path": [0],
             "tensor": {"element_bytes": 4, "shape": [1], "strides": [1]}}
        ],
    })

    def analyze(source):
        path = tmp_path / "control.ttgir"
        path.write_text(source)
        module = ir.parse_mlir_module(str(path), context)
        assert module.verify()
        original = module.str_nodebug()
        paths = json.loads(hcu.early_cfg_path_service_demand(module, launch, profile, grid))
        ordinary = json.loads(hcu.projected_structural_service(module, launch, profile, grid))
        assert module.str_nodebug() == original
        assert ordinary["aggregate_execution_available"] is False
        assert "service_demand_ns" not in ordinary
        if paths["available"]:
            assert paths["input_sha256"] == sha256(original.encode()).hexdigest()
            assert paths["execution_context_sha256"] == sha256(launch.encode()).hexdigest()
            assert paths["profile_payload_sha256"] == sha256(profile.encode()).hexdigest()
        return paths

    return analyze


STORE = "tt.store %ptr, %one : !tt.ptr<i32>"
NESTED_LOOP = f"""scf.for %i = %zero to %loaded step %one : i32 {{
      {STORE}
    }}
    tt.return"""


def early_exit(*, active_true=False, on_return="tt.return", on_work=None):
    destinations = "^work, ^exit" if active_true else "^exit, ^work"
    work = f"{STORE}\n    tt.return" if on_work is None else on_work
    return f"""module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
  ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @test_cfg(%ptr: !tt.ptr<i32>) {{
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    %loaded = tt.load %ptr : !tt.ptr<i32>
    %condition = arith.cmpi slt, %loaded, %zero : i32
    cf.cond_br %condition, {destinations}
  ^exit:
    {on_return}
  ^work:
    {work}
  }}
}}"""


@pytest.mark.parametrize("active_true", [False, True], ids=["false-work", "true-work"])
def test_proved_early_exit_path_endpoints(projection, active_true):
    paths = projection(early_exit(active_true=active_true))
    assert paths["available"]
    assert paths["guard"]["active_arm"] is active_true
    assert set(paths["paths"]) == {"false", "true"}
    assert len({paths["guard"][key] for key in ("entry_region", "true_region", "false_region")}) == 3
    active = paths["paths"]["true" if active_true else "false"]
    inactive = paths["paths"]["false" if active_true else "true"]
    for branch in (active, inactive):
        assert branch["available"] and branch["aggregate_execution_available"]
        assert branch["per_cta"] == branch["eight_trip_per_cta"]
        assert branch["service_demand_ns"] == branch["eight_trip_demand_ns"]
        assert branch["wave_exposure"]["base_service_demand_ns"] > 0
    assert inactive["per_cta"]["vmem_wave_packets"] == 1
    assert active["per_cta"]["vmem_wave_packets"] == 2
    assert inactive["per_cta"]["compute_service_ns_cu"] > 0


@pytest.mark.parametrize("changes", [
    {"on_return": f"{STORE}\n    tt.return"},
    {"on_work": "tt.return"},
    {"on_work": NESTED_LOOP},
    {"on_work": "cf.br ^work"},
], ids=["both-work", "both-return", "nested-unknown-loop", "backedge"])
def test_unproved_cfg_does_not_get_resource_endpoints(projection, changes):
    paths = projection(early_exit(**changes))
    assert paths == {"available": False, "reason": "unsupported early return CFG"}
