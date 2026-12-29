import json
from types import SimpleNamespace

import pytest


dynamic = pytest.importorskip("triton.backends.hcu.layout_dynamic_work")


class NativeProjection:
    def projected_structural_service(self, module, context, profile, grid):
        work = {
            "schema": "hcu-early-dynamic-control-v1",
            "runtime_tensor_contents_used": False,
            "scenarios": {name: {"service_demand_ns": module.cost} for name in dynamic.SCENARIOS},
            "unmodeled_control": False,
            "unprojected_data_mask": False,
            "unpriced_dynamic_atomics": False,
            "has_opaque_addresses": False,
            "loops": [],
            "exact_loops": [],
            "memory_operations": [{"kind": "load", "data_dependent_address": False}],
        }
        return json.dumps(dict(available=True, dynamic_control=work, physical_wave_work={"complete": True}))

    def early_wave_supply_resources(self, module):
        return json.dumps(dict(pressure_available=True, packed_words_per_thread=32,
                               unpacked_words_per_thread=64, shared_candidates={"current_attributes": 0}))


class Module:
    def __init__(self, width, cost):
        self.width = width
        self.cost = cost

    def verify(self):
        return True

    def get_int_attr(self, name):
        assert name == "ttg.num-warps"
        return self.width


def test_dynamic_demand_cannot_override_a_loss_of_ready_waves():
    caps = {"compute_units": 80, "max_ctas_per_cu": 16, "max_waves_per_cu": 32,
            "register_words_per_cu": 65536, "register_allocation_words_per_wave": 512,
            "shared_bytes_per_cu": 65536, "shared_allocation_bytes_per_cta": 512}
    profile = dict(hardware_profile={"resources": {k: {"value": v} for k, v in caps.items()},
                                     "wave_size": 64}, compute_partitioning={"count": 4})
    options = SimpleNamespace(arch="gfx936", layout_execution_context="",
                              layout_analytic_resource_fallback_profile=json.dumps(profile))
    baseline = dict(num_warps=4, trial=0, input_sha256="before")
    narrower = dict(num_warps=1, trial=0, input_sha256="narrow")
    same_supply = dict(num_warps=4, trial=1, input_sha256="same-width")
    layouts = {"before": Module(4, 120), "narrow": Module(1, 75), "same-width": Module(4, 90)}

    def load(row, scored):
        assert scored
        return layouts[row["input_sha256"]]

    selected, evidence = dynamic.try_frozen_pool(
        baseline, [narrower, same_supply], options, (5, 2, 1), NativeProjection(), load
    )
    assert selected == same_supply
    assert evidence["candidates"][0]["unavailable"] == ["dynamic service reduces issue or resident supply"]
    assert evidence["candidates"][1]["estimated_speedup"]["nominal"] == pytest.approx(120 / 90)
