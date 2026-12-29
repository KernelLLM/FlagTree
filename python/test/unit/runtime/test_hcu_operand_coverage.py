"""Normal dot operand coverage and max-preserving symbolic prices."""

from collections import Counter
from types import SimpleNamespace

import pytest

pipeline = pytest.importorskip("triton.backends.hcu.layout_opt.scheduling.matrix_pipeline")
pricing = pytest.importorskip("triton.backends.hcu.layout_opt.models.control.default_source_cost")


class Operation:
    def __init__(self, site, name, inputs=(), block=0):
        self.site = site
        self.name = name
        self.inputs = inputs
        self.block = block

    def get_name(self):
        return self.name

    def get_block(self):
        return SimpleNamespace(id=lambda: self.block)

    def get_num_operands(self):
        return len(self.inputs)

    def get_operand(self, index):
        return SimpleNamespace(id=lambda: self.inputs[index])

    def get_num_results(self):
        return 1

    def get_result(self, _):
        return SimpleNamespace(id=lambda: self.site)


def path_graph(*, may_alias=False, different_block=False):
    region = {"control_region": "body"}
    ops = [
        Operation(0, "tt.load"), Operation(1, "ttg.local_alloc", (0,)),
        Operation(2, "ttg.local_load", (1,), block=int(different_block)),
        Operation(3, "ttg.convert_layout", (2,)), Operation(4, "hcug.buffer_load"),
        Operation(5, "arith.constant"), Operation(6, "tt.dot", (3, 4, 5)),
        Operation(7, "ttg.local_store" if may_alias else "ttg.local_dealloc", (1,)),
    ]
    closure = dict(operations=[
        dict(operation=site, transport_kind="explicit-local", read=is_read, frequency=region, available=True)
        for site, is_read in ((1, False), (2, True))
    ], conversion_routes=[
        dict(operation=3, route="register-only-or-identity", frequency=region, available=True)
    ], scoped_work=dict(matrix=dict(dots=[dict(operation=6, control_region="body")])))
    logical = [dict(operation=site, logical_operation=number, kind="load", bound_available=True,
                    control_region="body") for number, site in enumerate((0, 4))]
    arm = dict(closure=closure, normal_memory_accesses=logical, synchronous_local_only=True,
               matrix_consumer_paths=pipeline.observe_operand_paths(ops, closure))
    return arm, closure


def test_direct_and_exclusive_staged_loads_share_logical_roles():
    arm, _ = path_graph()
    path = pipeline._operand_path(arm, "body", [dict(template=8, logical=8)])
    assert path["complete"]
    assert path["roles"] == [(0, 0, 0), (0, 1, 1)]
    assert path["allow_intervals"]
    assert not path["no_movement"]


@pytest.mark.parametrize("obstruction", ["alias", "different-block", "missing-phase", "missing-load"])
def test_incomplete_real_consumer_path_cannot_authorize_release(obstruction):
    arm, closure = path_graph(may_alias=obstruction == "alias", different_block=obstruction == "different-block")
    if obstruction == "missing-phase":
        closure["operations"].pop()
    if obstruction == "missing-load":
        arm["normal_memory_accesses"].pop()
    path = pipeline._operand_path(arm, "body", [dict(template=8, logical=8)])
    assert not path["complete"]
    assert "unproved-complete-dot-release" in path["issues"] or "unbound-local-operand-provenance" in path["issues"]


def test_only_an_empty_transport_inventory_proves_no_local_movement():
    arm, closure = path_graph()
    path = pipeline._operand_path(arm, "separate", [dict(template=8, logical=8)])
    assert path["complete"] and path["no_movement"]
    closure["conversion_routes"].append(dict(operation=0, route="warp-shuffle", available=True,
                                              frequency=dict(control_region="separate")))
    path = pipeline._operand_path(arm, "separate", [dict(template=8, logical=8)])
    assert not path["complete"] and not path["no_movement"]


def test_symbolic_difference_preserves_branch_max_and_distinct_tariff_axes():
    issue, latency = Counter({"type/0": 2}), Counter({"type/2": 8})
    before = ((12., issue), (16., latency))
    after = ((8., issue), (13., latency))
    assert pipeline._difference(before, after) == 3.
    assert pipeline._difference(after, before) == -4.
    assert pipeline._difference(before, ((8., Counter({"other/0": 2})), (13., latency))) is None
    assert pipeline._difference(before, ((8., issue), (17., latency))) == -1.


def test_unpriced_matrix_stays_in_ordinary_issue_and_ready_branches():
    kind = "i8_i32_16x16x64"
    profile = dict(arch="gfx936", matrix_ns=7., partitions=4, caps=dict(compute_units=4, wave_size=64),
                   parameters=dict(global_batch_interval=2., global_bandwidth=32., local_compute_rate=32.,
                                   wave_exchange_bandwidth=32., barrier_latency=5.))
    arm = dict(width=4, normal_shared_bytes=0, resident_cta_limit=1, grid_ctas=8,
               synchronous_local_only=True, closure=dict(operations=[], conversion_routes=[]),
               dot_regions={"dot": [(16, 2, 2, kind)]}, physical_regions={"dot": {}},
               matrix_geometry=[dict(region="dot", shape=(kind,), per_wave=4, depth=2, chains=2)],
               memory_regions={"dot": {"nominal": (8, 0)}})
    lower, upper = pricing.price_normal_regions(arm, profile, 1, "nominal", "issue-ready",
                                               symbolic_matrix=True)["dot"]
    expected = ((8., Counter({f"{kind}/0": 8})), (0., Counter({f"{kind}/2": 4})), (0., Counter()))
    assert lower == upper == expected


def test_whole_source_symbolic_quote_requires_all_regions(monkeypatch):
    mapping = dict(proved=True, nonempty_regions=["dot", "other"],
                   region_map={region: [dict(token=region, multiplier=1)] for region in ("dot", "other")})
    paired = dict(priced_region_ids=["dot", "other"])
    quote = lambda amount, axes: (((amount, axes),), ((amount, axes),))
    issue = Counter({"typed/0": 3})
    report = dict(regions=[dict(regions=("dot", "dot"))])
    endpoints = {(1, (1, 1), "nominal", 0): ({"dot": ((), ())}, {"dot": ((), ())})}
    before, after = dict(), dict()
    omitted = False

    def prices(arm, *_args, **_kwargs):
        regions = {"dot": quote(20. if arm is before else 15., issue)}
        if not omitted or arm is before:
            regions["other"] = quote(1. if arm is before else 3., Counter())
        return regions

    monkeypatch.setattr(pipeline, "source_pipeline_windows", lambda *_args, **_kwargs: endpoints)
    monkeypatch.setattr(pricing, "price_normal_regions", prices)
    monkeypatch.setattr(pricing, "_supported_spill_modes", lambda *_args: ("none",))
    args = before, after, (mapping, mapping), paired, dict(arch="gfx936"), report
    result, = pricing._project_symbolic_matrix_pipeline(*args).values()
    assert result == {"dot": (5., 5.), "other": (-2., -2.)}
    omitted = True
    assert pricing._project_symbolic_matrix_pipeline(*args) == {}
