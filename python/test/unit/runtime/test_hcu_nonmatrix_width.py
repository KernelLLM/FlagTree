"""Synthetic width and ownership contracts. No operator identifiers or timing labels."""
import json
from types import SimpleNamespace

import pytest
from triton.backends.hcu import layout_nonmatrix_width as nm, layout_width_cost as wc
from triton.backends.hcu.layout_wave_risk import RESERVE, filter_queue


def inventory(width):
    values = [1024, 8, 0, 64, 0, 0, 0, 0, 0, 0, 0]
    return dict(width=width, totals=values, regions={"r": values}, resident=4, peak=4, program=[], shared=0,
                elements_per_lane=[], normal_sha256=str(width), normal_with_abi_sha256=str(width) + "abi")


def decision(width):
    return dict(num_warps=width, trial=0, source=wc.RESOURCE_ADMISSION_SOURCE, rejection=nm.RESOURCE_CTA_DEMAND_INCREASE,
                resource_rejections=[nm.RESOURCE_UNKNOWN_ALLOCATION, nm.RESOURCE_CTA_DEMAND_INCREASE],
                admitted=False, blocked=True, comparable=False, evidence_sources=[], materialized_input_sha256="frozen")


def proof(w):
    return dict(domain=[(1, 512, 8)], memory=[("store", 128, True)], stores="verified", waves=[12, 8],
                words=[32 / w, 64 / w], cost=[100 / w, 130 / w])


@pytest.mark.parametrize("idx,value", [(0, 512), (1, 16), (2, 128), (3, 128), (4, 1), (5, 2), (6, 1)])
def test_screen(idx, value):
    a, b = inventory(1), inventory(2)
    assert nm.screen(a, b) == 2
    b["totals"][idx] = value
    with pytest.raises(ValueError):
        nm.screen(a, b)


def test_matrix_and_control_flow_are_outside_the_model():
    a, b = inventory(1), inventory(2)
    for arm in (a, b | dict(program=[["dot"]]), b | dict(regions={"other": b["totals"]})):
        with pytest.raises(ValueError):
            nm.screen(a, arm)
    for r in ("lost-resident-waves", "lost-issue-partitions", "lost-projected-resident-waves", "unknown"):
        assert not nm._eligible(decision(2) | dict(resource_rejections=[r, nm.RESOURCE_CTA_DEMAND_INCREASE]))
    assert not nm._eligible(decision(2) | dict(trial=1))
    assert not nm._eligible(decision(2) | dict(rejection="physical-guard"))


@pytest.mark.parametrize("broken", [
    dict(words=[12, 64]), dict(waves=[11, 16]), dict(memory=[("store", 128, False)]), dict(cost=[50]),
    dict(domain=[]), dict(stores="other"), dict(words=[]), dict(cost=[40, float("nan")]),
])
def test_both_endpoints_and_store_contract(broken):
    a, b = proof(1), proof(2)
    assert nm.compare(a, b, 1.25) == 1.25
    assert nm.compare(a, b | dict(cost=[10, 130]), 2) == 1
    with pytest.raises(ValueError):
        nm.compare(a, b | broken, 2)


def test_sync_and_partitions_charged_once():
    p = dict(partitions=4, caps=dict(wave_size=64, compute_units=32),
             parameters=dict(barrier_latency=7, shared_latency=4, global_latency=16, shared_bandwidth=64,
                             wave_exchange_bandwidth=128, global_batch_interval=4, global_bandwidth=128,
                             local_compute_rate=32))
    work = dict(unclassified_scalar_wave_groups=0, valu_ns_cu=32)
    term = dict(issue_ns=4, dependency_ns=20, cta_barriers=1)
    a = inventory(4)
    a["totals"][5:7] = [2, 1]
    x = nm._prices(a, work, [dict(bounds=[term, term])], [1], p)
    assert x["partitions"] == 4 and x["core"] == 32 and x["vm"] == 8
    assert x["collective"] == 22 and x["conversion"] == [11, 20]
    assert x["cost"] == [89, 98] and x["total_barriers"] == 3
    y = nm._prices(a, work, [dict(bounds=[term, term])], [1], p, 2)
    assert y["cost"] == [103, 112] and y["total_barriers"] == 5 and y["reuse_barriers"] == 2
    assert nm._prices(a | dict(width=8), work, [], [1], p)["core"] == x["core"]


def test_cross_wave_order_and_release():
    site = dict(operation="tt.reduce", axis=0, axis_elements=128, axis_groups=1,
                register_axis_rank=0, lane_axis_rank=6, warp_axis_rank=1)
    per = dict(collective_shared_block_sync_sites=2)
    for k in ("read", "write"):
        for u in ("warp_issues", "lane_bytes"):
            per["collective_shared_" + k + "_active_" + u] = 2
    op = dict(operation_name="tt.reduce", available=True, geometry_available=True, axis=0, warp_size=64,
              frequency_available=True, frequency=1, threads_per_cta=128, cross_warp=True, per_invocation=per,
              payload_and_storage_bits=[32])
    a = inventory(2)
    a["totals"][5:11] = [2, 1, 2, 2, 2, 2]

    def path(combine):
        return nm._collectives(dict(collective_sites=[site]), dict(operations=[op], available=True),
                               [(combine, True)], a, dict(caps=dict(wave_size=64)))

    assert path("arith.maxnumf")
    with pytest.raises(ValueError, match="order-sensitive"):
        path("arith.addf")
    per["collective_shared_block_sync_sites"] = 1
    with pytest.raises(ValueError, match="release"):
        path("arith.maxnumf")


@pytest.mark.parametrize("enabled,blocked,narrow,expected", [
    (True, {}, False, [4, 2]), (False, {}, False, []), (True, {"backend_attempts": [{}]}, False, []),
    (True, {"wave_secondary": {}}, False, []), (True, {}, True, [1]),
])
def test_widening_last(monkeypatch, enabled, blocked, narrow, expected):
    initial = 2 if narrow else 1
    items = [decision(w) for w in (1, 2, 4) if w != initial]
    pool = dict(reference=(initial, 0), decisions=items, admitted=[], uncovered=[], reference_identity={})
    report = dict(unified_baseline=decision(initial), unified_cost=pool, initial_num_warps=initial, unified_rows=items,
                  unified_event_evidence=[a | dict(rejection="missing-reference-cost") for a in items]) | blocked
    opts = SimpleNamespace(num_warps=initial, layout_analytic_width_secondary=True, layout_analytic_width_issue=True,
                           layout_analytic_width_nonmatrix=enabled, layout_analytic_secondary_admission=True)
    monkeypatch.setattr(wc, "physical_profile", lambda _: dict(partitions=2, caps=dict(compute_units=8)))

    def observe(row, *args):
        a = inventory(row["num_warps"])
        a["_nonmatrix"] = object()
        if narrow:
            a["totals"][0:3] = [1024, 8, 0] if a["width"] == 1 else [2048, 16, 1024]
        return a

    def verify(a, *args):
        assert enabled and not blocked and not narrow
        return proof(a["width"])

    monkeypatch.setattr(wc, "_observe", observe)
    monkeypatch.setattr(nm, "observe", verify)
    chosen = wc.refine(pool, report, opts, (9, 1, 1), None, None, None)["admitted"]
    json.dumps(report, allow_nan=False)
    assert [r["num_warps"] for r in chosen] == expected
    if expected == [4, 2]:
        assert all(r["source"] == wc.POLICY for r in chosen)
        kept, removed = filter_queue(chosen, {(4, 0): {"physical_guard": RESERVE}}, {}, "reserve-service")
        assert removed[0]["reason"] == RESERVE and kept == [chosen[1]]


def test_nonmatrix_default_and_cache(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.runtime._layout_model_context import bind_context
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    on = backend.parse_options(dict(opts))
    off = backend.parse_options(opts | dict(layout_analytic_width_nonmatrix=False))
    assert on.layout_analytic_width_nonmatrix and not off.layout_analytic_width_nonmatrix and on.hash() != off.hash()
    assert off.layout_analytic_width_issue and off.layout_analytic_width_secondary and off.layout_analytic_secondary_admission
    assert off.layout_analytic_wave_risk == on.layout_analytic_wave_risk == "reserve-service"
    assert not backend.parse_options({}).layout_analytic_width_nonmatrix
    for k in ("layout_analytic_width_cost", "layout_analytic_width_secondary", "layout_analytic_width_issue"):
        assert not backend.parse_options(opts | {k: False}).layout_analytic_width_nonmatrix
    with pytest.raises(ValueError):
        backend.parse_options(opts | {"layout_analytic_width_nonmatrix": 1})


def test_cross_operation_scratch_reuse():
    sizes = {1: ("tt.reduce", 64), 4: ("ttg.convert_layout", 128), 7: ("ttg.convert_layout", 32)}
    effects = [dict(site=site, name=op, intervals=[[offset, sz]])
               for (site, (op, sz)), offset in zip(sizes.items(), (0, 64, 32))]
    a = inventory(4) | dict(shared=192)
    release = dict(site=7, inserted=True)
    assert nm._allocation_releases(a, effects, [release], sizes) == [7]
    assert nm._allocation_releases(a | dict(width=1), effects, [release], sizes) == []
    with pytest.raises(ValueError, match="reused"):
        nm._allocation_releases(a, effects, [], sizes)
    for invalid in ([release, release], [dict(site=3, inserted=True)], [dict(site=7, inserted=False)]):
        with pytest.raises(ValueError, match="release"):
            nm._allocation_releases(a, effects, invalid, sizes)
    with pytest.raises(ValueError, match="extent"):
        nm._allocation_releases(a | dict(shared=128), effects, [release], sizes)
    with pytest.raises(ValueError, match="inventory"):
        nm._allocation_releases(a, effects[:2], [release], sizes)


def test_mixed_scratch_scope(monkeypatch):
    from triton.backends.hcu import layout_default_source_cost as source, layout_normal_sync as sync
    a = inventory(4) | dict(shared=128)
    closure = dict(conversion_routes=[dict(route="lds", operation=1, scratch_bytes=64)])
    plan = dict(operations=[dict(cross_warp=True, operation=3, scratch_bytes=128)])
    proof = dict(normal_sha256=a["normal_sha256"], allocated_shared_bytes=128, fences=[dict(inserted=True, site=3)],
                 effects=[dict(site=1, intervals=[[0, 64]], name="ttg.convert_layout"),
                          dict(site=3, intervals=[[0, 128]], name="tt.reduce")])

    def observe(*args, collective_regions):
        assert collective_regions == {3: "r"}
        return proof

    monkeypatch.setattr(source, "_synchronous_local_only", lambda mod: True)
    monkeypatch.setattr(sync, "observe_exact_sync", observe)
    assert nm._scratch_sync(None, None, None, a, closure, plan)[0] == [3]
    proof["normal_sha256"] = "other"
    with pytest.raises(ValueError, match="mismatched"):
        nm._scratch_sync(None, None, None, a, closure, plan)
    proof["normal_sha256"] = a["normal_sha256"]
    proof["allocated_shared_bytes"] = 256
    with pytest.raises(ValueError, match="mismatched"):
        nm._scratch_sync(None, None, None, a, closure, plan)
    with pytest.raises(ValueError, match="unexplained"):
        nm._scratch_sync(None, None, None, a, dict(conversion_routes=[]), dict(operations=[]))
    monkeypatch.setattr(source, "_synchronous_local_only", lambda mod: False)
    with pytest.raises(ValueError, match="asynchronous"):
        nm._scratch_sync(None, None, None, a, closure, plan)


def _access(kind, slots):
    owner = "all-owner-slots" if kind == "load" else "canonical-store-free-variable-masks"
    info = dict(kind=kind, operation=3 if kind == "load" else 8, maximum_payload_bytes=1024)
    batches = [dict(warp=i, register_group=0, active_lanes=count, active_element_slots=count)
               for i, count in enumerate(slots)]
    row = dict(operation=info["operation"], available=True, executed_in_scenario=True, mask_known=True,
               geometry_only=True, owner_slot_policy=owner, loop_multiplicity_applied=False,
               element_bytes=2, vector_elements=1, pointer_argument=int(kind == "store"),
               batches=batches, active_element_slots=sum(slots), access_batches=len(slots))
    return row, info


def _geometry(grid, distribution, edit=lambda graph: None):
    raw = json.dumps(dict(grid=grid))
    digest = nm.sha256(raw.encode()).hexdigest()
    arm = inventory(len(distribution[0]))
    module = SimpleNamespace(str_nodebug=lambda: "normal")
    arm["normal_sha256"] = nm.sha256(module.str_nodebug().encode()).hexdigest()
    profile = dict(caps=dict(wave_size=64, compute_units=8), partitions=4)
    service = dict(execution_context_sha256=digest, projected_memory_request_bounds=dict(
        operations=[_access(kind, distribution[0])[1] for kind in ("load", "store")]))
    visited = []

    def describe(candidate, binding, scene):
        assert candidate is module and binding == raw
        point = json.loads(scene)["program_id"]
        slots = distribution[len(visited)]
        visited.append(point)
        graph = dict(available=True, read_only=True, passes_executed=0, input_sha256=arm["normal_sha256"],
                     execution_context_sha256=digest, num_warps=arm["width"], wave_size=64,
                     scenario_supplied=True, program_id=point, bound_loop_iterations=0,
                     memory_accesses=[_access(kind, slots)[0] for kind in ("load", "store")])
        edit(graph)
        return json.dumps(graph)

    context = (module, SimpleNamespace(early_sector_graph=describe), SimpleNamespace(layout_execution_context=raw),
               service, {})
    return arm, context, profile, visited


def test_active_geometry_covers_all_ctas_and_caps_issue_width():
    grid = [1, 2, 2]

    def active(distribution):
        arm, ctx, profile, seen = _geometry(grid, distribution)
        value = nm._active_grid(arm, ctx, grid, profile)
        assert seen == [[0, y, z] for y in range(2) for z in range(2)]
        return value

    one = active([[32], [2], [64], [1]])
    padded = active([[16, 16], [1, 1], [64, 0], [1, 0]])
    balanced = active([[16, 16], [1, 1], [32, 32], [1, 0]])
    assert nm._active_ratio(one, padded) == 1
    assert nm._active_ratio(one, balanced) == 2
    assert nm._active_ratio(one, active([[4] * 8, [2] + [0] * 7, [8] * 8, [1] + [0] * 7])) == 4
    with pytest.raises(ValueError, match="extent"):
        nm._active_ratio(one, active([[32], [1], [64], [1]]))
    assert nm._active_ratio(one, balanced | dict(peak_bytes=dict(load=64, store=128))) == 1


@pytest.mark.parametrize("edit", [
    lambda x: x.update(num_warps=1), lambda x: x.update(input_sha256="bad"), lambda x: x.update(program_id=[0, 1, 0]),
    lambda x: x.update(execution_context_sha256="bad"), lambda x: x.update(passes_executed=1),
    lambda x: x["memory_accesses"][0].update(mask_known=False), lambda x: x["memory_accesses"].pop(),
    lambda x: x["memory_accesses"][1].update(owner_slot_policy="all-owner-slots"),
    lambda x: x["memory_accesses"][0].update(active_element_slots=100),
    lambda x: x["memory_accesses"][0]["batches"][1].update(warp=0),
    lambda x: x["memory_accesses"][1]["batches"][0].update(active_lanes=0),
])
def test_invalid_predicate_proofs(edit):
    grid = [1, 1, 1]
    arm, ctx, profile, _ = _geometry(grid, [[8, 8]], edit)
    with pytest.raises(ValueError):
        nm._active_grid(arm, ctx, grid, profile)


@pytest.mark.parametrize("original, distribution, expected", [(1, [1, 0], False), (64, [32, 32], True),
                                                                (55, [50, 5], False), (60, [50, 10], True)])
def test_active_pressure_caps_widening(monkeypatch, original, distribution, expected):
    grid = [1, 1, 1]
    a, lhs, p, visited = _geometry(grid, [[original]])
    b, rhs, _, _ = _geometry(grid, [distribution])
    monkeypatch.setattr(nm, "observe", lambda arm, *args: proof(arm["width"]))
    audit = {}
    result = nm.review(audit, a, lhs, [(dict(inventory=b, reason="width-unsupported"), decision(2), rhs)], p, grid)
    assert bool(result) == expected
    entry, = audit["nonmatrix_review"]["checks"]
    assert entry["active_ratio"] == original / max(distribution)
    assert entry["gain"] == min(entry["active_ratio"], 2)
    assert visited == [[0, 0, 0]]
    if not expected:
        assert entry["reason"] == "insufficient active wave relief"
