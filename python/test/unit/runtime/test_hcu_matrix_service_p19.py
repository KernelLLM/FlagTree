"""Paired Normal matrix supply with typed tariffs and proof-scoped overlap."""

from collections import Counter
from types import SimpleNamespace

import pytest

pipeline = pytest.importorskip("triton.backends.hcu.layout_opt.scheduling.matrix_pipeline")
supply = pytest.importorskip("triton.backends.hcu.layout_opt.models.control.matrix_supply")
pricing = pytest.importorskip("triton.backends.hcu.layout_opt.models.control.default_source_cost")

UNPRICED = "i8_i32_16x16x64"
BF16 = "bf16_f32_16x16x16"
PROFILE = dict(matrix_ns=7., arch="gfx936", caps={"compute_units": 4}, partitions=4,
               parameters={"global_batch_interval": 2.})
MAP = dict(proved=True, region_map={"body": [dict(token="body", multiplier=1)]})


def arm(width, *, kind=BF16, ctas=2, packets=12, bound=True):
    dot = dict(available=True, service=kind, lhs_shape=[16, 64], rhs_shape=[64, 16],
               result_shape=[16, 16], warps_per_cta=width, services_per_cta=32,
               services_per_wave=32 // width, services_per_accumulator=2,
               independent_accumulators_per_wave=16 // width, control_region="body")
    operations, loads, bindings = [], [], []
    for operand in range(2):
        alloc, read, load = operand * 3, operand * 3 + 1, operand * 3 + 2
        for op, is_read in ((alloc, False), (read, True)):
            operations.append(dict(operation=op, read=is_read, transport_kind="explicit-local",
                                   frequency={"control_region": "body"},
                                   dependency_group=alloc if bound else None,
                                   dependency_mode="cta-write-before-read" if bound else None))
        loads.append(dict(operation=load, logical_operation=operand, kind="load", bound_available=True,
                          control_region="body"))
        bindings.append((operand, alloc, load))
    missing = [kind] if kind not in pipeline.matrix_tariffs(PROFILE) else []
    return dict(width=width, matrix_geometry=supply.matrix_geometry([dot], width),
                missing_matrix_tariffs=missing, grid_ctas=9, resident_cta_limit=ctas,
                matrix_memory_program_sha256="e" * 64,
                hardware_resident_cta_limit=ctas, issue_residency=dict(capacity=ctas, packed=1, unpacked=1),
                synchronous_local_only=True, closure=dict(operations=operations, conversion_routes=[]),
                normal_memory_accesses=loads, normal_shared_bytes=4096, matrix_operand_bindings={"body": bindings},
                memory_regions={"body": {"nominal": (packets, 1024), "segment-upper": (packets * 2, 2048),
                                         "masked-empty": (0, 0)}})


@pytest.fixture
def staged_price(monkeypatch):
    def price(closure, _profile, issue_partitions, _scratch):
        assert len(closure["operations"]) == 4
        endpoint = dict(issue_ns=8 / issue_partitions, dependency_ns=11., cta_barriers=1)
        return {"body": [dict(bounds=(endpoint, endpoint)) for _ in range(2)]}

    monkeypatch.setattr(pipeline, "scoped_transport", price)


def compare(left, right):
    return pipeline.compare_matrix_pipeline(left, right, [MAP, MAP], PROFILE)


def test_residency_tail_and_vmem_growth_survive_a_better_per_wave_footprint(staged_price):
    report = compare(arm(4, packets=12), arm(8, packets=17))
    assert report["available"] and not report["decision_authority"]
    section, = report["regions"]
    rows = section["scenarios"]
    assert {row["ctas"] for row in rows} == {2, 3}
    tail = next(row for row in rows if (row["ctas"], row["mode"], row["slots"]) == (3, "capacity", 2))
    assert tail["resident_batches"] == [(1, 1), (1, 1)]
    assert tail["partition_rounds"] == [3, 6]
    assert tail["template_ready_waves"] == [8, 16]
    nominal = next(row for row in tail["priced_endpoints"] if row["memory"] == "nominal")
    assert nominal["reference"]["global_wave_packets"] == 36
    assert nominal["candidate"]["global_wave_packets"] == 51
    assert nominal["reference"]["matrix_issue"] == nominal["candidate"]["matrix_issue"]
    assert nominal["minimum_delta_ns"] < 0.


def test_instruction_without_tariff_keeps_geometry_and_different_issue_domains_open():
    report = compare(arm(4, kind=UNPRICED), arm(8, kind=UNPRICED, packets=17))
    assert UNPRICED not in pipeline.matrix_tariffs(PROFILE)
    assert report["missing_tariffs"] == [UNPRICED]
    assert not report["available"] and not report["decision_authority"]
    section, = report["regions"]
    assert section["reason"] == "unverified-common-matrix-tariff-domain"
    assert section["nominal_feed_per_cta"] == [(12, 1024), (17, 1024)]
    assert all(not row["priced_endpoints"] for row in section["scenarios"])


def test_unknown_price_cancellation_requires_the_same_issue_and_release_in_each_arm(staged_price):
    old = arm(4, kind=UNPRICED, packets=24)
    new = arm(4, kind=UNPRICED, packets=12)
    result = compare(old, new)
    assert result["available"] and not result["decision_authority"]
    quotes = result["regions"][0]["scenarios"][0]["priced_endpoints"]
    assert all(row["common_unknown_price"] for row in quotes)
    # A common symbolic serial charge cannot simply be removed when the
    # longest path is allowed to hide it. The unmatched branch stays open.
    old, new = ((5., Counter({"typed": 4})),), ((3., Counter({"typed": 5})),)
    assert pipeline._difference(old, new) is None
    assert pipeline._difference(new, old) == -2.
    assert pipeline._difference(old, ((3., Counter({"typed": 4})),)) == 2.


def test_unbound_explicit_lds_and_nonlocal_conversion_do_not_grant_overlap():
    left, right = arm(4), arm(8, bound=False)
    right["closure"]["conversion_routes"].append(dict(
        available=True, route="warp-shuffle", frequency={"control_region": "body"}))
    report = compare(left, right)
    assert not report["available"]
    section, = report["regions"]
    assert "unbound-explicit-local-dependency" in section["dependencies"][1]
    assert "unbound-nonlocal-conversion-dependency" in section["dependencies"][1]
    assert section["reason"] == "unpaired-matrix-operand-release"
    assert all(not row["priced_endpoints"] for row in section["scenarios"])


def test_different_logical_visits_keep_paired_component_unavailable():
    other = dict(proved=True, region_map={"body": [dict(token="other", multiplier=1)]})
    report = pipeline.compare_matrix_pipeline(arm(4), arm(8), [MAP, other], PROFILE)
    assert not report["available"]
    assert report["reason"] == "different-logical-matrix-tiles-or-visits"


def test_only_private_matrix_visits_block_the_shared_region_quote(staged_price):
    tree = dict(kind="root", region_id="body", children=[])
    private = {"body": [dict(kind="branch", region_id="arm:candidate/branch", children=[])]}
    left = MAP | dict(source_tree=tree)
    right = left | dict(private_attachments=private)
    report = pipeline.compare_matrix_pipeline(arm(4), arm(8), [left, right], PROFILE)
    assert report["available"]
    right["region_map"] = {"body": [dict(token="arm:candidate/dot", multiplier=1)]}
    report = pipeline.compare_matrix_pipeline(arm(4), arm(8), [left, right], PROFILE)
    assert not report["available"]
    assert report["reason"] == "unpaired-matrix-visits"


def test_matching_operand_numbers_need_a_common_logical_memory_program():
    left, right = arm(4), arm(8)
    right["matrix_memory_program_sha256"] = "c" * 64
    report = compare(left, right)
    assert not report["available"]
    assert report["regions"][0]["reason"] == "unpaired-matrix-feed-program"
    assert pipeline.source_pipeline_windows(report) == {}


@pytest.mark.parametrize("missing", ["mode", "region"])
def test_incomplete_memory_inventory_is_not_zero_priced(staged_price, missing):
    left, right = arm(4), arm(8)
    if missing == "mode":
        del right["memory_regions"]["body"]["segment-upper"]
    else:
        del right["memory_regions"]["body"]
    report = compare(left, right)
    assert not report["available"]
    assert report["reason"] == f"unavailable-matrix-feed-memory-{missing}"
    assert pipeline.source_pipeline_windows(report) == {}


@pytest.mark.parametrize("complete", [False, True])
def test_frozen_source_uses_only_complete_pipeline_scenarios(monkeypatch, staged_price, complete):
    def estimate(module, row, *_args):
        width = row["num_warps"]
        data = arm(width, packets=12 if row is baseline else 48, bound=row is baseline or complete)
        data.update(normal_sha256=module, balanced_ctas_per_cu=3, partitions=4,
                    register_pressure=dict(active_matrix_waves=width, overflow_words_per_lane=(0, 0)),
                    dot_regions={"body": [(32, 2, 16 // width, BF16)]})
        return data

    def regional(arm, *_args, **_kwargs):
        value = 20. if arm["width"] == 4 else 10.
        return {"body": (value, value)}

    baseline = dict(num_warps=4, trial=0)
    other = dict(num_warps=8, trial=0, materialized_input_sha256="candidate")
    source = SimpleNamespace(str_nodebug=lambda: "tt.dot")
    profile = SimpleNamespace(layout_execution_context="bound")
    certificate = dict(proved=True, control_sha256="pair", priced_region_ids=["body"],
                       region_tree=dict(kind="root", region_id="body", children=[]))
    monkeypatch.setattr(pricing, "physical_profile", lambda _options: PROFILE)
    monkeypatch.setattr(pricing, "observe_source_visits", lambda *_args, **_kwargs: {})
    monkeypatch.setattr(pricing, "map_normal_visits", lambda _src, mod, *_a, **_k:
                        MAP | dict(normal_sha256=mod, nonempty_regions=["body"]))
    monkeypatch.setattr(pricing, "pair_visit_mappings", lambda *_args: certificate)
    monkeypatch.setattr(pricing, "estimate_normal_arm", estimate)
    monkeypatch.setattr(pricing, "attach_normal_sync_prices", lambda price, *_args: price)
    monkeypatch.setattr(pricing, "_supported_spill_modes", lambda *_args: ("none",))
    monkeypatch.setattr(pricing, "_unpriced_spill_risk", lambda *_args: None)
    monkeypatch.setattr(pricing, "price_normal_regions", regional)
    report = pricing.compare_frozen_pool(source, baseline, [other], profile, [9], None,
                                         lambda row: str(row["num_warps"]), None,
                                         dict(layout_only=True, source_sha256="source"))
    row, = report["candidates"]
    assert row["admitted"] is not complete
    scenarios = row["matrix_pipeline"]["source_price_scenarios"]
    assert bool(scenarios) is complete
    if complete:
        assert row["reason"] == "possible-regression-under-shared-visits"
        assert set(scenarios) <= row["region_deltas_ns"].keys()
        assert set(scenarios) <= set(row["visit_binding"]["scenarios"])
        assert any(row["region_deltas_ns"][scenario]["body"][0] < 0. for scenario in scenarios)


def test_signed_int8_tariff_is_independent_and_geometry_specific():
    kind = "i8_i32_16x16x32"
    tariffs = pipeline.matrix_tariffs(PROFILE)
    pair = tariffs[kind]
    assert 0. < pair[0] < pair[1] == pair[2]
    assert pair == pipeline.matrix_tariffs(dict(PROFILE, matrix_ns=555.))[kind]
    assert not set(tariffs).intersection({UNPRICED, "u8_i32_16x16x32", "i8_f32_16x16x32"})
    assert arm(4, kind=kind)["missing_matrix_tariffs"] == []
    issue, ready = supply.matrix_cost([(32, 2, 4, kind)], tariffs, 4, 4, 1, 1, 0)
    assert issue == 8 * pair[0]
    assert ready == 2 * pair[2]
    single, _ = supply.matrix_cost([(32, 8, 1, kind)], tariffs, 4, 4, 1, 1, 0)
    assert single == 8 * pair[1]


def test_typed_int8_does_not_inherit_bf16_price_or_change_decision_ownership(staged_price):
    kind = "i8_i32_16x16x32"
    report = compare(arm(4, kind=kind), arm(8, kind=kind, packets=17))
    assert report["missing_tariffs"] == []
    assert not report["decision_authority"]
