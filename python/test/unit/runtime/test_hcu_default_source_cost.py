"""Cover source-only pairing, normal physical gates, and deployment order."""

import pytest

pricing = pytest.importorskip("triton.backends.hcu.layout_default_source_cost")
algebra = pytest.importorskip("triton.backends.hcu.layout_shared_loop_cost")


def physical(width, maximum, peak):
    return dict(width=width, resident_cta_limit=maximum, register_pressure=dict(active_matrix_waves=width,
                overflow_words_per_lane=tuple(max(0, value - 256) for value in peak)))


def test_independent_register_and_wave_limits_are_kept_for_cross_width():
    ref = physical(8, 1, (640, 745))
    assert pricing.physical_regression(ref, physical(4, 1, (1190, 1400)), 4) == (
        "lost-normal-ready-wave-reserve-under-register-overflow")
    assert pricing.physical_regression(ref, physical(4, 2, (500, 500)), 4) == (
        "lost-normal-ready-wave-reserve-under-register-overflow")
    assert pricing.physical_regression(ref, physical(2, 4, (240, 250)), 4) == (
        "lost-normal-matrix-issue-partitions")
    assert pricing.physical_regression(physical(4, 2, (640, 745)), physical(8, 1, (500, 600)), 4) is None


def test_scope_join_uses_independent_physical_regions_and_balanced_slots(monkeypatch):
    reference = physical(8, 1, (230, 240))
    candidate = physical(4, 2, (210, 225))
    reference["label"], candidate["label"] = "reference", "candidate"
    mapping = tuple(dict(proved=True, region_map={
        name: [dict(token="same-source-visit", multiplier=1)]})
                    for name in ("reference", "candidate"))

    def costs(arm, _profile, slots, _mode, _overlap):
        value = 20. if arm is reference else 20. - min(slots, arm["resident_cta_limit"])
        return {arm["label"]: (value, value)}

    monkeypatch.setattr(pricing, "price_normal_regions", costs)
    source = {"priced_region_ids": ["same-source-visit"]}
    values = pricing._project_pair(reference, candidate, mapping, source, {})
    assert len(values) == 12
    assert values["slots-1-1-1/nominal/serial-ready"]["same-source-visit"] == (1., 1.)
    assert values["slots-2-1-2/nominal/serial-ready"]["same-source-visit"] == (2., 2.)


def test_unresolved_scoped_visit_price_yields_only_without_hard_resources_or_event_price():
    good = dict(num_warps=4, trial=0, admitted=True, normal_sha256="n",
                reference_normal_sha256="off-n", control_sha256="scope")
    event = dict(num_warps=4, trial=0, comparable=False, blocked=False, materialized_input_sha256="early")
    stale = event | dict(source="scoped-estimate-shared-visits", admitted=False,
                         rejection="possible-regression-under-shared-visits")
    model, pool = {"candidates": [good]}, {"decisions": [stale]}
    assert pricing.freeze_source_order(model, pool, [event])["admitted"][0]["normal_projection_sha256"] == "n"
    hard = {"evidence": {"candidate_admission": [event | {"rejected": ["lost-resident-waves"]}]}}
    assert not pricing.freeze_source_order(model, pool, [event], hard)["admitted"]
    assert not pricing.freeze_source_order(model, pool, [event | {"comparable": True}])["admitted"]
    stale.update(blocked=True, rejection="single-CTA matrix issue supply loss")
    assert not pricing.freeze_source_order(model, pool, [event])["admitted"]


def test_pareto_order_only_removes_arms_with_eligible_dominators():
    rows = [dict(num_warps=8, trial=t, admitted=True, normal_sha256=str(t), reference_normal_sha256="off",
                 control_sha256="control") for t in (4, 6, 8)]
    events = [dict(row, materialized_input_sha256=str(row["trial"]), comparable=False, blocked=False) for row in rows]
    pool = {"decisions": [dict(event, source="unified-event-calendar") for event in events]}
    model = dict(candidates=rows, pareto_dominance=[dict(better=(8, 6), worse=(8, 4))])
    assert [row["trial"] for row in pricing.freeze_source_order(model, pool, events)["admitted"]] == [6, 8]
    events[1]["blocked"] = True
    assert [row["trial"] for row in pricing.freeze_source_order(model, pool, events)["admitted"]] == [4, 8]


def test_known_visits_and_zero_activity_scenario_are_supported_without_numeric_kernel_ratio():
    cert = dict(proved=True, control_sha256="frozen", priced_region_ids=["root", "iteration"], operations=[],
                region_tree=dict(kind="root", region_id="root", children=[
                    dict(kind="loop", region_id="loop", trip_count=3,
                         children=[dict(kind="sequence", region_id="iteration", children=[])])]))
    scenarios = {"empty": {"root": (0, 0), "iteration": (0, 0)},
                 "dense": {"root": (0, 0), "iteration": (2, 2)}}
    verdict = algebra.compare_same_control(cert, scenarios, require_unknown=False,
                                           require_strict_scenarios=False)
    assert verdict["admitted"]
    assert verdict["scenarios"]["empty"]["minimum_delta_ns"] == 0
    assert verdict["scenarios"]["dense"]["minimum_delta_ns"] == 6
    assert "speedup" not in verdict


def test_incomplete_allocation_is_an_audit_record_without_wave_loss():
    reference = physical(8, 1, (200, 220))
    candidate = physical(8, 1, (280, 300))
    for arm in (reference, candidate):
        arm["register_pressure"]["spill_price_available"] = True
    candidate["register_pressure"]["spill_work"] = {"packed_unaccounted_pressure_words": 12,
                                                      "unpacked_unaccounted_pressure_words": 0}
    assert pricing.physical_regression(reference, candidate, 4) is None
    assert pricing._supported_spill_modes(reference, candidate) == ("none", "unpacked-plan")


def test_cached_region_prices_use_each_pairs_current_visit_mapping(monkeypatch):
    old = physical(4, 1, (200, 220))
    new = physical(4, 1, (200, 220))
    old["regions"], new["regions"] = {"ref": (4., 4.)}, {"cand": (1., 1.)}

    def costs(arm, *args, **kwargs):
        return arm["regions"]

    monkeypatch.setattr(pricing, "price_normal_regions", costs)
    pair = {"priced_region_ids": ["common", "private"]}
    common = {"proved": True, "region_map": {"ref": [{"token": "common", "multiplier": 1}]}}
    private = {"proved": True, "region_map": {"ref": [{"token": "private", "multiplier": 1}]}}
    candidate = {"proved": True, "region_map": {"cand": [{"token": "common", "multiplier": 1}]}}
    for mapping, expected in [(common, {"common": (3., 3.), "private": (0., 0.)}),
                              (private, {"common": (-1., -1.), "private": (4., 4.)}),
                              (common, {"common": (3., 3.), "private": (0., 0.)})]:
        quotes = pricing._project_pair(old, new, (mapping, candidate), pair, {})
        assert all(row == expected for row in quotes.values())


@pytest.mark.parametrize("audit", [False, True])
def test_only_independent_negative_or_physical_guard_skips_segment_geometry(monkeypatch, audit):
    from types import SimpleNamespace

    baseline = {"num_warps": 4, "trial": 0}
    rows = [{"num_warps": 4, "trial": i, "materialized_input_sha256": str(i)} for i in (1, 2, 3)]
    bounds = {0: (10., 12., 8.), 1: (10., 15., 7.), 2: (11., 16., 9.), 3: (9., 18., 4.)}
    observed = []

    def arm(_module, row, *_args):
        trial = row["trial"]
        return physical(4, 1, (200, 220)) | dict(
            normal_sha256=str(trial), normal_shared_bytes=0, hardware_resident_cta_limit=1,
            balanced_ctas_per_cu=1, trial=trial, segment_geometry_applicable=True,
            dot_regions={"r": [(8, None, None, "f16")]},
            costs=bounds[trial])

    def costs(arm, _profile, _slots, mode, _overlap, **_kwargs):
        independent, coarse, exact = arm["costs"]
        value = (exact if arm.get("refined") else coarse) if mode == "segment-upper" else independent
        return {"r": (value, value)}

    def refine(arm, *_args):
        observed.append(arm["trial"])
        return arm | {"refined": True, "_regional_price_cache": {}}, "tightened"

    pairs = {"proved": True, "control_sha256": "shared", "priced_region_ids": ["root"],
             "region_tree": {"kind": "root", "region_id": "root", "children": []}}
    monkeypatch.setattr(pricing, "physical_profile", lambda _opts: {"partitions": 4})
    monkeypatch.setattr(pricing, "observe_source_visits", lambda *_a, **_kw: {})
    monkeypatch.setattr(pricing, "map_normal_visits", lambda _source, module, *_a, **_kw: {
        "proved": True, "normal_sha256": str(module), "region_map": {"r": [{"token": "root", "multiplier": 1}]} })
    monkeypatch.setattr(pricing, "pair_visit_mappings", lambda *_a: pairs)
    monkeypatch.setattr(pricing, "estimate_normal_arm", arm)
    monkeypatch.setattr(pricing, "attach_normal_sync_prices", lambda price, *_args: price)
    monkeypatch.setattr(pricing, "refine_normal_segment_prices", refine)
    monkeypatch.setattr(pricing, "price_normal_regions", costs)
    monkeypatch.setattr(pricing, "physical_regression",
                        lambda _old, new, _parts: "lost-normal-matrix-issue-partitions" if new["trial"] == 3 else None)
    source = SimpleNamespace(str_nodebug=lambda: "tt.dot")
    options = SimpleNamespace(layout_execution_context="")
    report = pricing.compare_frozen_pool(source, baseline, rows, options, [1], None,
                                         lambda row: row["trial"], None,
                                         {"layout_only": True, "source_sha256": "frozen"},
                                         audit_all_segments=audit)
    win, regression, constrained = report["candidates"]
    assert observed == ([0, 1, 2, 3] if audit else [0, 1])
    assert win["admitted"]
    assert win["nominal_comparison"]["reason"] == "no-strict-benefit-in-required-service-scenarios"
    assert not regression["admitted"] and not constrained["admitted"]
    assert regression["segment_refinement"]["cutoff"] == "nonsector-regression"
    assert constrained["segment_refinement"]["cutoff"] == "physical-guard"
    sector = regression["region_deltas_ns"]["slots-1-1-1/segment-upper/issue-ready"]
    # The skipped later arm continues to use the original coarse reference.
    assert sector == {"root": (-1., -1.) if audit else (-4., -4.)}


def test_unpriced_increase_keeps_unknown_scratch_cost_instead_of_free_credit():
    maps = tuple(dict(region_map={region: [dict(token="common")]}) for region in ("old", "new"))
    reference = {"register_pressure": {"spill_work": {"pressure_by_normal_region": {"old": [44, 87, 10, 12]}}}}
    candidate = {"register_pressure": {"spill_work": {"pressure_by_normal_region": {"new": [44, 87, 10, 12]}}}}
    status = pricing._unpriced_spill_risk(reference, candidate, maps, ("none",))
    assert status["nonincrease"] and "unbounded_extra_cost" not in status
    candidate["register_pressure"]["spill_work"]["pressure_by_normal_region"]["new"][1] += 1
    status = pricing._unpriced_spill_risk(reference, candidate, maps, ("none",))
    assert not status["nonincrease"]
    assert status["candidate_extra_scratch_cost_upper_ns"] is None
    assert status["unbounded_extra_cost"] is True
    assert pricing._unpriced_spill_risk(reference, candidate, maps, pricing.SPILL_MODES) is None


def test_missing_scratch_tariff_does_not_make_complete_simulation_free(monkeypatch):
    monkeypatch.setattr(pricing, "PRIVATE_SCRATCH", None)
    arm = physical(8, 1, (280, 300))
    arm["register_pressure"]["spill_work"] = dict(packed_unaccounted_pressure_words=0,
                                                  unpacked_unaccounted_pressure_words=0)
    assert pricing._supported_spill_modes(arm, arm) == ("none",)
