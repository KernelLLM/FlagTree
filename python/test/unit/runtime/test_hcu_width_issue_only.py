"""Synthetic checks for the equal-payload ordinary-layout issue check."""
from types import SimpleNamespace

import pytest
from triton.backends.hcu import layout_width_cost as wc


def requests(loads, stores=0, *, size=1600, region="r"):
    ops = []
    for kind, count in (("load", loads), ("store", stores)):
        if count:
            ops.append(dict(operation=len(ops), kind=kind, control_region=region, bound_available=True,
                            charged_wave_packets=count, charged_payload_bytes=size // 2 if loads and stores else size,
                            maximum_wave_issue_slots=64, maximum_aligned_segment_requests=128, segment_bytes=16))
    return dict(schema="hcu-early-region-memory-request-bounds-v1", operations=ops)


def arm(width, packets, groups, *, writes=0, footprint=32, payload=1024):
    values = [payload, packets, 0, groups, 0, 0, 0, 0, 0, writes, 0]
    return dict(issue_requests=requests(packets, size=payload), width=width, totals=values, regions={"r": values},
                resident=8, peak=8, program=[], shared=0,
                elements_per_lane=[footprint], normal_sha256=str(width), normal_with_abi_sha256=str(width) + "abi")


def margin(w=2, trial=0):
    return dict(num_warps=w, trial=trial, source=wc.RESOURCE_ADMISSION_SOURCE,
                rejection=wc.RESOURCE_NOMINAL_MARGIN, resource_rejections=[wc.RESOURCE_NOMINAL_MARGIN],
                comparable=True, evidence_sources=[], materialized_input_sha256="frozen", admitted=False)


def test_equal_payload_strict_dual_relief():
    a, b = arm(4, 15, 18), arm(2, 10, 14)
    assert wc._equal_payload_issue(margin(), a, b, wc.compare(a, b, 4)) == 18 / 14
    for v in [arm(2, 15, 12), arm(2, 10, 18), arm(2, 10, 0), arm(2, 10, 14, payload=924), arm(4, 10, 14)]:
        assert wc._equal_payload_issue(margin(), a, v, 1) is None
    assert wc._equal_payload_issue(margin(), a, b, None) is None
    for row in [margin(trial=1), margin() | dict(comparable=False), margin() | dict(resource_rejections=["risk"]),
                margin() | dict(source="unified-event-calendar")]:
        assert wc._equal_payload_issue(row, a, b, 1) is None
    a["regions"]["other"] = arm(4, 9, 19)["totals"]
    b["regions"]["other"] = arm(2, 9, 10)["totals"]
    assert wc._equal_payload_issue(margin(), a, b, 1) is None


def test_margin_and_independent_regions():
    a, b = arm(4, 11, 14), arm(2, 10, 10)
    assert wc._equal_payload_issue(margin(), a, b, wc.compare(a, b, 4)) is None
    a = arm(4, 12, 14)
    assert wc._equal_payload_issue(margin(), a, b, wc.compare(a, b, 4)) == 1.2
    assert wc._equal_payload_issue(margin(), a, b, 1.02) is None
    a["regions"]["left"] = arm(4, 20, 10)["totals"]
    b["regions"]["left"] = arm(2, 10, 10)["totals"]
    assert wc._equal_payload_issue(margin(), a, b, 1.0) is None


@pytest.mark.parametrize("enabled,other,exits,expected", [
    (True, None, {}, [2, 4]),
    (True, "primary", {}, [1]),
    (True, "secondary", {}, [1]),
    (False, None, {}, []),
    (True, None, {"wave_secondary": {}}, []),
    (True, None, {"backend_attempts": [{}]}, []),
])
def test_ordinary_issues_last(monkeypatch, enabled, other, exits, expected):
    from triton.backends.hcu.layout_wave_risk import filter_queue, RESERVE
    data = {8: arm(8, 32, 36, payload=1600), 2: arm(2, 22, 30, payload=1600),
            4: arm(4, 28, 28, payload=1600)}
    if other:
        payload = 1500 if other == "secondary" else 1200
        data[8]["totals"][2] = data[2]["totals"][2] = data[4]["totals"][2] = 1600 - payload
        data[1] = arm(1, 22, 30, payload=payload)
    records = [margin(w) for w in data if w != 8] + [margin(2, 1)]
    pool = dict(reference=(8, 0), admitted=[], decisions=records, uncovered=[], reference_identity={})
    report = dict(unified_baseline=margin(8), unified_cost=pool, initial_num_warps=8, unified_rows=records,
                  unified_event_evidence=[d | dict(rejection="missing-reference-cost") for d in records]) | exits
    opts = SimpleNamespace(num_warps=8, layout_analytic_width_secondary=True, layout_analytic_width_issue=enabled,
                           layout_analytic_secondary_admission=True)
    monkeypatch.setattr(wc, "physical_profile", lambda options: dict(partitions=4))

    def observe(row, *rest):
        assert row["trial"] == 0
        return data[row["num_warps"]]

    monkeypatch.setattr(wc, "_observe", observe)
    chosen = wc.refine(pool, report, opts, None, None, None, None)["admitted"]
    assert [q["num_warps"] for q in chosen] == expected
    audit = report["width_cost"]
    assert ("issue_review" in audit) == (expected == [2, 4])
    if expected == [2, 4]:
        assert all(check["safe"] for check in audit["issue_read_checks"])
        assert all(row["original_pressure_ratio"] == 1. for row in audit["candidates"])
        assert all(row["trial"] == 0 for row in chosen)
        kept, removed = filter_queue(chosen, {(2, 0): {"physical_guard": RESERVE}}, {}, "reserve-service")
        assert removed[0]["reason"] == RESERVE and all(c["num_warps"] != 2 for c in kept)


def test_issue_option_and_cache_identity(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.runtime._layout_model_context import bind_context
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    opts = dict(layout_execution_context=bind_context({}, [], (32,)))
    on = backend.parse_options(dict(opts))
    off = backend.parse_options(dict(opts, layout_analytic_width_issue=False))
    assert on.layout_analytic_width_issue and not off.layout_analytic_width_issue and on.hash() != off.hash()
    assert off.layout_analytic_width_secondary and off.layout_analytic_secondary_admission
    assert off.layout_analytic_wave_risk == on.layout_analytic_wave_risk == "reserve-service"
    assert not backend.parse_options({}).layout_analytic_width_issue
    for k in ("layout_analytic_width_cost", "layout_analytic_width_secondary"):
        assert not backend.parse_options(opts | {k: False}).layout_analytic_width_issue
    with pytest.raises(ValueError):
        backend.parse_options(opts | {"layout_analytic_width_issue": 1})


@pytest.mark.parametrize("left,right,expected", [
    ((16, 6), (16, 2), False),
    ((16, 6), (10, 7), False),
    ((16, 6), (10, 6), True),
    ((16, 6), (10, 4), True),
    ((16, 6), (10, 0), False),
    ((20, 0), (13, 0), True),
    ((0, 20), (0, 13), False),
])
def test_load_and_store_demand(left, right, expected):
    def mix(q):
        return wc._issue_mix(requests(*q), {"r": [1600, sum(q)]})

    a, b = mix(left), mix(right)
    assert wc._read_relief(a, b) == expected
    assert not wc._read_relief(a, {"other": b["r"]})
    assert not wc._read_relief(a | {"s": a["r"]}, b | {"s": a["r"]})
    assert not wc._read_relief({}, {})
    assert not wc._read_relief(a, {"r": b["r"] | dict(load_bytes=600, store_bytes=1000)})


@pytest.mark.parametrize("error", ["missing", "schema", "unproved", "duplicate", "packets", "bytes",
                                   "slots", "segment", "region", "boolean", "wrong-kind", "fraction"])
def test_untrusted_directional_bounds(error):
    r = requests(10, 4)
    op = r["operations"][1]
    if error == "missing":
        r = None
    elif error == "schema":
        r["schema"] = "unknown"
    else:
        op.update({"unproved": dict(bound_available=False), "duplicate": dict(operation=0),
                   "packets": dict(charged_wave_packets=9), "bytes": dict(charged_payload_bytes=990),
                   "slots": dict(maximum_wave_issue_slots=3), "segment": dict(segment_bytes=0),
                   "region": dict(control_region="other"), "boolean": dict(charged_wave_packets=False),
                   "wrong-kind": dict(kind="atomic"), "fraction": dict(maximum_wave_issue_slots=8.5)}[error])
    with pytest.raises(ValueError):
        wc._issue_mix(r, {"r": [1600, 14]})


@pytest.mark.parametrize("change", ["missing", "write-only", "read-relief"])
def test_guard_at_original_queue_boundary(monkeypatch, change):
    before, after = arm(8, 24, 44, payload=1600), arm(2, 16, 33, payload=1600)
    before["issue_requests"] = requests(14, 10)
    after["issue_requests"] = requests(10, 6) if change == "read-relief" else requests(14, 2)
    if change == "missing":
        after.pop("issue_requests")
    prev = margin()
    pool = dict(reference=(8, 0), admitted=[], decisions=[prev], uncovered=[], reference_identity={})
    report = dict(unified_baseline=margin(8), unified_cost=pool, initial_num_warps=8, unified_rows=[prev],
                  unified_event_evidence=[prev | dict(rejection="missing-reference-cost")])
    options = SimpleNamespace(num_warps=8, layout_analytic_width_secondary=True, layout_analytic_width_issue=True,
                              layout_analytic_secondary_admission=True)
    monkeypatch.setattr(wc, "physical_profile", lambda opts: dict(partitions=4))
    monkeypatch.setattr(wc, "_observe", lambda row, *args: (before if row["num_warps"] == 8 else after).copy())
    result = wc.refine(pool, report, options, None, None, None, None)
    check, = report["width_cost"]["issue_read_checks"]
    assert ("unavailable" in check) == (change == "missing")
    assert check["safe"] == (change == "read-relief")
    if check["safe"]:
        assert result["admitted"][0]["num_warps"] == 2
        assert report["width_cost"]["issue_review"]["policy"] == "equal-payload-issue-read-v2"
    else:
        assert result is pool
        assert not result["admitted"] and "issue_review" not in report["width_cost"]
        assert report["width_cost"]["candidates"][0]["pressure_ratio"] == 1.
