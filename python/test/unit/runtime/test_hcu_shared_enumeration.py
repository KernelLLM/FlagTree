"""The shared layout may change, the ordinary computation and launch may not."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_shared_operand import (
    POLICY,
    _compare, _replace, _tag, proposals, SharedOperand, _sources, _signature, _domain, _price_key, _shortlist,
)
from triton.backends.hcu.layout_unified_scoring import ordinary_event_identity
from triton.backends.hcu.layout_wave_decision import WaveProposal
from triton.backends.hcu.layout_wave_risk import RESERVE, filter_queue

SCALAR = dict(vec=1, per_phase=1, max_phase=1, order=[1, 0])
VECTOR = dict(vec=2, per_phase=2, max_phase=4, order=[0, 1])
A, B = _tag(SCALAR), _tag(VECTOR)
DECLARATION = "#example = " + A
MODULE = "\n".join((DECLARATION, "%a = ttg.local_alloc : () -> !ttg.memdesc<64x64xf16, #example, #smem>",
                    "%b = ttg.local_load %a : !ttg.memdesc<64x64xf16, #example, #smem> -> "
                    "tensor<64x64xf16, #ttg.dot_op<{opIdx = 0}>>", "ttg.local_dealloc %a : !ttg.memdesc<#example>"))


def test_exactly_one_named_encoding_is_changed():
    alt = _replace(MODULE, A, B)
    assert alt.replace(B, A) == MODULE
    assert alt.splitlines()[1:] == MODULE.splitlines()[1:]


@pytest.mark.parametrize("bad", [
    MODULE + "\n" + DECLARATION, MODULE + "\n#v = " + B, MODULE.replace("local_load", "memdesc_trans"),
    MODULE + "\nttg.async_copy_global_to_local", MODULE.replace("ttg.dot_op", "ttg.blocked"),
    MODULE.replace("local_dealloc", "local_alloc"), MODULE.replace("local_alloc", "local_store"),
    MODULE + "\nunknown %v : !ttg.memdesc<#example>", MODULE.replace("local_load", "memdesc_subslice"),
])
def test_descriptors_must_be_local_and_unambiguous(bad):
    with pytest.raises(ValueError):
        _replace(bad, A, B)


def operand(layout, shape=(32, 64), slot="lhs", **params):
    size = layout["vec"]
    read = dict(available=True, lane_bytes=size * 2, packets_per_wave=8 // size, logical_bank_rounds=2)
    read.update(params)
    side = dict(shared_layout=layout, read=read)
    return dict(dots=[dict(instruction_tile=[16, 16, 16], service="tile", lhs_shape=shape, rhs_shape=shape,
                           observed_operand_supply={slot: side})])


@pytest.mark.parametrize("bad", [dict(vec=0), dict(max_phase=3), dict(per_phase=-1), dict(order=[0, 0])])
def test_only_canonical_two_dimensional_attributes(bad):
    with pytest.raises(ValueError):
        _tag(dict(VECTOR, **bad))


def ledger(n, lane, rounds):
    return dict(issued_lane_bytes=n * lane * 64, wave_packets=n, known_bank_rounds=n * rounds,
                unknown_bank_wave_packets=0,
                packet_classes=[dict(lane_bytes=lane, bank_rounds=rounds, wave_packets=n)])


def arm(variant):
    return dict(lds_read=ledger(4, 4, 1) if variant else ledger(8, 2, 3),
                lds_write=ledger(4, 2, 2) if variant else ledger(2, 4, 1),
                cta_barriers=2, global_payload_bytes=4096)


def rates(write_cost=1., read_cost=1.):
    return {("read", 2, 3): {"issue_ns": 1.}, ("read", 4, 1): {"issue_ns": read_cost},
            ("write", 4, 1): {"issue_ns": 2.}, ("write", 2, 2): {"issue_ns": write_cost}}


@pytest.mark.parametrize("write_cost", [0.75, 1.])
def test_shared_write_cost_may_fall_or_stay_flat(write_cost):
    out = _compare({"a": arm(False), "b": arm(False)}, {"a": arm(True), "b": arm(False)}, rates(write_cost))
    assert list(out) == ["a"]
    assert out["a"]["serial"] == 12 / (4 + 4 * write_cost)
    assert out["a"]["overlapped"] == 2


def test_read_savings_cannot_pay_for_extra_writes_in_any_region():
    # Read 8 -> 4, write 4 -> 6. Both sum and max still improve.
    left = {"pre": arm(False), "loop": arm(False)}
    right = {"pre": arm(True), "loop": arm(True)}
    right["pre"]["lds_write"] = ledger(2, 4, 1)
    with pytest.raises(ValueError, match="increased shared write"):
        _compare(left, right, rates(1.5))


def test_previous_service_guards_still_apply():
    with pytest.raises(ValueError, match="overlapping"):
        # Total falls 12 -> 10, but the write stream alone exceeds the old peak.
        _compare({"a": arm(False)}, {"a": arm(True)}, rates(2.25, .25))
    with pytest.raises(ValueError, match="insufficient"):
        _compare({"a": arm(False)}, {"a": arm(True)}, rates(1.75))


@pytest.mark.parametrize("change", ["path", "unpriced", "unknown", "counts", "bytes", "other", "rounds", "same"])
def test_no_offset_across_regions_and_no_credit_for_unknown_work(change):
    a = {k: arm(False) for k in ("pre", "inner")}
    b = {k: arm(True) for k in a}
    r = rates()
    if change == "path":
        del b["inner"]
    elif change == "unpriced":
        r["read", 4, 1]["issue_ns"] = float("nan")
    elif change == "unknown":
        b["inner"]["lds_read"]["unknown_bank_wave_packets"] = 2
    elif change == "counts":
        b["inner"]["lds_read"]["wave_packets"] += 1
    elif change == "bytes":
        b["inner"]["lds_read"]["issued_lane_bytes"] -= 1
    elif change == "other":
        b["inner"]["cta_barriers"] += 1
    elif change == "rounds":
        b["inner"]["lds_write"]["known_bank_rounds"] += 1
    else:
        b = deepcopy(a)
    with pytest.raises(ValueError):
        _compare(a, b, r)


@pytest.mark.parametrize("block", ["secondary", "admitted", "removed", "backend", "policy", "target", "grid"])
def test_never_reopen_a_covered_or_rejected_decision(block):
    opts = SimpleNamespace(arch="gfx936", num_ctas=1, warp_size=64, layout_analytic_mmac_operand_placement=False,
                           layout_analytic_replicated_reads=False)
    report = dict(width_cost=dict(reference=dict(program=[1])), wave_risk=dict(policy="reserve-service"),
                  unified_cost=dict(admitted=[]))
    if block == "secondary":
        report["wave_secondary"] = {"primary_fallback": "default"}
    if block == "admitted":
        report["unified_cost"]["admitted"] = [1]
    if block == "removed":
        report["wave_risk"]["removed"] = [1]
    if block == "backend":
        report["backend_attempts"] = [1]
    if block == "policy":
        report["wave_risk"]["policy"] = "off"
    if block == "target":
        opts.arch = "other"
    if block == "grid":
        opts.num_ctas = 2
    assert list(proposals(report, opts, (), *([None] * 7))) == []
    assert "shared_operand" not in report


def test_reserve_veto_is_preserved():
    q = dict(num_warps=2, trial=0, source=POLICY)
    normal = {(2, 0): {"physical_guard": RESERVE}}
    kept, reasons = filter_queue([q], normal, {}, "reserve-service")
    assert not kept and reasons[0]["reason"] == RESERVE


def test_launch_binding_and_spill_guard():
    m = SimpleNamespace(str_nodebug=lambda: "original", verify=lambda: True)
    parent = ordinary_event_identity(m, [])
    post = SharedOperand(42, parent, {"derived": 1}, 128)
    assert post.bind(m, dict(tensordesc_meta=[])) == (42, post.binding)
    with pytest.raises(ValueError):
        post.bind(m, dict(tensordesc_meta=[1]))
    asm = ".vgpr_spill_count: 0\n.sgpr_spill_count: 0\n.private_segment_fixed_size: 0"
    post.check_backend({"amdgcn": (None, asm)}, dict(shared=128))
    for invalid in ("", asm.replace(": 0", ": 1", 1), asm + "\n" + asm):
        with pytest.raises(ValueError):
            post.check_backend({"amdgcn": (None, invalid)}, dict(shared=128))
    with pytest.raises(ValueError):
        post.check_backend({"amdgcn": (None, asm)}, dict(shared=256))



def test_fresh_encodings_without_a_donor_are_distinct_and_shape_legal():
    shape = (128, 32)
    choices = list(_domain(shape, SCALAR))
    assert dict(vec=4, per_phase=1, max_phase=16, order=[0, 1]) in choices
    assert {tuple(x["order"]) for x in choices} == {(0, 1), (1, 0)}
    assert len({_signature(shape, x) for x in choices + [SCALAR]}) == len(choices) + 1
    for x in choices:
        c, r = x["order"]
        assert x["vec"] * x["max_phase"] <= shape[c]
        assert x["per_phase"] * x["max_phase"] <= shape[r]
    assert choices == list(_domain(shape, SCALAR))


@pytest.mark.parametrize("shape", [(32,), (32, 24), (32, 0), (1, 32), (16, 32, 64), (None, 32)])
def test_unsupported_domains_are_empty(shape):
    assert not list(_domain(shape, SCALAR))


def test_source_must_have_one_shape_and_synchronous_supply():
    source = operand(SCALAR)
    assert _sources(source) == [(A, (32, 64), SCALAR)]
    source["dots"].extend(operand(SCALAR, shape=(64, 32))["dots"])
    assert not _sources(source)
    assert not _sources(operand(SCALAR, available=False))
    other = operand(VECTOR, slot="rhs")
    other["dots"][0]["observed_operand_supply"]["rhs"]["async_token"] = True
    assert not _sources(other)


def test_rank_by_worst_region_then_stable_tag():
    def cost(r, w):
        return dict(before=dict(issue_ns=[8, 4]), after=dict(issue_ns=[r, w]))
    proof = {"loop": cost(4, 6), "pre": cost(4, 2)}
    assert _price_key(proof, A, B) == (0.8, A, B)


def test_top_x_is_applied_after_pricing(monkeypatch, tmp_path):
    from triton.backends.hcu import layout_shared_operand as shared

    class Module:
        def __init__(self, text):
            self.text = text

        def __str__(self):
            return self.text

        str_nodebug = __str__

        def verify(self):
            return True

    base = Module(MODULE)
    monkeypatch.setattr(shared, "physical_profile", lambda _: {"lds": rates()})
    monkeypatch.setattr(shared, "_regions", lambda mod, *_: {"a": arm(mod is not base)})
    for limit in (1, 5):
        audit = {}
        rows = _shortlist(base, operand(SCALAR, shape=(64, 64)), None, [], None, tmp_path / "test.mlir",
                          lambda path: Module(path.read_text()), limit, audit)
        assert audit["generated"] == audit["qualified"] > limit
        assert len(rows) == limit
        assert [x["new"] for x in rows] == sorted(_tag(x) for x in _domain((64, 64), SCALAR))[:limit]
        assert all(x["relative_price"] == 0.6 for x in rows)


def test_write_regressions_do_not_consume_the_shortlist(monkeypatch, tmp_path):
    from triton.backends.hcu import layout_shared_operand as shared

    class Base:
        def __str__(self):
            return MODULE

        str_nodebug = __str__

    base = Base()
    monkeypatch.setattr(shared, "physical_profile", lambda _: {"lds": rates(1.5)})
    monkeypatch.setattr(shared, "_regions", lambda mod, *_: {"a": arm(mod is not base)})
    audit = {}
    rows = _shortlist(base, operand(SCALAR, shape=(64, 64)), None, [], None, tmp_path / "guard.mlir",
                      lambda path: SimpleNamespace(verify=lambda: True, str_nodebug=path.read_text), 4, audit)
    assert audit["generated"] > 4
    assert not rows and audit["qualified"] == 0
    assert audit["rejected"] == {"increased shared write issue cost": audit["generated"]}


def test_backend_identity_distinguishes_derived_layouts_and_descriptor_abis():
    row = dict(num_warps=4, materialized_input_sha256="parent")
    ordinary = WaveProposal((4, 0), None)
    assert ordinary.backend_identity(row) == (4, "parent")
    assert WaveProposal((4, 3), "alias").backend_identity(row) == ordinary.backend_identity(row)

    def proposal(text, abi):
        module = SimpleNamespace(str_nodebug=lambda: text)
        post = SharedOperand(module, {}, ordinary_event_identity(module, abi), 128)
        return WaveProposal((4, 0), POLICY, post_layout=post)

    first = proposal("layout A", [])
    second = proposal("layout B", [])
    alias = proposal("layout A", [])
    descriptor = proposal("layout A", [1])
    assert first.backend_identity(row) == alias.backend_identity(row)
    assert len({p.backend_identity(row) for p in (ordinary, first, second, descriptor)}) == 4
    assert first.backend_identity(row) != first.backend_identity(dict(row, materialized_input_sha256="other"))


def test_gfx936_single_wave_table_and_exact_missing_class():
    from triton.backends.hcu.layout_shared_windows import shared_rates
    from triton.backends.hcu.layout_shared_operand import _prices

    profile = dict(target="gfx936", caps={"wave_size": 64}, lds={})
    table = shared_rates(profile)
    assert len(table) == 48
    for key in [("read", 1, 16), ("read", 2, 16), ("read", 4, 16), ("read", 8, 16),
                ("write", 2, 16), ("write", 4, 16)]:
        assert table[key]["marginal_ns"] > table[key]["issue_ns"] > 0
    assert not shared_rates(dict(profile, target="other"))
    assert not shared_rates(dict(profile, caps={"wave_size": 32}))
    region = dict(lds_read=ledger(8, 8, 16), lds_write=ledger(1, 2, 16))
    work = _prices(region, table)
    assert work["ready_ns"][0] == pytest.approx(352.84, rel=0.01)
    assert work["ready_ns"][1] == table["write", 2, 16]["completion_ns"]
    with pytest.raises(ValueError, match="unpriced shared LDS class.*read.*32"):
        _prices(dict(region, lds_read=ledger(8, 8, 32)), table)


def test_independent_shared_completion_and_legacy_write_guards():
    left, right = {"a": arm(False)}, {"a": arm(True)}
    table = {k: dict(v, marginal_ns=v["issue_ns"], completion_ns=v["issue_ns"],
                     prior_issue_ns=v["issue_ns"]) for k, v in rates().items()}
    assert _compare(left, right, table)
    table["write", 2, 2]["completion_ns"] = 5.
    with pytest.raises(ValueError, match="write completion"):
        _compare(left, right, table)
    table["write", 2, 2]["prior_issue_ns"] = 2.
    del table["read", 2, 3]["prior_issue_ns"]
    with pytest.raises(ValueError, match="prior shared write"):
        _compare(left, right, table)


def test_worst_window_controls_order():
    p = dict(before=dict(issue_ns=[8., 4.], ready_ns=[10., 4.]),
             after=dict(issue_ns=[4., 2.], ready_ns=[9., 4.]))
    assert _price_key({"loop": p}, A, B)[0] == pytest.approx(11 / 12)
