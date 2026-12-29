"""Static same-width prices. No deployment, timing labels or admission policy."""
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_exchange_cost as exchange, layout_gather_cost as gather
from triton.backends.hcu import layout_operand_cost as operand, layout_row_cost as row
from triton.backends.hcu.layout_unified_scoring import ordinary_event_identity, price_encoding_pair


def test_unbound_pair_never_measured():
    def module(text):
        return SimpleNamespace(verify=lambda: True, str_nodebug=lambda: text, get_int_attr=lambda _: 1)

    a, b = module("a"), module("b")
    keys = [ordinary_event_identity(m, None) for m in (a, b)]
    options = SimpleNamespace(arch="gfx936", num_ctas=1, num_warps=1)
    with pytest.raises(ValueError, match="unbound layout"):
        price_encoding_pair(a, b, None, options, [1], None, None, kind="exchange",
                            proof=[1, 0], identities=keys[::-1])


def test_projected_extra_link_is_serialized_and_startup_paid_once():
    def arm(link, conversion):
        price = dict(core=7, vm=3, conversion=conversion, collective=0, reuse_barriers=0, link=link)
        return dict(tree={}, cfg=[], empty=["exit"], prices={"r": price})

    groups = {((("r", 3), ("exit", 1)),): 2}
    params = dict(global_latency=11, barrier_latency=1)
    gain, quotes = exchange._paths(arm(8, [5, 9]), arm(11, [0, 0]), groups, params, 2)
    assert [q["before"] for q in quotes] == [[56], [68]]
    assert [q["after"] for q in quotes] == [[50], [50]]
    assert gain == 56 / 50


def test_projected_read_checks_both_endpoints():
    ref = dict(words=[7, 7], prices={"r": dict(core=2, vm=3, link=5, conversion_barriers=2, conversion=[4, 8])},
               empty=[], cfg=[], store_lanes=[1], memory=[("load", "r", False, False)])
    new = dict(ref, words=[8, 8], prices={"r": dict(core=3, vm=4, link=7, conversion=[0, 0])})
    caps = dict(wave_size=64, register_allocation_words_per_wave=256)
    with pytest.raises(ValueError, match="uncovered"):
        exchange._projected_guard(ref, new, caps)
    new["prices"]["r"]["link"] = 6
    exchange._projected_guard(ref, new, caps)
    with pytest.raises(ValueError, match="allocation"):
        exchange._projected_guard(ref, dict(new, words=[8, 9]), caps)


def test_masked_store_span_is_not_a_cache_credit():
    request = dict(maximum_element_request_slots=64, charged_wave_packets=1, data_dependent_address=False,
                   control_region="r", has_ssa_mask=True)
    old, new = [exchange._span([2, 1, s, 64], request, 64) for s in (1, 4)]
    with pytest.raises(ValueError, match="wider scalar store"):
        exchange._guard_store(dict(store_lanes=[old]), dict(store_lanes=[new]))


def test_row_exact_visits_and_fences(monkeypatch):
    control = dict(kind="scf.for", region="r", scalar_expression_available=True, exact_trips=3)
    regions = {"r": [0, 0], "r/scf.for.0/0.0": [0, 0]}
    root, visits = row._visits([control], regions, 3)
    with pytest.raises(ValueError, match="nonuniform"):
        row._visits([control], regions, 4)
    monkeypatch.setattr(row.nm, "_prices", lambda *args: dict(cost=[5, 7], total_barriers=args[-1]))
    obs = dict(root=root, visits=visits, work=regions, moves={}, arm=dict(regions=regions),
               barriers={"r/scf.for.0/0.0": 2}, memory={k: {"nominal": (1, 4)} for k in regions})
    assert row._tariff(obs, [1], {}, "nominal") == (22, 6)


def test_gather_prices_register_selection_and_routing():
    sites = [dict(operation="tt.gather", axis=a, axis_groups=1, axis_elements=4, warp_axis_rank=0)
             for a in (0, 1)] + [dict(operation="tt.reduce")]
    rows = [[1, 0, 4, 2, 3, 1], [2, 1, 4, 2, 2, 2]]
    _, work = gather._demand(rows, sites, [32, 4, 2, 1, 1])
    assert work == [[14, 6], [12, 8]]
    sites[0]["warp_axis_rank"] = 1
    with pytest.raises(ValueError, match="wave routing"):
        gather._demand(rows, sites, [32, 4, 2, 1, 1])


def test_gather_keeps_small_ratios_for_diagnostics():
    x = dict(shape=[], active="r", memory=[], control={}, scalar={}, regions={"r": [0] * 11},
             residents=[1, 1], words=[8, 8], gather=[], costs={m: [101, 110] for m in ("folded", "vectors", "all")})
    y = dict(x, costs={m: [100, 100] for m in x["costs"]})
    assert gather._compare(x, y)["minimum"] == 1.01


@pytest.mark.parametrize("valu,saving", [(0, 1.5), (4, 0.5), (5, -0.5)])
def test_operand_charges_address_even_if_reads_hidden(valu, saving):
    def packets(lane, rounds):
        cls = dict(lane_bytes=lane, bank_rounds=rounds, wave_packets=1)
        return dict(packet_classes=[cls], wave_packets=1, unknown_bank_wave_packets=0,
                    issued_lane_bytes=64 * lane, known_bank_rounds=rounds)

    p = dict(shared_bandwidth=64, global_bandwidth=1, global_batch_interval=1,
             local_compute_rate=1, barrier_latency=1)
    lds = {key: dict(issue_ns=1, completion_ns=1) for key in (("write", 16, 2), ("read", 2, 4), ("read", 2, 2))}
    profile = dict(caps=dict(wave_size=64, compute_units=1), wave=dict(lane_alu=dict(issue_ns=0.25)),
                   lds=lds, partitions=1, parameters=p)
    a = dict(lds_write=packets(16, 2), lds_read=packets(2, 4), valu_ns_cu=valu, global_payload_bytes=0,
             unclassified_scalar_wave_groups=0, cta_barriers=0, global_wave_packets=0)
    proof = [32, 32, 8, 1, 4, 1, 1, 16, 1, 2, 2, 1, 2, 1, 4, 2]
    before, after, reads, writes, extra = operand._regional(a, dict(a, lds_read=packets(2, 2)), profile, [1], 1, proof)
    assert (reads, writes, extra) == (1, 1, 0.5)
    assert before - after == saving
