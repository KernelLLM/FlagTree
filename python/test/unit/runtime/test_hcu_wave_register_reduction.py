from types import SimpleNamespace

from triton.backends.hcu.wave_generator import register_reduction as reduction


def tile(n):
    return f"#ttg.blocked<{{sizePerThread = [1, {n}], threadsPerWarp = [64, 1], warpsPerCTA = [1, 1], order = [0, 1]}}>"


def graph():
    base, local = tile(1), tile(2)
    return {
        "types": ["tensor<32xi1, #ttg.slice<{dim = 1, parent = #blocked}>>"],
        "groups": [{"producer": "arg", "result": {}}, {"producer": "fixed", "result": {"ordinary": 0}},
                   {"producer": "reduce", "result": {base: 0}}],
        "ops": {"fixed": {"op": "tt.reduce", "original": "unpriced", "legal": []},
                "reduce": {"op": "tt.reduce", "original": base, "legal": [base, local],
                           "unary_facts": {base: {"reduction_lane_slots": 2},
                                           local: {"reduction_local_slots": 2, "reduction_axis_elements": 2,
                                                   "reduction_wave_slots": 1, "reduction_lane_slots": 1}}}}}


def test_axis_skips_block_arguments_and_fixed_layouts():
    assert reduction.reduction_axes(graph()) == {"reduce": 1}


def test_only_a_tied_cheapest_register_local_seed_replaces_one_slot():
    op = graph()["ops"]["reduce"]
    ordinary, local = tile(1), tile(2)
    head = [tile(4), tile(8), tile(16), tile(32)]
    ranked = [ordinary, *head, local]
    prices = dict.fromkeys(ranked, 1)
    assert reduction.preserve_seed(op, 1, ranked, head, prices) == [*head[:3], local]
    assert reduction.preserve_seed(op, 1, ranked, head, prices | {local: 2}) == head
    assert reduction.preserve_seed(op, 0, ranked, head, prices) == head


def test_coherent_representative_uses_whole_graph_price():
    model = SimpleNamespace(native=graph(), ordinary={"reduce": tile(1)})
    baseline = {"assignment": model.ordinary, "score": 1}
    cheap = {"assignment": {"reduce": tile(2)}, "score": 2}
    costly = cheap | {"score": 3}
    assert reduction.representative(model, [baseline, costly, cheap]) is cheap
    assert reduction.representative(model, [baseline]) is None
