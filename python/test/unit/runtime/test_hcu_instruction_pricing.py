"""A register price is independent of tensor length and launch width."""

import copy

import pytest

from test_hcu_layout_semantic_services import native, run, quote, tasks, MODE

MASK = "arith.select|tensor:i1,tensor:i32,tensor:i32->tensor:i32"
S_MASK = "arith.select|scalar:i1,scalar:i32,scalar:i32->scalar:i32"


def unified(profile):
    profile["layout_opt_policy"] = "unified-v1"


def select(waves, dtype, groups):
    n = 64 * waves * groups
    value = f"tensor<{n}x{dtype}, #blocked>"
    index = f"tensor<{n}xi32, #blocked>"
    mask = f"tensor<{n}xi1, #blocked>"
    a, b = ("1", "5") if dtype.startswith("i") else ("1.0", "5.0")
    return f"""
    %r = tt.make_range {{start=0 : i32,end={n} : i32}} : {index}
    %bound = arith.constant dense<21> : {index}
    %mask = arith.cmpi slt, %r, %bound : {index}
    %a = arith.constant dense<{a}> : {value}
    %b = arith.constant dense<{b}> : {value}
    %answer = arith.select %mask, %a, %b : {mask}, {value}
    """


@pytest.mark.parametrize("dtype,bits", [("bf16", 16), ("i16", 16), ("f16", 16), ("i64", 64), ("f64", 64)])
@pytest.mark.parametrize("waves,groups", [(1, 1), (2, 4), (8, 2), (16, 1)])
def test_register_service_charges_words_once_and_instances_in_graph(run, dtype, bits, waves, groups):
    from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog

    raw, profile = run(select(waves, dtype, groups), waves=waves, mode=MODE, edit=unified)
    term = quote(raw)
    proof = term["register_work"]
    words = (bits + 31) // 32
    assert proof["family"] == "select" and proof["bits"] == bits and proof["words"] == words
    assert term["pipeline"] == "valu" and term["anchor_keys"] == [MASK]
    assert term["issue_factor"] == words and term["latency_factor"] == 1
    group_tasks = tasks(raw, "arith.select")
    # With no register-specific inputs the builder coalesces one wave's
    # independent groups in a task. Verify both occupancy and last completion.
    assert len(group_tasks) == waves
    price = ServiceCatalog(profile).local_price(term["key"], term)
    interval = price.demands[0].interval_ns
    for task in group_tasks:
        demand, = task["services"]
        assert demand["duration_ns"] == pytest.approx(groups * interval)
        assert task["latency_ns"] == pytest.approx(price.latency_ns + (groups - 1) * interval)
    bad = copy.deepcopy(term)
    bad["register_work"]["words"] += 1
    with pytest.raises(ValueError, match="register"):
        ServiceCatalog(profile).local_price(term["key"], bad)


def test_scalar_integer_and_vector_select_do_not_mix_rates(run):
    raw, _ = run("%s = arith.select %a0, %a1, %a2 : i64", ("i1", "i64", "i64"), mode=MODE, edit=unified)
    term = quote(raw)
    assert term["pipeline"] == "scalar_alu" and term["anchor_keys"] == [S_MASK]
    assert term["register_work"]["representation"] == "uniform-dwords"


def test_exact_price_beats_family_and_missing_calibration_stays_open(run):
    key = "arith.select|tensor:i1,tensor:i16,tensor:i16->tensor:i16"
    def exact(profile):
        unified(profile)
        table = profile["semantic_services"]
        table[key] = dict(table[MASK], latency_ns=33., source="exact fixture")
    def missing(profile):
        unified(profile)
        for anchor in list(profile["semantic_services"]):
            if anchor.startswith("arith.select|tensor:"):
                del profile["semantic_services"][anchor]
    graph = select(1, "i16", 1)
    direct, _ = run(graph, mode=MODE, edit=exact)
    assert direct["score_available"] and "semantic_local_pricing" not in direct
    assert tasks(direct, "arith.select")[0]["latency_ns"] == 33.
    absent, _ = run(graph, mode=MODE, edit=missing)
    assert not absent["score_available"] and key in absent["failure"]
    legacy, _ = run(graph, mode=MODE)
    assert not legacy["score_available"] and key in legacy["failure"]


def test_scalar_f32_requires_a_proved_vector_mask_consumer(run):
    raw, _ = run("%f = arith.cmpf olt, %a0, %a1 : f32", ("f32", "f32"), mode=MODE, edit=unified)
    assert not raw["score_available"] and "arith.cmpf" in raw["failure"]


@pytest.mark.parametrize("dtype", ["i16", "i64"])
def test_uniform_predicate_needs_a_separate_mask_bridge(run, dtype):
    text = select(1, dtype, 1)
    a = text.index("    %mask =")
    b = text.index("    %a =", a)
    text = text[:a] + "    %mask = tt.splat %a0 : i1 -> tensor<64xi1, #blocked>\n" + text[b:]
    key = "arith.select|tensor:i1,tensor:i64,tensor:i64->tensor:i64|predicate=scalar_splat"
    if dtype == "i64":
        # A directly measured mask-and-select bundle has first priority.
        exact, _ = run(text, ("i1",), mode=MODE, edit=unified)
        assert exact["score_available"] and "semantic_local_pricing" not in exact
    def without_bridge(profile):
        unified(profile)
        profile["semantic_services"].pop(key, None)
    raw, _ = run(text, ("i1",), mode=MODE, edit=without_bridge)
    assert not raw["score_available"] and "arith.select" in raw["failure"]


def test_scalar_boolean_uses_the_salu_select_anchor(run):
    raw, _ = run("""
    %p = arith.cmpi slt, %a0, %a1 : i32
    %v = arith.extui %p : i1 to i32
    """, ("i32", "i32"), mode=MODE, edit=unified)
    assert quote(raw)["anchor_keys"] == [S_MASK]
    assert quote(raw)["register_work"]["family"] == "scalar-boolean-word"


@pytest.mark.parametrize("operation", ["ceil", "floor", "trunc"])
def test_rounding_has_no_operand_or_shape_surcharge(run, operation):
    def calibrated(profile):
        unified(profile)
        data = profile["semantic_services"]
        data["math.ceil|tensor:f32->tensor:f32"] = dict(
            data[MASK], source="independent rounding test", latency_ns=2.7, status="measured")
    raw, _ = run(f"%r = math.{operation} %a0 : f32", ("f32",), mode=MODE, edit=calibrated)
    assert quote(raw)["register_work"]["family"] == "round-f32"
    assert quote(raw)["latency_ns"] == 2.7


@pytest.mark.parametrize("opcode,typ,tail,family", [
    ("arith.xori", "i16", "", "bitwise"),
    ("arith.ori", "i64", "", "bitwise"),
    ("arith.extui", "i16", " to tensor<64xi32, #blocked>", "zero-extension"),
    ("arith.extui", "i8", " to tensor<64xi16, #blocked>", "zero-extension"),
    ("math.absf", "bf16", "", "clear-sign"),
])
def test_word_family_inherits_an_anchor_only_in_the_known_domain(run, opcode, typ, tail, family):
    tensor = f"tensor<64x{typ}, #blocked>"
    literal = "5" if typ.startswith("i") else "-1.0"
    body = f"%v = arith.constant dense<{literal}> : {tensor}\n"
    if family == "bitwise":
        body += f"%w = arith.constant dense<7> : {tensor}\n"
    operands = "%v, %w" if family == "bitwise" else "%v"
    body += f"%out = {opcode} {operands} : {tensor}{tail}"
    def activate(profile):
        unified(profile)
        for key in list(profile["semantic_services"]):
            if key.startswith(f"{opcode}|tensor:{typ},") and opcode in ("arith.xori", "arith.ori"):
                del profile["semantic_services"][key]
    raw, _ = run(body, mode=MODE, edit=activate)
    assert quote(raw)["register_work"]["family"] == family
