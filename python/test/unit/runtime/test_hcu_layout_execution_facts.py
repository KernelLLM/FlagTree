"""CPU-only proof extraction and unified contribution contracts for E1."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.models import execution_facts, grid_predicate_direction, keyed_workload, loop_operand_span


def frozen(w, t, sha):
    return dict(num_warps=w, trial=t, normal_ttgir_sha256=sha, materialized_input_sha256="a"*64)


def normal_identity(text):
    return sha256(("null\n" + text).encode()).hexdigest()


def test_execution_mode_explicit():
    assert not execution_facts.execution_fact_mode(SimpleNamespace())
    assert not execution_facts.execution_fact_mode(SimpleNamespace(layout_analytic_profile="{}"))
    assert execution_facts.execution_fact_mode(SimpleNamespace(
        layout_analytic_profile='{"layout_opt_policy":"unified-v1"}'))


GRID_TEXT = '''module {
  tt.func public @kernel(%arg0: i32) {
    %pid = tt.get_program_id x : i32
    %uniform = arith.cmpi slt, %pid, %arg0 : i32
    tt.return
  }
}'''
GRID_BINDING = dict(grid=[4, 1, 1], arguments=[dict(kind="integer", index=0, value=4, bits=32)])


def test_grid_extracts_identified_facts_even_when_score_copy_fails(monkeypatch, tmp_path):
    old_text, old_proof = grid_predicate_direction.specialize(GRID_TEXT, GRID_BINDING)
    text, proof = grid_predicate_direction.specialize(GRID_TEXT, GRID_BINDING, collect_sites=True)
    assert text == old_text
    assert [{key: value for key, value in row.items() if key in old_proof[0]} for row in proof] == old_proof
    assert proof[0]["normal_line"] == 3 and proof[0]["operation"] == "arith.cmpi"

    profile = dict(layout_opt_policy="unified-v1",
        hardware_profile=dict(resources=dict(compute_units=dict(value=80))))
    options = SimpleNamespace(arch="gfx936", layout_execution_context=json.dumps(GRID_BINDING),
        layout_analytic_profile=json.dumps(profile), layout_analytic_comparison_profiles=(),
        layout_analytic_unified_task_budget=1000000)
    hashes = {4: normal_identity(GRID_TEXT), 8: normal_identity(GRID_TEXT + "\n")}
    pool = {str(w): [dict(trial=0, early_sha256="b"*64, normal_ttgir_sha256=sha)]
            for w, sha in hashes.items()}

    def load(w, _):
        contents = GRID_TEXT if w == 4 else GRID_TEXT + "\n"
        return SimpleNamespace(str_nodebug=lambda: contents, context=None,
                               get_int_attr=lambda _: w), dict(tensordesc_meta=None)

    def fail_score(*args):
        raise ValueError("synthetic unavailable specialized score")

    monkeypatch.setattr(grid_predicate_direction, "_score_copies", fail_score)
    chosen, evidence = grid_predicate_direction.choose(4, pool, options, (4, 1, 1), None, load, tmp_path)
    assert chosen is None
    rows = [frozen(w, 0, sha) for w, sha in hashes.items()]
    values = execution_facts.contributions("grid_predicate_direction", evidence, (4, 0), rows)
    assert {x.key for x in values} == {(4, 0), (8, 0)}
    assert all(x.kind == "fact" and not x.scenarios and not x.facts["backend_removal_proved"] for x in values)
    assert all(x.facts["predicates"][0]["value"] is True for x in values)
    altered = deepcopy(rows)
    altered[0]["normal_ttgir_sha256"] = "c"*64
    with pytest.raises(ValueError, match="normal identity"):
        execution_facts.contributions("grid_predicate_direction", evidence, (4, 0), altered)


KEYED_TEXT = '''tt.func public @test() {
    %pid = tt.get_program_id x : i32
    %c2 = arith.constant 2 : i32
    %start = arith.muli %pid, %c2 : i32
    %padded = tt.load %arg3 : !tt.ptr<i32>
    %gate = arith.cmpi slt, %start, %padded : i32
    cf.cond_br %gate, ^bb2, ^bb1
  ^bb1:
    tt.return
  ^bb2:
    %ptr = tt.addptr %arg4, %pid : !tt.ptr<i32>, i32
    %key = tt.load %ptr : !tt.ptr<i32>
    %negative = arith.constant -1 : i32
    %sentinel = arith.cmpi eq, %key, %negative : i32
    %row_ids = hcug.buffer_load %arg5[%offset] : tensor<2xi32>
    %topk = arith.constant dense<1> : tensor<2xi32>
    %rows = arith.divsi %row_ids, %topk : tensor<2xi32>
    %mask = arith.cmpi slt, %row_ids, %arg6 : tensor<2xi32>
    cf.cond_br %sentinel, ^bb3, ^bb4
  ^bb3:
    tt.return
  ^bb4:
    %carry = scf.for %iv = %zero to %one step %one iter_args(%acc = %init) -> tensor<2x2xf32> {
      %weight_offset = arith.addi %key, %c2 : i32
      %weight = hcug.buffer_load %arg1[%weight_offset] {x} : tensor<2x2xf16>
      %lhs = hcug.buffer_load %arg0[%rows], %mask : tensor<2x2xf16>
      %dot = tt.dot %lhs, %weight, %acc : tensor<2x2xf32>
      scf.yield %dot : tensor<2x2xf32>
    }
    hcug.buffer_store %carry, %arg2[%rows], %mask : tensor<2x2xf32>
    tt.return
}'''

POS = ["arith.muli", "i32", [], [
    ["tt.get_program_id", "i32", [["axis", "0 : i32"]], []],
    ["arith.constant", "i32", [["value", "2 : i32"]], []]]]
PADDED = ["tt.load", "i32", [], [["argument", 3, "!tt.ptr<i32>"]]]
GATE = ["arith.cmpi", "i1", [["predicate", "5 : i64"]], [POS, PADDED]]
SENTINEL = ["arith.cmpi", "i1", [["predicate", "0 : i64"]], []]
KEYED_SCOPE = dict(cfg=[
    dict(kind="cf.cond_br", expressions=[GATE], region="f/0.0", successors=[2, 1]),
    dict(kind="cf.cond_br", expressions=[SENTINEL], region="f/0.2", successors=[3, 4])],
    matrix=dict(complete=True, dots=[dict(operation=30, control_region="f/0.4/scf.for.0/0.0",
        result_shape=[2, 2], lhs_shape=[2, 2], rhs_shape=[2, 2])]),
    structured_control=[dict(kind="scf.for", exact_trips=1)])


def tensor(index, shape, strides):
    return dict(index=index, kind="pointer", tensor=dict(shape=shape, strides=strides, element_bytes=2))


KEYED_BINDING = dict(grid=[3, 1, 1], arguments=[
    tensor(0, [3, 2], [2, 1]), tensor(1, [2, 2, 2], [4, 2, 1]), tensor(2, [3, 1, 2], [2, 2, 1]),
    tensor(3, [1], [1]), tensor(4, [3], [1]), tensor(5, [5], [1]),
    dict(index=6, kind="integer", value=3)])


def test_keyed_fact_is_symbolic_and_survives_missing_prices(monkeypatch):
    original = keyed_workload.workload_contract(KEYED_TEXT, KEYED_BINDING, KEYED_SCOPE)
    facts = {}
    checked = keyed_workload.workload_contract(KEYED_TEXT, KEYED_BINDING, KEYED_SCOPE, facts=facts)
    assert original == checked
    assert facts["program_id_mapping"]["checked_programs"] == 3
    assert facts["work_bounds"]["active_ctas"] == [0, 3]
    assert not facts["runtime_contents_used"] and not facts["branch_probabilities_used"]

    module = SimpleNamespace(str_nodebug=lambda: KEYED_TEXT, get_tensordesc_metadata=lambda: None)
    native = SimpleNamespace(analyze_current_layout_transport_closure=lambda *_: json.dumps(
        dict(scoped_work=KEYED_SCOPE)))
    def unavailable(*args):
        raise ValueError("missing regional price")
    monkeypatch.setattr(keyed_workload, "physical_profile", unavailable)
    record = keyed_workload.analyze(module, native, json.dumps(KEYED_BINDING),
                                   SimpleNamespace(), [3, 1, 1], collect_facts=True)
    assert record["pricing_unavailable"] == "missing regional price"
    normal = normal_identity(KEYED_TEXT)
    evidence = dict(candidates=[dict(w=4, t=0, normal_sha256=normal, **record)],
                    selected=dict(w=4, t=0), scenarios={"balanced": {"gain": 100}})
    fact, = execution_facts.contributions("keyed_workload", evidence, (4, 0), [frozen(4, 0, normal)])
    assert fact.kind == "fact" and not fact.scenarios
    assert "distribution" not in fact.facts and "selected" not in fact.facts
    assert fact.facts["key_sentinel"]["key_buffer_argument"] == 4


def test_keyed_checked_integer_rejects_intermediate_overflow():
    number = ["arith.constant", "i32", [["value", "2147483647 : i32"]], []]
    one = ["arith.constant", "i32", [["value", "1 : i32"]], []]
    add = ["arith.addi", "i32", [], [number, one]]
    expr = ["arith.subi", "i32", [], [add, one]]
    assert keyed_workload.eval_integer(expr, {}, 0) == 2147483647
    with pytest.raises(ValueError, match="exceeds"):
        keyed_workload.eval_integer(expr, {}, 0, checked=True)


def test_loop_facts_bind_actual_reads_and_preserve_per_invocation_bound(monkeypatch):
    ttgir = "\n".join([
        "    %loop = scf.for ... {",
        "      %0 = ttg.local_load %arg1 : !ttg.memdesc<16x16xf16>",
        "      %1 = ttg.local_load %arg2 : !ttg.memdesc<16x16xf16>",
        "      %2 = arith.extf %0 : ...",
        "      %3 = tt.dot %2, %1, %arg0 : ...",
        "    }",
    ])
    normal_hash = normal_identity(ttgir)
    normal = SimpleNamespace(str_nodebug=lambda: ttgir, get_tensordesc_metadata=lambda: None,
                             verify=lambda: True, get_int_attr=lambda _: 4)
    packets = [dict(operation=op, descriptor_type="!ttg.memdesc<16x16xf16>",
                    vector_bits=64, logical_bank_rounds=2, vector_groups=3,
                    physical_waves=4, frequency=dict(control_region="loop")) for op in (11, 12)]
    monkeypatch.setattr(loop_operand_span, "structural", lambda _: dict(local=[
        dict(line=index, direction="read", packet=packet)
        for index, packet in zip((1, 2), packets)]))
    version_nodes = [dict(op_id=9, segment="prologue", kind="write", iteration=-1,
                          bindings=[0, 0], predecessor=[]),
                     dict(op_id=10, segment="prologue", kind="write", iteration=-1,
                          bindings=[0, 1], predecessor=[])]
    for i in range(10):
        version_nodes.extend([dict(op_id=11, segment="loop", kind="read", iteration=i,
                                   bindings=[0, 0], predecessor=[0]),
                              dict(op_id=12, segment="loop", kind="read", iteration=i,
                                   bindings=[0, 1], predecessor=[1])])
    monkeypatch.setattr(loop_operand_span, "version_graph",
                        lambda *_: (version_nodes, [dict(reader_stage="loop", iteration_gap=1)]))
    dot = dict(operation=14, available=True, control_region="loop", service="f16", lhs_shape=[16, 16],
               rhs_shape=[16, 16], result_shape=[16, 16], services_per_wave=2,
               frequency=dict(known_loop_trips=[10], unknown_branch_depth=0))
    native = SimpleNamespace(analyze_current_layout_transport_closure=lambda *_: json.dumps(
        dict(available=True, scoped_work=dict(structured_control=[dict(kind="scf.for", exact_trips=10)],
                                             matrix=dict(complete=True, dots=[dot])))))
    profile = dict(matrix_ns=2.0, lds={("read", 8, 2): dict(completion_ns=5, issue_ns=2)})
    row = frozen(4, 0, normal_hash)
    old = loop_operand_span._score(normal, "context", profile, native, row)
    record = loop_operand_span._score(normal, "context", profile, native, row, collect_facts=True)
    assert old["score_ns"] == record["score_ns"] == 90.0
    fact, bound = execution_facts.contributions("loop_operand_span",
        dict(baseline=record, scores=[]), (4, 0), [row])
    assert fact.kind == "fact" and not fact.scenarios
    assert "profile_component_span_ns" not in fact.facts["dots"][0]
    assert fact.facts["dots"][0]["operands"][0]["local_cast_chain"][0]["operation"] == "arith.extf"
    assert fact.facts["reaching_versions"][0]["writer_operation"] == 9
    assert bound.kind == "bound" and bound.scenarios == (("profile-isolated-component-max", 9.0),)
    unpriced = loop_operand_span._score(normal, "context", None, native, row, collect_facts=True)
    assert "score_ns" not in unpriced
    fact_only, = execution_facts.contributions("loop_operand_span",
        dict(baseline=unpriced, scores=[]), (4, 0), [row])
    assert fact_only.kind == "fact" and fact_only.facts["exact_loop_trips"] == 10


def test_keyed_choose_retains_all_layout_facts_when_default_unpriced(monkeypatch):
    normal_texts = {4: KEYED_TEXT, 8: KEYED_TEXT+"\n"}
    hashes = {w: normal_identity(text) for w, text in normal_texts.items()}
    pool = {str(w): [dict(trial=0, normal_ttgir_sha256=sha)] for w, sha in hashes.items()}
    options = SimpleNamespace(layout_analytic_profile='{"layout_opt_policy":"unified-v1"}',
                              layout_execution_context=json.dumps(KEYED_BINDING))
    native = SimpleNamespace(analyze_current_layout_transport_closure=lambda *_: json.dumps(
        dict(scoped_work=KEYED_SCOPE)))
    def load(w, _):
        return SimpleNamespace(str_nodebug=lambda: normal_texts[w], get_tensordesc_metadata=lambda: None), {}
    def unavailable(*args):
        raise ValueError("missing regional price")
    monkeypatch.setattr(keyed_workload, "physical_profile", unavailable)
    monkeypatch.setattr(keyed_workload, "selected_policy", lambda: keyed_workload.POLICY)
    selected, evidence = keyed_workload.choose(4, pool, options, [3, 1, 1], native, load)
    assert selected is None
    facts = execution_facts.contributions("keyed_workload", evidence, (4, 0),
        [frozen(w, 0, sha) for w, sha in hashes.items()])
    assert {fact.key for fact in facts} == {(4, 0), (8, 0)}
    assert all(not fact.scenarios for fact in facts)
