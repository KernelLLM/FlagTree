"""Regression for printed SSA names shared by independent dot scopes."""

from hashlib import sha256
import json
from types import SimpleNamespace

from triton.backends.hcu import layout_loop_operand_span as span


def test_span_keeps_loop_dot_before_tail_dots_with_reused_printed_names(monkeypatch):
    ttgir = "\n".join([
        "    scf.for ... {",
        "      %0 = ttg.local_load %arg1 : !ttg.memdesc<16x16xf16>",
        "      %1 = ttg.local_load %arg2 : !ttg.memdesc<16x16xf16>",
        "      %2 = arith.extf %0 : ...",
        "      %3 = tt.dot %2, %1, %arg0 : ...",
        "    }",
        "    scf.if ... {",
        "      %3 = tt.dot %10, %11, %arg0 : ...",
        "    }",
        "    scf.if ... {",
        "      %3 = tt.dot %12, %13, %arg0 : ...",
        "    }",
    ])
    normal = SimpleNamespace(str_nodebug=lambda: ttgir, get_tensordesc_metadata=lambda: None,
                             verify=lambda: True, get_int_attr=lambda _: 4)
    packet = {"vector_bits": 64, "logical_bank_rounds": 2, "vector_groups": 3,
              "frequency": {"control_region": "loop"}}
    monkeypatch.setattr(span, "structural",
                        lambda _: {"local": [{"line": index, "direction": "read", "packet": packet}
                                             for index in (1, 2)]})
    monkeypatch.setattr(span, "version_graph", lambda *_: ([], [{"reader_stage": "loop", "iteration_gap": 1}]))
    dots = [dict(available=True, control_region=region, service="f16", lhs_shape=[16, 16],
                 rhs_shape=[16, 16], result_shape=[16, 16], services_per_wave=2,
                 frequency={"known_loop_trips": trips, "unknown_branch_depth": 0})
            for region, trips in (("loop", [10]), ("tailA", []), ("tailB", []))]
    closure = {"available": True, "scoped_work": {
        "structured_control": [{"kind": "scf.for", "exact_trips": 10}],
        "matrix": {"complete": True, "dots": dots},
    }}
    native = SimpleNamespace(analyze_current_layout_transport_closure=lambda *_: json.dumps(closure))
    profile = {"matrix_ns": 2.0, "lds": {("read", 8, 2): {"completion_ns": 5, "issue_ns": 2}}}
    frozen = {"num_warps": 4, "normal_ttgir_sha256": sha256(("null\n" + ttgir).encode()).hexdigest()}
    assert span._score(normal, "test-context", profile, native, frozen)["score_ns"] == 90.0


def test_span_requires_an_explicit_opt_in(monkeypatch):
    monkeypatch.delenv(span.ENVIRONMENT_KEY, raising=False)
    assert not span.enabled()
    monkeypatch.setenv(span.ENVIRONMENT_KEY, "0")
    assert not span.enabled()
    monkeypatch.setenv(span.ENVIRONMENT_KEY, "1")
    assert span.enabled()
