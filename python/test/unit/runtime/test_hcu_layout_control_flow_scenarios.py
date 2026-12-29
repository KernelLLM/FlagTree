"""CPU-only native tests of launch-bound control paths."""
import json
from copy import deepcopy

import pytest

MODE = "cta-static-v1"


@pytest.fixture
def score(tmp_path):
    hcu = pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile

    context = ir.context()
    ir.load_dialects(context)
    HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(context)
    nominal = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    assert "control_flow_scenarios" not in nominal

    def run(body, *, grid=(4, 1, 1), dynamic=False, mode=MODE, inventory=False,
            waves=1, missing_exit=False, expect_control=True, trace=True):
        argument = "%ptr: !tt.ptr<i32>" if dynamic else "%arg: i32"
        arguments = ([dict(index=0, path=[0], kind="pointer", tensor=dict(
            element_bytes=4, shape=[1], strides=[1]))] if dynamic else [
            dict(index=0, path=[0], kind="integer", bits=32, unsigned=False, value=7)])
        text = f'''module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32,
  ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @control({argument}) {{
{body}
  }}
}}'''
        path = tmp_path / "control.ttgir"
        path.write_text(text)
        module = ir.parse_mlir_module(str(path), context)
        binding = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                                  grid=list(grid), launch_arity=3, arguments=arguments))
        profile = deepcopy(nominal)
        # Synthetic prices exercise event binding only; no device calibration.
        for key in ["tt.get_program_id|->scalar:i32", "arith.cmpi|scalar:i32,scalar:i32->scalar:i1",
                    "arith.constant|->scalar:i32", "arith.addi|scalar:i32,scalar:i32->scalar:i32",
                    "arith.muli|scalar:i32,scalar:i32->scalar:i32", "arith.subi|scalar:i32,scalar:i32->scalar:i32",
                    "cf.cond_br|scalar:i1->", "cf.br|->", "scf.for.enter|scalar:i32",
                    "scf.for.iteration|scalar:i32", "scf.for.exit|scalar:i32"]:
            profile["semantic_services"][key] = dict(pipeline="scalar_alu", latency_ns=1.,
                rate_elements_per_ns_cu=4., status="measured", source="synthetic control test")
        if missing_exit:
            del profile["semantic_services"]["cf.br|->"]
        if mode is not None:
            profile["control_flow_scenarios"] = mode
        raw = json.loads(hcu.score_early_layout(module, binding, STAGE,
            json.dumps(profile, separators=(",", ":")), list(grid), True,
            include_trace=trace and not inventory, collect_price_keys=inventory))
        if mode == MODE and expect_control:
            assert "control_flow_scenarios" in raw, raw.get("failure", raw)
        return raw

    return run


STATIC_IF = '''    %pid = tt.get_program_id x : i32
    %two = arith.constant 2 : i32
    %branch = arith.cmpi slt, %pid, %two : i32
    %r = scf.if %branch -> (i32) {
      %t = arith.addi %pid, %arg : i32
      scf.yield %t : i32
    } else {
      %f = arith.muli %pid, %arg : i32
      scf.yield %f : i32
    }
    %out = arith.subi %r, %two : i32
    tt.return'''


def visits(rows, name):
    return [(row["lower"], row["upper"]) for row in rows if row.get("name") == name]


def test_exact_cta_classes_and_physical_events(score):
    old = score(STATIC_IF, mode=None, grid=(4, 2, 1))
    assert not old["score_available"] and "control_flow_scenarios" not in old
    result = score(STATIC_IF, grid=(4, 2, 1), waves=2)
    proof = result["control_flow_scenarios"]
    assert proof["status"] == "exact_cta_paths"
    assert proof["cta_class_runs_start_count_class"] == [[0, 2, 0], [2, 2, 1], [4, 2, 0], [6, 2, 1]]
    assert [row["cta_count"] for row in proof["classes"]] == [4, 4]
    assert visits(proof["operations"], "arith.addi") == [(4, 4)]
    assert visits(proof["operations"], "arith.muli") == [(4, 4)]
    assert visits(proof["operations"], "arith.subi") == [(8, 8)]
    assert result["score_available"], result.get("failure")
    assert proof["score_used"] and proof["actual_cta_memory_geometry"]
    labels = [row["label"] for row in result["service_graph"]["tasks"]]
    assert sum(label.endswith(":scf.if.enter") for label in labels) == 16
    assert sum(label.endswith(":scf.if.exit") for label in labels) == 16
    assert sum(label.endswith(":arith.addi") for label in labels) == 8
    assert sum(label.endswith(":arith.muli") for label in labels) == 8
    assert result.get("deployment_ineligible_reason")


def test_missing_exit_service(score):
    result = score(STATIC_IF, missing_exit=True)
    assert result["control_flow_scenarios"]["status"] == "exact_cta_paths"
    assert not result["score_available"] and "cf.br|->" in result["failure"]


def test_static_cfg_acyclic_nontextual_order(score):
    result = score('''    %pid = tt.get_program_id x : i32
    %two = arith.constant 2 : i32
    %branch = arith.cmpi slt, %pid, %two : i32
    cf.cond_br %branch, ^then, ^other
  ^end:
    %out = arith.subi %pid, %two : i32
    tt.return
  ^then:
    %a = arith.addi %pid, %arg : i32
    cf.br ^end
  ^other:
    %b = arith.muli %pid, %arg : i32
    cf.br ^end''')
    proof = result["control_flow_scenarios"]
    assert proof["status"] == "exact_cta_paths"
    assert result["score_available"], result.get("failure")
    assert visits(proof["operations"], "arith.subi") == [(4, 4)]
    assert visits(proof["operations"], "arith.addi") == [(2, 2)]
    assert visits(proof["operations"], "arith.muli") == [(2, 2)]


def test_unknown_if_exclusive_bounds(score):
    result = score('''    %value = tt.load %ptr : !tt.ptr<i32>
    %zero = arith.constant 0 : i32
    %cond = arith.cmpi sgt, %value, %zero : i32
    scf.if %cond {
      %a = arith.addi %value, %zero : i32
    } else {
      %b = arith.muli %value, %zero : i32
      %c = arith.subi %b, %zero : i32
    }
    tt.return''', dynamic=True)
    proof = result["control_flow_scenarios"]
    assert proof["status"] == "bounded_incomparable"
    assert not result["score_available"] and not proof["score_used"]
    assert proof["operation_visit_bounds"] == {"lower": 20, "upper": 24}
    branch, = proof["branches"]
    assert branch["direct_read_dependency"]
    assert branch["true_visits"] == branch["false_visits"] == {"lower": 0, "upper": 4}
    assert visits(proof["operations"], "arith.addi") == [(0, 4)]
    assert visits(proof["operations"], "arith.muli") == [(0, 4)]
    assert not proof["branch_probabilities_used"]


def test_unknown_cfg_common_reconvergence(score):
    result = score('''    %value = tt.load %ptr : !tt.ptr<i32>
    %zero = arith.constant 0 : i32
    %cond = arith.cmpi sgt, %value, %zero : i32
    cf.cond_br %cond, ^then, ^other
  ^then:
    %a = arith.addi %value, %zero : i32
    cf.br ^end
  ^other:
    %b = arith.muli %value, %zero : i32
    cf.br ^end
  ^end:
    %out = arith.subi %value, %zero : i32
    tt.return''', dynamic=True, inventory=True)
    proof = result["control_flow_scenarios"]
    assert proof["status"] == "bounded_incomparable"
    assert proof["operation_visit_bounds"] == {"lower": 28, "upper": 28}
    assert visits(proof["operations"], "arith.subi") == [(4, 4)]
    assert visits(proof["operations"], "arith.addi") == [(0, 4)]


def test_unknown_loop_has_no_invented_upper_bound(score):
    result = score('''    %bound = tt.load %ptr : !tt.ptr<i32>
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %iv = %zero to %bound step %one : i32 {
      %body = arith.addi %iv, %one : i32
    }
    tt.return''', dynamic=True)
    proof = result["control_flow_scenarios"]
    assert proof["status"] == "bounded_incomparable"
    assert proof["operation_visit_bounds"] == {"lower": 16, "upper": None}
    assert visits(proof["operations"], "arith.addi") == [(0, None)]


def test_known_pid_loop_and_iteration_branch(score):
    result = score('''    %pid = tt.get_program_id x : i32
    %zero = arith.constant 0 : i32
    %one = arith.constant 1 : i32
    scf.for %iv = %zero to %pid step %one : i32 {
      %cond = arith.cmpi eq, %iv, %zero : i32
      scf.if %cond {
        %a = arith.addi %iv, %arg : i32
      }
    }
    tt.return''')
    proof = result["control_flow_scenarios"]
    assert proof["status"] == "exact_cta_paths"
    assert visits(proof["operations"], "arith.cmpi") == [(6, 6)]
    assert visits(proof["operations"], "arith.addi") == [(3, 3)]
    events = {row["semantic"]: (row["lower"], row["upper"])
              for row in proof["structured_branch_service_visit_bounds"]}
    assert events == {"scf.if.enter": (6, 6), "scf.if.exit": (3, 3)}
    assert result["score_available"], result.get("failure")


@pytest.mark.parametrize("body", [
    '''    %zero = arith.constant 0 : i32
    %two = arith.constant 2 : i32
    %one = arith.constant 1 : i32
    scf.for %iv = %zero to %two step %one : i32 {
      %body = arith.addi %iv, %arg : i32
    }
    tt.return''',
    '''    %pid = tt.get_program_id x : i32
    %limit = arith.constant 4096 : i32
    %cond = arith.cmpi slt, %pid, %limit : i32
    cf.cond_br %cond, ^yes, ^no
  ^yes:
    %a = arith.addi %pid, %arg : i32
    tt.return
  ^no:
    tt.return''',
])
def test_old_uniform_paths_keep_same_score_and_template_count(score, body):
    baseline = score(body, mode=None, grid=(4096, 1, 1), trace=False)
    enabled = score(body, grid=(4096, 1, 1), trace=False, expect_control=False)
    assert baseline["score_available"], baseline.get("failure")
    assert enabled["score_available"], enabled.get("failure")
    assert "control_flow_scenarios" not in enabled
    assert baseline["predicted_kernel_time_ns"] == enabled["predicted_kernel_time_ns"]
    assert baseline["scheduled_cta_templates"] == enabled["scheduled_cta_templates"]
