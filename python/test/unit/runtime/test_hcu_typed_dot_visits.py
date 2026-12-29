"""Read-only exact and unknown typed-dot visit diagnostics."""
import copy
import hashlib
import json

import pytest

def module_text(body, args=""):
    return f"""
#mma = #ttg.amd_mfma<{{version = 3, warpsPerCTA = [2, 1], instrShape = [16, 16, 16],
                     isTransposed = false, mmacLayout = 1}}>
module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 2 : i32,
                    ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
  tt.func public @kernel({args}) {{
    %a = arith.constant dense<1.0> : tensor<32x64xbf16, #ttg.dot_op<{{opIdx = 0, parent = #mma, kWidth = 4}}>>
    %b = arith.constant dense<1.0> : tensor<64x16xbf16, #ttg.dot_op<{{opIdx = 1, parent = #mma, kWidth = 4}}>>
    %zero = arith.constant dense<0.0> : tensor<32x16xf32, #mma>
    %c0 = arith.constant 0 : i32
    %c2 = arith.constant 2 : i32
    %c3 = arith.constant 3 : i32
    {body}
    tt.return
  }}
}}
"""

DOT = ("tt.dot %a, %b, %zero : "
       "tensor<32x64xbf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * "
       "tensor<64x16xbf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> "
       "-> tensor<32x16xf32, #mma>")

@pytest.fixture
def observe(tmp_path):
    hcu=pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx=ir.context()
    ir.load_dialects(ctx)
    HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(ctx)

    def run(body, args="", arguments=(), grid=(3,1,1), check_transport=False):
        path=tmp_path/"dot-visits.ttgir"
        path.write_text(module_text(body,args))
        parsed=ir.parse_mlir_module(str(path),ctx)
        parsed.context=ctx
        assert parsed.verify()
        before=parsed.str_nodebug()
        binding=json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid",
                                grid=list(grid), launch_arity=len(arguments)+3, arguments=list(arguments)),
                           separators=(",",":"))
        static=json.loads(hcu.projected_mmac_replica_facts(parsed,False))
        result=json.loads(hcu.projected_mmac_replica_facts(parsed,False,False,binding))
        visit=result.pop("typed_dot_visits")
        assert result==static and result["input_unchanged"] is True
        assert static["complete"] and all(dot["available"] for dot in static["dots"])
        assert visit["module_sha256"]==static["input_sha256"]
        assert visit["execution_context_sha256"]==hashlib.sha256(binding.encode()).hexdigest()
        assert visit["grid"]==list(grid) and visit["diagnostic_only"] and not visit["admission_effect"]
        assert not visit["runtime_tensor_contents_used"] and not visit["candidate_timings_used"]
        if check_transport:
            transport=json.loads(hcu.analyze_current_layout_transport_closure(parsed,binding))
            counterpart=transport["scoped_work"]["matrix"]["typed_dot_visits"]
            assert counterpart==visit
        assert parsed.str_nodebug()==before
        return static,visit
    return run


def test_two_loop_visits_match_unrolled_typed_grid_work(observe):
    from triton.backends.hcu.layout_opt.models.matrix.cost import _typed_visit_diagnostic
    loop, visits=observe(f"""scf.for %i = %c0 to %c3 step %c2 : i32 {{
      %z = {DOT}
      scf.yield
    }}""",check_transport=True)
    unrolled, explicit=observe(f"%z = {DOT}\n%q = {DOT}")
    assert len(loop["dots"])==1 and len(unrolled["dots"])==2
    assert visits["status"]==explicit["status"]=="exact-typed-grid-visits"
    assert visits["rows"][0]["uniform_visits_per_cta"]==2
    assert visits["rows"][0]["grid_visits_lower"]==visits["rows"][0]["grid_visits_upper"]==6
    assert _typed_visit_diagnostic(visits,explicit)["status"]=="equal"
    changed=copy.deepcopy(explicit)
    changed["rows"][0]["grid_services_upper"]+=1
    assert _typed_visit_diagnostic(visits,changed)["status"]=="unknown"
    changed=copy.deepcopy(explicit)
    changed["grid"]=[4,1,1]
    assert _typed_visit_diagnostic(visits,changed)["status"]=="unknown"


def test_proven_unvisited_branch_has_zero_work(observe):
    _, visits=observe(f"""%false = arith.constant false
    scf.if %false {{
      %z = {DOT}
    }} else {{
      %q = {DOT}
    }}""")
    assert visits["status"]=="exact-typed-grid-visits"
    assert [row["uniform_visits_per_cta"] for row in visits["rows"]]==[0,1]
    assert [row["grid_visits_upper"] for row in visits["rows"]]==[0,3]


def test_pid_branch_gets_grid_total_without_uniform_claim(observe):
    _, visits=observe(f"""%pid = tt.get_program_id x : i32
    %pred = arith.cmpi eq, %pid, %c0 : i32
    scf.if %pred {{
      %z = {DOT}
    }}""")
    assert visits["status"]=="exact-typed-grid-visits"
    row=visits["rows"][0]
    assert row["visit_status"]=="exact"
    assert row["uniform_visits_per_cta"] is None
    assert row["grid_visits_lower"]==row["grid_visits_upper"]==1


def test_loaded_branch_condition_preserves_unknown_outcome(observe):
    from triton.backends.hcu.layout_opt.models.matrix.cost import _typed_visit_diagnostic
    _, visits=observe(f"""%v = tt.load %p : !tt.ptr<i32>
    %pred = arith.cmpi eq, %v, %c0 : i32
    scf.if %pred {{
      %z = {DOT}
    }}""",args="%p: !tt.ptr<i32>",arguments=[dict(index=0,path=[0],kind="pointer")])
    assert visits["status"]=="incomplete"
    row=visits["rows"][0]
    assert row["visit_status"] in ("bounded","unknown")
    assert row["uniform_visits_per_cta"] is None
    assert row["grid_visits_upper"] is None or row["grid_visits_upper"]>row["grid_visits_lower"]
    assert _typed_visit_diagnostic(visits,visits)["status"]=="unknown"



def test_signed_induction_overrun_stays_unknown(observe):
    _, visits=observe(f"""%near = arith.constant 2147483646 : i32
    %limit = arith.constant 2147483647 : i32
    scf.for %i = %near to %limit step %c2 : i32 {{
      %z = {DOT}
      scf.yield
    }}""")
    row=visits["rows"][0]
    assert visits["status"]=="incomplete"
    assert row["uniform_visits_per_cta"] is None and row["grid_visits_upper"] is None
