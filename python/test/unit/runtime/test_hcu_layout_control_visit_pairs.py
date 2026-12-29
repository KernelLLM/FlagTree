"""CPU certificates for common runtime visit trees and physical work deltas."""

import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_source_visits as visits
from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.models import control_visit_pairs as paired


@pytest.fixture
def control_module(tmp_path):
    hcu=pytest.importorskip("triton._C.libtriton.hcu")
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    context=ir.context();ir.load_dialects(context);HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(context)
    grid=(4,1,1)
    binding=json.dumps(dict(schema="hcu-layout-execution-context-v1",origin="jit.bound_args+grid",
        grid=list(grid),launch_arity=3,arguments=[dict(index=0,path=[0],kind="pointer",
            tensor=dict(element_bytes=4,shape=[4],strides=[1]))]),sort_keys=True,separators=(",",":"))
    def module(w=None,*,wide=False,literal="0.0",predicate="oeq"):
        header="module" if w is None else f'''module attributes {{"ttg.num-ctas" = 1 : i32,
          "ttg.num-warps" = {w} : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}}'''
        cast="%pid64 = arith.extsi %pid : i32 to i64" if wide else ""
        offset,ty=("%pid64","i64") if wide else ("%pid","i32")
        text=f'''{header} {{
          tt.func public @branch(%ptr: !tt.ptr<f32>) {{
            %pid = tt.get_program_id x : i32
            {cast}
            %source = tt.addptr %ptr, {offset} : !tt.ptr<f32>, {ty}
            %v = tt.load %source : !tt.ptr<f32>
            %zero = arith.constant {literal} : f32
            %cond = arith.cmpf {predicate}, %v, %zero : f32
            cf.cond_br %cond, ^yes, ^no
          ^yes:
            tt.return
          ^no:
            tt.store %source, %v : !tt.ptr<f32>
            tt.return
          }}
        }}'''
        path=tmp_path/"guard.ttgir";path.write_text(text)
        result=ir.parse_mlir_module(str(path),context);result.context=context
        assert result.verify()
        return result
    return hcu,module,grid,binding


def test_float_guard_and_pid_pointer_cast_are_experimental_and_exact(control_module):
    native,make,grid,binding=control_module
    source=make(wide=True)
    normal=make(4,wide=False)
    other=make(8,wide=False)
    wrong_constant=make(8,wide=False,literal="1.0")
    wrong_predicate=make(2,wide=False,predicate="olt")
    source_sha=digest(source.str_nodebug())
    old=visits.observe_source_visits(source,native,binding,source_sha256=source_sha)
    old_mapping=visits.map_normal_visits(old,normal,native,binding,source_sha256=source_sha,arm_id="old")
    assert old_mapping["private_attachments"]
    module_by_key={(4,0):normal,(8,1):other,(8,2):wrong_constant,(2,1):wrong_predicate}
    def row(key,m):
        return dict(num_warps=key[0],trial=key[1],input_sha256=digest(m.str_nodebug()),materialized_input_sha256="a"*64,
                    failure="control path or supported value binding could not be proved for every CTA")
    rows=[row(key,module)for key,module in module_by_key.items()]
    options=SimpleNamespace(arch="gfx936",layout_execution_context=binding)
    facts,receipt=paired.collect_visit_pairs(source,rows,rows[0],options,grid,native,
        lambda r:module_by_key[r["num_warps"],r["trial"]],source_sha256=source_sha,include_resources=False)
    assert receipt["status"]=="partial"
    assert {f.key for f in facts}=={(4,0),(8,1)}
    assert all(f.kind=="fact" and not f.scenarios for f in facts)
    assert receipt["source_guard"]["normalized_pid_pointer_casts"]
    assert receipt["source_guard"]["float_guard_attributes"]
    assert all("unavailable" in arm for arm in receipt["arms"] if arm["key"] in ((8,2),(2,1)))
    assert facts[1].facts["paired_control_sha256"]
    assert not facts[1].facts["runtime_tensor_contents_used"] and not facts[1].facts["branch_probabilities_used"]
    # Calling the old path again in the same process proves the new factory
    # has not mutated the legacy guard patterns or existing source contract.
    assert visits.observe_source_visits(source,native,binding,source_sha256=source_sha)==old
    assert visits.map_normal_visits(old,normal,native,binding,source_sha256=source_sha,arm_id="old")==old_mapping
    assert not visits._SCALAR.fullmatch("f32") and "arith.cmpf" not in visits._SCALAR_OPS


def test_scored_identity_mismatch_is_unavailable(control_module):
    native,make,grid,binding=control_module
    source=make(wide=True);normal=make(4)
    row=dict(num_warps=4,trial=0,input_sha256="wrong",materialized_input_sha256="a"*64,
             failure="control path or supported value binding could not be proved for every CTA")
    options=SimpleNamespace(arch="gfx936",layout_execution_context=binding)
    facts,receipt=paired.collect_visit_pairs(source,[row],row,options,grid,native,lambda _:normal,
        source_sha256=digest(source.str_nodebug()),include_resources=False)
    assert not facts and receipt["status"]=="unavailable" and "frozen scored" in receipt["reason"]


def _certificate():
    tree=dict(kind="root",region_id="root",children=[dict(kind="loop",region_id="loop",trip_count=None,
        children=[dict(kind="sequence",region_id="body",children=[])])])
    source,context="source", "execution-context"
    key=digest(json.dumps([source,context,tree],sort_keys=True,separators=(",",":")))
    return dict(proved=True,control_sha256=key,region_tree=tree),source,context


def test_equal_common_unknown_count_cancels_only_its_exact_resource_quantity():
    certificate,source,context=_certificate()
    identity=dict(profile_sha256="profile",source_sha256=source,context_sha256=context,complete_region_inventory=True)
    reference=dict(identity,arm_id="R",metrics=dict(shuffle_wave_words={"root":(4,4),"body":(20,20)},
        vmem_issued_wave_slots={"root":(0,3),"body":(5,25)}))
    alternative=dict(identity,arm_id="C",metrics=dict(shuffle_wave_words={"root":(2,2),"body":(20,20)},
        vmem_issued_wave_slots={"root":(0,3),"body":(5,25)}))
    evidence=paired.resource_differences(certificate,reference,alternative)
    shuffle=evidence["metrics"]["shuffle_wave_words"]
    assert shuffle["reference"]["positive_unbounded"] and shuffle["candidate"]["positive_unbounded"]
    assert shuffle["difference"]["lower"]==shuffle["difference"]["upper"]==2
    assert shuffle["exact_equal_nonzero_unknown_visit_regions"]==["body"]
    assert shuffle["finite_difference_while_absolute_upper_unbounded"]
    vmem=evidence["metrics"]["vmem_issued_wave_slots"]
    assert vmem["difference"]["negative_unbounded"] and vmem["difference"]["positive_unbounded"]
    assert not evidence["all_component_nonincreasing"] and not evidence["whole_kernel_comparability_claimed"]
    with pytest.raises(ValueError,match="shared source control binding"):
        paired.resource_differences(certificate|{"control_sha256":"different"},reference,alternative)
