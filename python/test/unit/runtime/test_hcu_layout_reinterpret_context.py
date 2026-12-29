"""Actual Triton TensorWrapper capture preserves source bytes and strict ABI metadata."""

import json
from collections import OrderedDict

import pytest

import triton
import triton.language as tl
from triton.runtime._layout_model_context import bind_context, parse_context, validate_launch, _REINTERPRET_REBIND_PATHS
from triton.runtime.jit import TensorWrapper, mangle_type


torch=pytest.importorskip("torch")


def capture(*values, specialization=None, check_reinterpret=True):
    signature = [(mangle_type(value), None) for value in values] if specialization is None else specialization
    return bind_context(OrderedDict((f"arg{i}", value) for i,value in enumerate(values)),signature,[1],check_reinterpret=check_reinterpret)


def test_real_byte_cache_reinterpretation_keeps_source_and_abi_views():
    storage=torch.empty((18752,),dtype=torch.uint8)
    base=storage.as_strided((4,8,584),(4688,584,1))
    wrapper=triton.reinterpret(base,tl.bfloat16)
    assert type(wrapper) is TensorWrapper and wrapper.base is base and wrapper.data_ptr()==base.data_ptr()
    payload=capture(base,wrapper)
    source,argument=parse_context(payload)["arguments"]
    assert source["tensor"]==dict(shape=[4,8,584],strides=[4688,584,1],element_bytes=1,base_allocation_bytes=18752)
    target=argument["tensor"]
    assert {k:target[k]for k in ("shape","strides","element_bytes","base_allocation_bytes")}==dict(
        shape=[4,8,292],strides=[2344,292,1],element_bytes=2,base_allocation_bytes=18752)
    proof=target["reinterpret_storage"]
    assert proof==dict(binding="triton.runtime.TensorWrapper",same_address=True,source_dtype="u8",abi_dtype="bf16",
                      shape=[4,8,584],strides=[4688,584,1],element_bytes=1,storage_offset_bytes=0,storage_bytes=18752)
    assert str(base.data_ptr()) not in payload
    validate_launch(payload,[base,wrapper],[1])
    with pytest.raises(ValueError,match="metadata mismatch"):
        validate_launch(payload,[base,base],[1])
    with pytest.raises(ValueError,match="metadata mismatch"):
        validate_launch(payload,[base,triton.reinterpret(base,tl.float16)],[1])


def test_narrowing_and_aligned_storage_subview_are_exact():
    source=torch.empty((2,3),dtype=torch.int32)
    wrapper=triton.reinterpret(source,tl.uint8)
    tensor=parse_context(capture(wrapper))["arguments"][0]["tensor"]
    assert tensor["shape"]==[2,12] and tensor["strides"]==[12,1] and tensor["element_bytes"]==1
    assert tensor["base_allocation_bytes"]==24 and tensor["reinterpret_storage"]["element_bytes"]==4
    storage=torch.empty((40,),dtype=torch.uint8)
    source=storage[4:].reshape(2,18)
    wrapper=triton.reinterpret(source,tl.bfloat16)
    payload=capture(wrapper)
    tensor=parse_context(payload)["arguments"][0]["tensor"]
    assert tensor["shape"]==[2,9] and tensor["strides"]==[9,1]
    assert "base_allocation_bytes" not in tensor
    assert tensor["reinterpret_storage"]["storage_offset_bytes"]==4 and tensor["reinterpret_storage"]["storage_bytes"]==40
    validate_launch(payload,[wrapper],[1])


def test_same_width_wrapper_keeps_legacy_metadata_contract():
    source=torch.empty((2,6),dtype=torch.uint8)
    wrapper=triton.reinterpret(source,tl.int8)
    tensor=parse_context(capture(wrapper))["arguments"][0]["tensor"]
    assert tensor==dict(shape=[2,6],strides=[6,1],element_bytes=1)
    assert capture(wrapper)==capture(wrapper,check_reinterpret=False)


def test_default_disabled_capture_and_row_specific_rebind_remain_legacy():
    base=torch.empty((2,8),dtype=torch.uint8)
    first=triton.reinterpret(base,tl.bfloat16)
    other=triton.reinterpret(torch.empty((2,8),dtype=torch.uint8),tl.bfloat16)
    values=OrderedDict(arg0=first,arg1=other)
    specialization=[(mangle_type(value),None)for value in values.values()]
    legacy=bind_context(values,specialization,[1])
    assert legacy==capture(first,other,check_reinterpret=False)
    old_tensors=[row["tensor"]for row in parse_context(legacy)["arguments"]]
    assert all(tensor==dict(shape=[2,8],strides=[8,1],element_bytes=1)for tensor in old_tensors)
    validate_launch(legacy,[first,other],[1])
    # An old compiled binding remains raw even when the experiment is now on.
    token=_REINTERPRET_REBIND_PATHS.set(frozenset())
    try:
        assert capture(first,other)==legacy
    finally:
        _REINTERPRET_REBIND_PATHS.reset(token)
    # A mixed compiled binding rechecks only its stored physical view path.
    token=_REINTERPRET_REBIND_PATHS.set(frozenset({(1,)}))
    try:
        rebound=capture(first,other,check_reinterpret=False)
        tensors=[row["tensor"]for row in parse_context(rebound)["arguments"]]
        assert tensors[0]==old_tensors[0] and tensors[1]["reinterpret_storage"]["same_address"] is True
        validate_launch(rebound,[first,other],[1])
        # The one-shot override cannot affect a subsequent unrelated binding.
        assert all("reinterpret_storage"in row["tensor"]for row in parse_context(capture(first,other))["arguments"])
    finally:
        _REINTERPRET_REBIND_PATHS.reset(token)


def test_actual_hcu_backend_experiment_hook_is_explicit_and_scoped(monkeypatch):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    monkeypatch.delenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT",raising=False)
    hcu=HIPBackend(GPUTarget("hip","gfx936",64))
    other=HIPBackend(GPUTarget("hip","gfx942",64))
    assert hcu.uses_layout_reinterpret_views({}) is False
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT","0")
    assert hcu.uses_layout_reinterpret_views({}) is False
    monkeypatch.setenv("FLAGTREE_LAYOUT_OPT_EXPERIMENT","gfx936-joint-v1")
    assert hcu.uses_layout_reinterpret_views({}) is True
    assert other.uses_layout_reinterpret_views({}) is False
    assert getattr(object(),"uses_layout_reinterpret_views",lambda _:False)({}) is False


@pytest.mark.parametrize("case", ["odd_extent","last_stride","outer_stride","misaligned"])
def test_fractional_or_misaligned_view_keeps_old_raw_metadata(case):
    if case=="odd_extent":
        source=torch.empty((2,3),dtype=torch.uint8)
    elif case=="last_stride":
        source=torch.empty((2,8),dtype=torch.uint8)[:,::2]
    elif case=="outer_stride":
        source=torch.as_strided(torch.empty((24,),dtype=torch.uint8),(2,4),(5,1))
    else:
        source=torch.empty((8,),dtype=torch.uint8)[1:5]
    wrapper=triton.reinterpret(source,tl.bfloat16)
    opted=capture(wrapper)
    assert opted==capture(wrapper,check_reinterpret=False)
    assert "reinterpret_storage"not in parse_context(opted)["arguments"][0]["tensor"]


def test_specialization_and_fake_tensor_wrapper_are_not_reinterpreted_by_guess():
    source=torch.empty((2,8),dtype=torch.uint8)
    wrapper=triton.reinterpret(source,tl.bfloat16)
    opted=capture(wrapper,specialization=[("*fp16",None)])
    assert opted==capture(wrapper,specialization=[("*fp16",None)],check_reinterpret=False)
    assert "reinterpret_storage"not in parse_context(opted)["arguments"][0]["tensor"]
    class UntrustedBase:
        shape=(2,8); data=source; device=source.device; dtype=source.dtype
        def stride(self):return (8,1)
        def element_size(self):return 1
        def data_ptr(self):return source.data_ptr()
    forged=triton.reinterpret(UntrustedBase(),tl.bfloat16)
    fallback=capture(forged,specialization=[("*bf16",None)])
    assert fallback==capture(forged,specialization=[("*bf16",None)],check_reinterpret=False)
    assert "reinterpret_storage"not in parse_context(fallback)["arguments"][0]["tensor"]


@pytest.mark.parametrize("change", ["wrong_shape","wrong_stride","wrong_dtype","address","storage","allocation","noncanonical_integer"])
def test_serialized_source_proof_rechecks_byte_equivalence(change):
    source=torch.empty((2,8),dtype=torch.uint8)
    doc=json.loads(capture(triton.reinterpret(source,tl.bfloat16)))
    tensor=doc["arguments"][0]["tensor"]
    proof=tensor["reinterpret_storage"]
    if change=="wrong_shape":proof["shape"][-1]=6
    if change=="wrong_stride":proof["strides"][0]=7
    if change=="wrong_dtype":proof["source_dtype"]="i16"
    if change=="address":proof["same_address"]=False
    if change=="storage":proof["storage_bytes"]=1
    if change=="allocation":tensor["base_allocation_bytes"]+=2
    if change=="noncanonical_integer":proof["source_dtype"]="u08"
    with pytest.raises(ValueError,match="reinterpretation|allocation"):
        parse_context(json.dumps(doc,sort_keys=True,separators=(",", ":")))


def test_native_strict_abi_type_and_old_unproven_frozen_metadata(tmp_path):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_opt.core.profiles import STAGE
    ctx=ir.context();ir.load_dialects(ctx);HIPBackend(GPUTarget("hip","gfx936",64)).load_dialects(ctx)
    def module(pointee):
        path=tmp_path/"entry.ttgir"
        path.write_text(f'''module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 1 : i32,
          ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
          tt.func public @read(%arg0: !tt.ptr<{pointee}>) {{ tt.return }}
        }}''')
        result=ir.parse_mlir_module(str(path),ctx);result.context=ctx;assert result.verify();return result
    def native(pointee,payload):
        return json.loads(hcu.analyze_early_layout(module(pointee),payload,STAGE,1))
    source=torch.empty((2,8),dtype=torch.uint8)
    payload=capture(triton.reinterpret(source,tl.bfloat16))
    okay=native("bf16",payload)
    assert okay["available"],okay.get("failure")
    wrong=native("f16",payload)
    assert not wrong["available"] and "reinterpretation storage proof" in wrong["failure"]
    old=json.loads(payload);tensor=old["arguments"][0]["tensor"]
    physical=tensor.pop("reinterpret_storage")
    tensor.update({key:physical[key] for key in ("shape","strides","element_bytes")})
    wrong=native("bf16",json.dumps(old,sort_keys=True,separators=(",", ":")))
    assert not wrong["available"] and wrong["failure"]=="execution context tensor metadata/type mismatch"
    for change in ("same_address","shape","storage_bytes","source_i08","source_u_minus_8"):
        bad=json.loads(payload);proof=bad["arguments"][0]["tensor"]["reinterpret_storage"]
        if change=="shape":proof["shape"]=[2,6]
        elif change=="source_i08":proof["source_dtype"]="i08"
        elif change=="source_u_minus_8":proof["source_dtype"]="u-8"
        else:proof[change]=False if change=="same_address" else 1
        reject=native("bf16",json.dumps(bad,sort_keys=True,separators=(",", ":")))
        assert not reject["available"] and "reinterpretation storage proof" in reject["failure"]
