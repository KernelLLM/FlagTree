"""Compound register services must retain every independent calibration."""
import copy

import pytest

from test_hcu_layout_semantic_services import MODE, native, run
from test_hcu_instruction_pricing import unified


SHIFT = "arith.shli|tensor:i32,tensor:i32->tensor:i32"
COMPARE = "arith.cmpf|tensor:f32,tensor:f32->tensor:i1|predicate=oeq"


def activate(profile):
    unified(profile)
    # Isolate the comparison under test from an unrelated setup instruction.
    table = profile["semantic_services"]
    table["arith.trunci|tensor:i32->tensor:i16"] = dict(
        table[SHIFT], source="fixture-only setup for narrow predicate input")


def predicate(waves, groups=1, shared=False):
    count = 64 * waves * groups
    index = f"tensor<{count}xi32, #blocked>"
    data = f"tensor<{count}xi16, #blocked>"
    value = f"tensor<{count}xbf16, #blocked>"
    body = f"""
    %idx = tt.make_range {{start = 0 : i32, end = {count} : i32}} : {index}
    %bits = arith.trunci %idx : {index} to {data}
    %input = tt.bitcast %bits : {data} -> {value}
    %mask = arith.cmpf oeq, %input, %input : {value}
    """
    if shared:
        body += f"%second = arith.cmpf olt, %input, %input : {value}"
    return body


@pytest.mark.parametrize("waves,groups", [(1, 1), (2, 8), (4, 2), (8, 1)])
def test_alignment_and_compare_retain_separate_latency_and_issue(run, waves, groups):
    from triton.backends.hcu.layout_opt.core.pricing import ServiceCatalog
    result, profile = run(predicate(waves, groups), mode=MODE, edit=activate, waves=waves)
    assert result["score_available"], result.get("failure")
    q, = [x for x in result["semantic_local_pricing"]["quotes"] if "register_chain" in x]
    catalog = ServiceCatalog(profile)
    service = catalog.local_price(q["key"], q)
    assert q["anchor_keys"] == [SHIFT, COMPARE]
    assert service.latency_ns == sum(profile["semantic_services"][key]["latency_ns"] for key in (SHIFT, COMPARE))
    assert q["interval_ns"] == sum(x["interval_ns"] for x in q["register_chain"]["steps"])
    for field in ("interval_ns", "latency_ns"):
        bad = copy.deepcopy(q)
        bad["register_chain"]["steps"][0][field] *= 2
        with pytest.raises(ValueError, match="register chain"):
            catalog.local_price(q["key"], bad)


@pytest.mark.parametrize("remove", [SHIFT, COMPARE, None])
def test_missing_component_or_shared_widening_abstains(run, remove):
    def edit(profile):
        activate(profile)
        if remove:
            profile["semantic_services"].pop(remove)
    result, _ = run(predicate(1, shared=not remove), mode=MODE, edit=edit)
    assert not result["score_available"]
    assert "arith.cmpf" in result["failure"]
    assert not any("register_chain" in quote for quote in result.get("semantic_local_pricing", {}).get("quotes", []))
