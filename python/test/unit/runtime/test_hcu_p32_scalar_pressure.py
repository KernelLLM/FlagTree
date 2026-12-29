import pytest

pytest.importorskip("triton.backends.hcu.compiler_hcu")

from triton.backends.hcu.layout_opt.models import scalar_pressure
from triton.backends.hcu.layout_opt.models.control.matrix_supply import compare_scalar_supply
from triton.backends.hcu.layout_opt.models.matrix.conversion import MatrixCastSuffix


def _observe(identity="normal", width=4):
    operations = [
        ("tt.func", [], []),
        ("tt.addptr", [5, 6], [7]),
        ("arith.cmpi", [6, 6], [8]),
        ("tt.splat", [8], [9]),
        ("tt.load", [7, 9], [10]),
        ("tt.return", [10, 11], []),
    ]
    sites, nodes = [], []
    for i, (name, reads, writes) in enumerate(operations):
        sites.append(dict(operation=i, name=name, reads=reads, writes=writes))
        nodes.append(dict(id=i, operation=name, inputs=[v + 20 for v in reads], outputs=[v + 20 for v in writes]))
    types = ["!tt.ptr<f32>", "i32", "!tt.ptr<f32>", "i1", "tensor<64xi1>", "tensor<64xf32>", "i32"]
    values = [dict(id=i + 25, type=ty) for i, ty in enumerate(types)]
    values[4].update(shape=[64], element_type="i1")
    values[5].update(shape=[64], element_type="f32")
    graph = dict(available=True, input_sha256=identity, passes_executed=0, read_only=True, num_warps=width,
                 nodes=nodes, values=values, blocks=[dict(parent_operation=0, arguments=[25, 26])])
    words = [(2, 2), (1, 1), (2, 2), (1, 1), (1, 1), (8, 16), (1, 1)]
    aliases = [5, 6, 7, 8, 8, 10, 11]
    footprints = [dict(value=i + 5, alias_group=alias, known=True, packed_words=p, unpacked_words=u,
                       uniform=(i == 4), materialized_tensor=(i == 5))
                  for i, (alias, (p, u)) in enumerate(zip(aliases, words, strict=True))]
    live = [([], 0, 0), ([5, 6, 7], 5, 5), ([6, 7, 8], 4, 4), ([7, 8, 9], 3, 3),
            ([7, 9, 10], 11, 19), ([10, 11], 9, 17)]
    facts = dict(input_sha256=identity, input_unchanged=True, complete=True, encoded_register_pressure=dict(
        available=True, schema="early-ssa-pressure-v1", unknown_values=[], footprints=footprints,
        packed_peak_words_per_thread=11, unpacked_peak_words_per_thread=19,
        allocation_sites=sites, allocation_site_schema="normal-ssa-allocation-sites-v1",
        live_points=[dict(operation=i, live_values=v, packed_words=p, unpacked_words=u)
                     for i, (v, p, u) in enumerate(live)]))
    return facts, graph


def test_scalar_alias_split_tracks_pointer_mask_entry_parameters_and_unknowns():
    facts, graph = _observe()
    result = scalar_pressure.observe(facts, "normal", 4, graph)
    assert result["graph_gap"] is None
    assert result["coverage"] == {"uniform-pointer": 2, "uniform-value": 1, "uniform-mask": 2,
                                  "vector-tensor": 1, "uniformity-unproved": 1}
    assert result["points"][3] == (3, 3, (0, 0), (3, 3))
    assert result["points"][5] == (5, 0, (9, 17), (9, 17))
    graph["nodes"][1]["outputs"] = [26]
    unbound = scalar_pressure.observe(facts, "normal", 4, graph)
    assert unbound["graph_gap"] == "unpaired-scalar-ssa-value"
    assert unbound["points"][1][1] == 0


def test_concurrent_scalar_overflow_and_vector_residency_are_paired():
    facts, graph = _observe()
    left = scalar_pressure.observe(facts, "normal", 4, graph)
    facts, graph = _observe("candidate", 8)
    right = scalar_pressure.observe(facts, "candidate", 8, graph)
    no_capacity = scalar_pressure.compare(left, right, {"wave_size": 64}, [3, 3])
    assert no_capacity["reference"]["reason"] == "missing-sgpr-capacity"
    assert no_capacity["reference"]["overflow_lane_storage"] is None
    assert no_capacity["decision_authority"] is False
    caps = dict(wave_size=64, sgpr_words_per_wave=3, sgpr_words_per_cu=128,
                sgpr_allocation_words_per_wave=4, register_words_per_cu=8192,
                register_allocation_words_per_wave=64, compute_units=80)
    arms = [
        dict(arm=dict(register_pressure=dict(vgprs_per_lane=256, active_matrix_waves=side["width"]),
                      resident_cta_limit=3, grid_ctas=161), scalar_pressure=side)
        for side in (left, right)
    ]
    comparison = compare_scalar_supply(*arms, dict(caps=caps))
    ref = comparison["reference"]
    assert ref["overflow_lane_storage"] == {
        "scalar_words_per_wave": 2, "reserved_vgprs_per_lane": 1,
        "vector_peak_words_per_lane": {"packed": 9, "unpacked": 17},
    }
    assert ref["resident_cta_limit"] == {"packed": 3, "unpacked": 1}
    assert comparison["candidate"]["resident_cta_limit"] == {"packed": 1, "unpacked": 0}
    assert comparison["ready_wave_sensitivity"]["packed"][-1] == (3, 3, 12, 8)


def test_lowered_metadata_distinguishes_lane_storage_and_private_scratch():
    template = (
        ".sgpr_spill_count: 2\n"
        ".vgpr_spill_count: 0\n"
        ".private_segment_fixed_size: 0\n"
        "\tv_writelane_b32 v2, s7, 0\n"
        "\tv_readlane_b32 s7, v2, 0\n"
        "\tv_readfirstlane_b32 s1, v0\n"
    )
    facts = scalar_pressure.assembly_registers(template)
    assert facts["scalar_lane_spill_supported"] and facts["counts_are_static"]
    assert facts["lane_opcodes"] == {"v_writelane_b32": 1, "v_readlane_b32": 1, "v_readfirstlane_b32": 1}
    assert not facts["spill_free_metadata"]
    assert not scalar_pressure.assembly_registers(template + "\tscratch_load_dword v2, off, off\n")[
        "scalar_lane_spill_supported"]
    suffix = MatrixCastSuffix(None, {}, {}, 32)
    with pytest.raises(ValueError, match="spill-free"):
        suffix.check_backend({"amdgcn": (None, template)}, {"shared": 32})
    zero = template.replace(".sgpr_spill_count: 2", ".sgpr_spill_count: 0")
    suffix.check_backend({"amdgcn": (None, zero)}, {"shared": 32})
    duplicate = zero + ".sgpr_spill_count: 0\n"
    with pytest.raises(ValueError, match="spill-free"):
        suffix.check_backend({"amdgcn": (None, duplicate)}, {"shared": 32})


def test_lane_price_requires_proved_issued_visits_and_remains_standalone():
    before = dict(verified=True, basis="proved-visit-lane-issues", binding="abi-a", normal_sha256="a", visit_domain="d",
                  issued_per_cta={"v_writelane_b32": (2, 4), "v_readlane_b32": (3, 3)})
    after = before | dict(binding="abi-b", normal_sha256="b",
                          issued_per_cta={"v_writelane_b32": (1, 1), "v_readlane_b32": (0, 1)})
    prices = {"v_writelane_b32": (2., 3.), "v_readlane_b32": (4., 5.)}
    assert scalar_pressure.compare_lane_service(before, after | {"basis": "static-isa"}, prices)["available"] is False
    assert scalar_pressure.compare_lane_service(before, after, {})["reason"] == "missing-independent-lane-service-price"
    proof = scalar_pressure.compare_lane_service(before, after, prices)
    assert proof == dict(available=True, decision_authority=False, reference_ns=[16., 27.], candidate_ns=[2., 8.],
                         saving_ns=[8., 25.])
