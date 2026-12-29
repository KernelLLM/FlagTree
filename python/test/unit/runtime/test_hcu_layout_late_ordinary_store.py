"""All-wave ordinary store price fallback: complete ownership and strict old-price priority."""

import json

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.core.profiles import STAGE, bundled_layout_price, unified_event_profile


@pytest.fixture
def make_store(tmp_path):
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend

    ctx = ir.context(); ir.load_dialects(ctx); HIPBackend(GPUTarget("hip", "gfx936", 64)).load_dialects(ctx)

    def make(*, waves=2, packets=2, mask="alternate-waves", collision=False, aligned=True):
        shape = 64 * waves * packets
        alignment = " {tt.divisibility = 16 : i32}" if aligned else ""
        ty = f"tensor<{shape}xi32, #blocked>"
        lines = [f"%ix = tt.make_range {{start = 0 : i32, end = {shape} : i32}} : {ty}"]
        mask_arg = ""
        if mask == "zero":
            lines.append(f"%mask = arith.constant dense<false> : tensor<{shape}xi1, #blocked>")
            mask_arg = ", %mask"
        elif mask != "full":
            limit = shape - 32 if mask == "last-packet-tail" else 96 if mask == "alternate-half-waves" else 64
            indices = "%ix"
            if mask != "last-packet-tail":
                lines.extend((f"%bits = arith.constant dense<127> : {ty}", f"%mod = arith.andi %ix, %bits : {ty}"))
                indices = "%mod"
            lines.extend((f"%limit = arith.constant dense<{limit}> : {ty}", f"%mask = arith.cmpi ult, {indices}, %limit : {ty}"))
            mask_arg = ", %mask"
        offset = "%ix"
        if collision:
            lines.extend((f"%period = arith.constant dense<63> : {ty}", f"%alias = arith.andi %ix, %period : {ty}"))
            offset = "%alias"
        lines.extend((f"%value = arith.constant dense<0.0> : tensor<{shape}xf32, #blocked>",
                      f"hcug.buffer_store %value, %ptr[{offset}]{mask_arg} : tensor<{shape}xf32, #blocked>"))
        body = "\n".join(lines)
        text = f'''#blocked = #ttg.blocked<{{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
        module attributes {{"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = {waves} : i32, ttg.target = "hip:gfx936", "ttg.threads-per-warp" = 64 : i32}} {{
          tt.func public @store(%ptr: !tt.ptr<f32>{alignment}) {{
            {body}
            tt.return
          }}
        }}'''
        path = tmp_path / "module.ttgir"; path.write_text(text)
        module = ir.parse_mlir_module(str(path), ctx); module.context = ctx
        assert module.verify()
        context = json.dumps(dict(schema="hcu-layout-execution-context-v1", origin="jit.bound_args+grid", grid=[1, 1, 1],
            launch_arity=3, arguments=[dict(index=0, path=[0], kind="pointer", tensor=dict(element_bytes=4, shape=[shape], strides=[1]))]),
            sort_keys=True, separators=(",", ":"))
        scenario = json.dumps(dict(schema="early-layout-scenario-v1", program_id=[0, 0, 0], loop_iterations=[], report_wave_stride=True))
        graph = json.loads(hcu.analyze_early_layout(module, context, STAGE, 65536, 16, 4, scenario))
        access, = graph["memory_accesses"]
        assert graph["input_sha256"] == digest(module.str_nodebug())
        return hcu, module, context, access
    return make


def offsets_for(access, waves, packets):
    expected = []
    for packet_index, batch in enumerate(access["batches"]):
        wave, packet = divmod(packet_index, packets)
        assert batch["warp"] == wave and batch["register_group"] == packet
        mask = int(batch["active_lane_mask_hex"], 16)
        # The constructed blocked layout gives lane contiguous addresses,
        # then physical waves, then register packets in logical index order.
        expected.extend(4*(packet*waves*64 + wave*64 + lane) if mask & (1 << lane) else -1 for lane in range(64))
    return expected


def row_for(waves, packets, offsets):
    return dict(direction="store", lane_bytes=4, waves_per_cta=waves, packets=packets, active_ctas_per_cu=1,
                offsets=offsets, wave_endpoints=[dict(issue_ns=4.+w, completion_ns=13.+w) for w in range(waves)])


def ordinary_key(access, waves, packets, role="all", residents=1):
    geometry = access["buffer_batch_geometry"]
    return dict(direction="store", lane_bytes=4, waves_per_cta=waves, packets=packets, active_ctas_per_cu=residents,
        lane_pattern=geometry["lane_pattern"], packet_order="wave-major" if geometry["packet_order"]=="either" else geometry["packet_order"],
        packets_per_stripe=geometry.get("packets_per_stripe",1), wave_role=role, issue_ns=2., completion_ns=9.)


def profile_for(*, static=(), regular=(), workload=False, linear=True):
    profile = json.loads(unified_event_profile(bundled_layout_price("nominal.json")))
    unrelated = dict(direction="load", lane_bytes=1, waves_per_cta=1, packets=1,
        active_ctas_per_cu=1, lane_pattern="full", packet_order="wave-major", issue_ns=1., completion_ns=7.)
    profile["buffer_concurrency"] = dict(source="synthetic late-store test", cases=[unrelated, *regular])
    if static:
        profile["buffer_concurrency"]["static_packet_cases"] = list(static)
    if linear:
        profile["global_buffer_linear_pricing"] = "workload-v1" if workload else "missing-geometry-v1"
    else:
        profile.pop("global_buffer_linear_pricing", None)
    return json.dumps(profile, separators=(",", ":"))


def call(fixture, profile, *, inventory=True):
    native, module, context, access = fixture
    identity = digest(module.str_nodebug())
    report = json.loads(native.score_early_layout(module, context, STAGE, profile, [1, 1, 1], True, False,
                                                  collect_price_keys=inventory))
    assert report.get("input_sha256") == identity == digest(module.str_nodebug()), report.get("failure")
    return report


def kind(report, table):
    return [row for row in report.get("price_key_inventory",{}).get("lookups",()) if row.get("table")==table]


@pytest.mark.parametrize("waves,packets,mask", [(2,2,"alternate-waves"),(1,4,"alternate-packets"),
                                               (2,2,"last-packet-tail"),(2,2,"alternate-half-waves")])
def test_ordinary_store_reconstruction_respects_all_physical_masks_and_packets(make_store, waves, packets, mask):
    fixture = make_store(waves=waves, packets=packets, mask=mask)
    access = fixture[-1]; geometry = access["buffer_batch_geometry"]
    assert geometry["lane_pattern"] == mask and geometry["packets_per_wave"] == packets
    assert "packet_order" in geometry and "static_packet_offsets" not in geometry
    offsets = offsets_for(access,waves,packets)
    profile = profile_for(static=[row_for(waves,packets,offsets)])
    result = call(fixture,profile)
    quotes = kind(result,"buffer_concurrency.static_packet_cases")
    assert len(quotes)==1 and not quotes[0]["missing"] and quotes[0]["keys"][0]["offsets"]==offsets, result.get("failure", result)
    assert quotes[0]["witness"]["ordinary_store_static_offsets_recovered"] is True
    assert not kind(result,"buffer_concurrency.cases")
    disabled = call(fixture,profile_for(static=[row_for(waves,packets,offsets)],linear=False))
    assert not kind(disabled,"buffer_concurrency.static_packet_cases")


def test_all_wave_score_charges_masked_wave_once_without_ordinary_double_count(make_store):
    fixture = make_store()
    offsets = offsets_for(fixture[-1],2,2)
    raw = call(fixture,profile_for(static=[row_for(2,2,offsets)]),inventory=False)
    assert raw["score_available"], raw.get("failure")
    batches = raw["buffer_concurrency"]["batches"]
    assert len(batches)==1 and batches[0]["packet_order"]=="static-packet-offsets"
    assert batches[0]["wave_batches"]==2 and batches[0]["active_packet_lanes"]==128


@pytest.mark.parametrize("roles", [("even",),("odd",),("even","odd")])
def test_any_old_role_endpoint_blocks_entire_static_replacement(make_store, roles):
    fixture = make_store(); access = fixture[-1]
    profile = profile_for(static=[row_for(2,2,offsets_for(access,2,2))],regular=[ordinary_key(access,2,2,role) for role in roles])
    result = call(fixture,profile)
    assert not kind(result,"buffer_concurrency.static_packet_cases")
    found = {row["keys"][0]["wave_role"]: row["missing"] for row in kind(result,"buffer_concurrency.cases")}
    assert found == {role: role not in roles for role in ("even","odd")}


def test_existing_regular_workload_quote_precedes_full_static_query(make_store):
    fixture = make_store(waves=1,packets=2,mask="full"); access=fixture[-1]
    partial = offsets_for(access,1,2); partial[-1] = -1
    static = [row_for(1,2,partial)]
    # Without any old ordinary scope, the full derived offset query can use
    # an existing partial-grid workload endpoint. The profile table itself
    # remains partial-only. Adding an old regular workload path takes priority.
    fallback = call(fixture,profile_for(static=static,workload=True))
    entries = kind(fallback,"global_buffer_linear_pricing")
    assert entries and all(row["keys"][0]["geometry"]=="explicit-packet-offsets" for row in entries)
    preserved = call(fixture,profile_for(static=static,regular=[ordinary_key(access,1,2,residents=2)],workload=True))
    entries = kind(preserved,"global_buffer_linear_pricing")
    assert entries and all(row["keys"][0]["geometry"]=="regular" for row in entries)


def test_incomplete_static_wave_quote_and_unknown_or_conflicting_addresses_abstain(make_store):
    fixture = make_store()
    # This static anchor has active lanes in both waves. It cannot quote the
    # completely masked second wave of the true alternate-wave store.
    all_active = offsets_for(make_store(mask="full")[-1],2,2); all_active[-1]=-1
    result = call(fixture,profile_for(static=[row_for(2,2,all_active)],workload=True))
    assert not kind(result,"buffer_concurrency.static_packet_cases") and not kind(result,"global_buffer_linear_pricing")
    for kwargs in (dict(waves=2,packets=2,mask="full",collision=True),dict(mask="zero"),dict(aligned=False)):
        invalid = make_store(**kwargs)
        result = call(invalid,profile_for(static=[row_for(2,2,all_active)],workload=True))
        assert not kind(result,"buffer_concurrency.static_packet_cases") and not kind(result,"global_buffer_linear_pricing")
