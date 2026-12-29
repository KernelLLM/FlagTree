"""CPU-only factual collectors independent of legacy specialist nominations."""
from copy import deepcopy
from hashlib import sha256
import json
from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.models import atomic_exchange, execution_facts, masked_mean, matrix_pressure


def sha(text):
    return sha256(text.encode()).hexdigest()


def row(w, t, normal=None, ordinary=None):
    result = dict(num_warps=w, trial=t, input_sha256=sha(f"projection-{w}-{t}"),
                  materialized_input_sha256=sha(ordinary or f"early-{w}-{t}"))
    if normal is not None:
        abi = json.dumps(normal.get_tensordesc_metadata(), sort_keys=True, separators=(",", ":"))
        result["normal_ttgir_sha256"] = sha(abi + "\n" + normal.str_nodebug())
    return result


def dynamic(projection, *, kind="load"):
    return dict(input_sha256=projection["input_sha256"], unavailable=["dynamic service reduces issue or resident supply"],
        ready_issue_waves_ctas={"2/0": [4, 8, 2]}, work=dict(schema="hcu-early-dynamic-control-v1",
            runtime_tensor_contents_used=False, scenarios_are_exhaustive=False, loops=[], exact_loops=[],
            unresolved_loops=[], unprojected_data_mask=False, unmodeled_control=False,
            unpriced_dynamic_atomics=kind == "atomic", has_opaque_addresses=False,
            memory_operations=[dict(operation=11, kind=kind, data_dependent_address=False,
                known_active_element_slots=2, potential_active_element_slots=8, possible_issued_wave_packets=2,
                active_element_slots_by_scenario=[2, 3, 4, 8, 8], request_element_slots_by_scenario=[1, 2, 4, 8, 8],
                nonempty_wave_packets_by_scenario=[1, 1, 1, 2, 2])],
            scenarios={name: dict(vmem_wave_packets=2, global_payload_bytes=count * 4,
                service_demand_ns=1000, compute_service_ns_cu=50)
                for name, count in zip(execution_facts.ACTIVITY_SCENARIOS, [2, 3, 4, 8, 8])}))


def test_mask_activity_native_slots_without_weighted_price_or_nomination(monkeypatch):
    monkeypatch.setattr(masked_mean, "selected_policy", lambda: None)
    ref, alt = row(4, 0), row(8, 1)
    evidence = masked_mean.collect_execution_facts(ref, [alt],
        dict(baseline=dynamic(ref), candidates=[alt | dynamic(alt)]))
    facts = execution_facts.contributions("masked_mean", evidence, (4, 0), [ref, alt])
    assert {fact.key for fact in facts} == {(4, 0), (8, 1)}
    for fact in facts:
        assert fact.kind == "fact" and not fact.scenarios and fact.normal_sha is None
        mask, = fact.facts["memory_operations"]
        assert mask["known_active_element_slots"] == 2 and mask["potential_active_element_slots"] == 8
        assert mask["scenarios"]["nominal"]["request_element_slots"] == 4
        assert "service_demand_ns" not in fact.facts["physical_per_cta_scenarios"]["nominal"]
        assert not fact.facts["scenarios_are_exhaustive"] and not fact.facts["branch_probabilities_used"]


def test_masked_fact_retains_verified_one_wave_geometry_when_available(tmp_path):
    from test_hcu_layout_masked_mean import module
    normal = module(tmp_path, spare=4)
    ref = row(1, 0, normal)
    evidence = masked_mean.collect_execution_facts(ref, [], dict(baseline=dynamic(ref)),
                                                  load_normal=lambda _: normal)
    fact, = execution_facts.contributions("masked_mean", evidence, (1, 0), [ref])
    assert fact.normal_sha == ref["normal_ttgir_sha256"]
    geometry = fact.facts["normal_read_geometry"]
    assert geometry["load_groups"] == 2 and geometry["buffer_load_result"]
    assert geometry["conversion_result"] and geometry["mask_result"]


def test_atomic_conversion_is_deduplicated_and_not_counted_in_store_loop(tmp_path, monkeypatch):
    from test_hcu_layout_atomic_exchange import normal_ttgir
    from triton._C.libtriton import ir
    monkeypatch.setattr(atomic_exchange, "selected_policy", lambda: None)
    original = normal_ttgir(tmp_path)
    text = original.str_nodebug()
    lines = text.splitlines()
    store_index = next(i for i, line in enumerate(lines) if "hcug.buffer_store " in line)
    lines.insert(store_index + 1, lines[store_index])
    path = tmp_path / "double-store.ttgir"
    path.write_text("\n".join(lines))
    doubled = ir.parse_mlir_module(str(path), original.context)
    doubled.context = original.context
    assert doubled.verify()
    reference = row(2, 0, doubled)
    alternative_module = normal_ttgir(tmp_path, matching_waves=True)
    alternative = row(2, 1, alternative_module)
    modules = {(2, 0): doubled, (2, 1): alternative_module}
    evidence = atomic_exchange.collect_execution_facts(reference, [alternative], None,
        lambda candidate: (modules[(candidate["num_warps"], candidate["trial"])], {}))
    facts = execution_facts.contributions("atomic_exchange", evidence, (2, 0), [reference, alternative])
    assert len(facts) == 2
    default = next(fact for fact in facts if fact.key == (2, 0))
    assert default.normal_sha == reference["normal_ttgir_sha256"] and not default.scenarios
    assert len(default.facts["return_routes"]) == 2
    conversion, = default.facts["conversions"]
    assert default.facts["static_cross_wave_elements"] == conversion["moved"] == 256
    assert not conversion["conversion_in_loop"]
    assert all(route["store_in_loop"] for route in default.facts["return_routes"])
    assert default.facts["recurring_conversion_sites"] == []
    assert not default.facts["atomic_serialization_proved"]


def test_matrix_resources_without_old_pressure_precondition_and_hard_capacity_only(monkeypatch):
    monkeypatch.setattr(matrix_pressure, "selected_policy", lambda: None)
    def module(text, waves):
        return SimpleNamespace(str_nodebug=lambda: text, get_tensordesc_metadata=lambda: None,
                               get_int_attr=lambda _: waves, verify=lambda: True)
    normal = {(4, 0): module("normal-default", 4), (8, 0): module("normal-alt", 8)}
    early = {(4, 0): module("early-default", 4), (8, 0): module("early-alt", 8)}
    ref = row(4, 0, normal[4, 0], ordinary="early-default")
    alt = row(8, 0, normal[8, 0], ordinary="early-alt")
    def capacity(value, status="documented"):
        return dict(value=value, status=status, source="test scope")
    hardware = dict(target="gfx936", wave_size=64, resources=dict(
        compute_units=capacity(80), max_threads_per_cta=capacity(256), max_waves_per_cu=capacity(40),
        shared_allocation_bytes_per_cta=capacity(256), shared_bytes_per_cu=capacity(65536)))
    options = SimpleNamespace(arch="gfx936", layout_analytic_resource_fallback_profile=json.dumps(dict(hardware_profile=hardware)),
        num_stages=1, matrix_instr_nonkdim=0, kpack=1, mmac_layout_force=-1,
        layout_execution_context=json.dumps(dict(grid=[4, 1, 1])))
    def mmac(module, _):
        alternative = module.str_nodebug() == "normal-alt"
        dot = dict(operation=5, available=True, service="f16", lhs_shape=[16, 16], rhs_shape=[16, 16],
                   result_shape=[16, 16], services_per_cta=1)
        if alternative:
            dot["replicated_wave_work"] = dict(logical_services_per_cta=1, unpredicated_services_per_cta=2)
        return json.dumps(dict(input_unchanged=True, input_sha256=sha(module.str_nodebug()), complete=True,
            dots=[dot], encoded_register_pressure=dict(available=True, packed_peak_words_per_thread=120,
                unpacked_peak_words_per_thread=160, packed_peak_operation=5, unknown_values=[])))
    native = SimpleNamespace(projected_mmac_replica_facts=mmac,
        project_layout_transport_closure=lambda *args: json.dumps(
            dict(resources=dict(lds_current=dict(available=True, allocated_bytes=16384)))))
    def normal_loader(candidate):
        m = normal[(candidate["num_warps"], candidate["trial"])]
        return m, sha(m.str_nodebug())
    def ordinary_loader(candidate):
        return early[(candidate["num_warps"], candidate["trial"])], None
    evidence = matrix_pressure.collect_execution_facts(ref, [alt], options, [4, 1, 1], native,
                                                       normal_loader, ordinary_loader)
    values = execution_facts.contributions("matrix_pressure", evidence, (4, 0), [ref, alt])
    facts = [value for value in values if value.kind == "fact"]
    assert {value.key for value in facts} == {(4, 0), (8, 0)}
    baseline = next(value for value in facts if value.key == (4, 0))
    assert baseline.facts["register_pressure"]["projected_excess_wave_words"] == [0, 0]
    assert not baseline.facts["register_pressure"]["is_hardware_register_count"]
    candidate = next(value for value in facts if value.key == (8, 0))
    assert candidate.facts["matrix"]["dots"][0]["replicated_wave_work"]
    constraint, = [value for value in values if value.kind == "constraint"]
    assert constraint.key == (8, 0) and constraint.facts["violations"][0]["resource"] == "max_threads_per_cta"
    hardware["resources"]["max_threads_per_cta"]["status"] = "assumption"
    options.layout_analytic_resource_fallback_profile = json.dumps(dict(hardware_profile=hardware))
    record = matrix_pressure.collect_execution_facts(ref, [alt], options, [4, 1, 1], native,
                                                     normal_loader, ordinary_loader)
    assert [value.kind for value in execution_facts.contributions(
        "matrix_pressure", record, (4, 0), [ref, alt])] == ["fact", "fact"]
