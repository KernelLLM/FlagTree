"""CPU-only tests of the frozen execution-source adapter."""

import json
from collections import Counter
from types import SimpleNamespace
from hashlib import sha256

from triton.backends.hcu.layout_opt.models import execution_sources as adapter
from test_hcu_layout_execution_facts import (GRID_BINDING, GRID_TEXT, KEYED_BINDING,
                                            KEYED_SCOPE, KEYED_TEXT)
from test_hcu_layout_special_execution_facts import dynamic, row


def normal(text, w):
    return SimpleNamespace(str_nodebug=lambda: text, verify=lambda: True,
                           get_int_attr=lambda _: w, get_tensordesc_metadata=lambda: None)


def options(binding):
    profile = dict(hardware_profile=dict(resources=dict(compute_units=dict(value=80))))
    return SimpleNamespace(arch="gfx936", layout_execution_context=json.dumps(binding),
                           layout_analytic_profile=json.dumps(profile))


def test_disabled_legacy_elections_leave_grid_and_activity_sources_available(monkeypatch, tmp_path):
    for provider_name in adapter.PROVIDERS:
        provider = getattr(adapter, provider_name)
        if hasattr(provider, "selected_policy"):
            monkeypatch.setattr(provider, "selected_policy", lambda: None)
        if hasattr(provider, "enabled"):
            monkeypatch.setattr(provider, "enabled", lambda: False)

        def reject_legacy(*args, **kwargs):
            raise AssertionError("legacy election must not run during source collection")

        monkeypatch.setattr(provider, "choose", reject_legacy)

    modules = {(4, 0): normal(GRID_TEXT, 4), (8, 1): normal(GRID_TEXT + "\n", 8)}
    reference, alternate = [row(*key, module) for key, module in modules.items()]
    loads = Counter()

    def load(w, t):
        loads[w, t] += 1
        return modules[w, t], {}

    report = dict(dynamic_work=dict(baseline=dynamic(reference), candidates=[alternate | dynamic(alternate)]))
    facts, diagnostics = adapter.collect_sources([alternate], reference, report, options(GRID_BINDING),
        (4, 1, 1), None, tmp_path, load, reject_legacy)
    assert set(facts) == set(diagnostics) == set(adapter.PROVIDERS)
    for name in ("grid_predicate_direction", "masked_mean"):
        assert diagnostics[name]["status"] == "collected"
        assert {item.key for item in facts[name]} == set(modules)
        assert all(item.kind == "fact" and not item.scenarios for item in facts[name])
        assert diagnostics[name]["evidence"]
    assert loads == {(4, 0): 1, (8, 1): 1}
    assert facts["grid_predicate_direction"][0].normal_sha == reference["normal_ttgir_sha256"]
    for name in ("atomic_exchange", "matrix_pressure", "loop_operand_span", "keyed_workload"):
        assert not facts[name] and diagnostics[name]["status"] == "not_matched"


def test_keyed_contract_collector_needs_no_price_or_distribution(monkeypatch, tmp_path):
    module = normal(KEYED_TEXT, 4)
    reference = row(4, 0, module)
    native = SimpleNamespace(analyze_current_layout_transport_closure=lambda *_: json.dumps(
        dict(scoped_work=KEYED_SCOPE)))

    def forbidden(*args, **kwargs):
        raise AssertionError("keyed fact extraction must precede legacy scenario work")

    monkeypatch.setattr(adapter.keyed_workload, "activity", forbidden)
    monkeypatch.setattr(adapter.keyed_workload, "physical_profile", forbidden)
    monkeypatch.setattr(adapter.keyed_workload, "choose", forbidden)
    monkeypatch.setattr(adapter.keyed_workload, "selected_policy", lambda: None)
    facts, diagnostics = adapter.collect_sources([], reference, {}, options(KEYED_BINDING),
        (3, 1, 1), native, tmp_path, lambda *_: (module, {}), None)
    fact, = facts["keyed_workload"]
    assert fact.key == (4, 0) and fact.normal_sha == reference["normal_ttgir_sha256"]
    assert fact.facts["program_id_mapping"]["checked_programs"] == 3
    assert diagnostics["keyed_workload"]["status"] == "collected"
    assert diagnostics["masked_mean"]["status"] == "unavailable"


def test_source_failures_are_preserved_and_isolated(monkeypatch, tmp_path):
    module = normal(GRID_TEXT, 4)
    reference, alternate = row(4, 0, module), row(8, 1)
    calls = Counter()

    def load(w, t):
        calls[w, t] += 1
        if w == 8:
            raise RuntimeError("retained normal read failed")
        return module, {}

    bad_projection = dynamic(alternate) | {"input_sha256": "bad identity"}
    # Keep the candidate key but preserve its contradictory projection identity.
    report = dict(dynamic_work=dict(baseline=dynamic(reference), candidates=[alternate | bad_projection]))
    facts, diagnostics = adapter.collect_sources([alternate], reference, report, options(GRID_BINDING),
        (4, 1, 1), None, tmp_path, load, None)
    assert diagnostics["grid_predicate_direction"]["status"] == "partial"
    assert len(facts["grid_predicate_direction"]) == 1
    failed = diagnostics["grid_predicate_direction"]["evidence"]["scores"][1]
    assert failed["unavailable"] == "retained normal read failed"
    assert diagnostics["masked_mean"]["status"] == "partial"
    assert len(facts["masked_mean"]) == 1
    assert calls == {(4, 0): 1, (8, 1): 1}

    def error(*args, **kwargs):
        raise RuntimeError("injected extractor error")

    monkeypatch.setattr(adapter.grid_predicate_direction, "collect_execution_facts", error)
    facts, diagnostics = adapter.collect_sources([], reference, report, options(GRID_BINDING),
        (4, 1, 1), None, tmp_path, load, None)
    assert not facts["grid_predicate_direction"]
    assert diagnostics["grid_predicate_direction"]["status"] == "error"
    assert diagnostics["grid_predicate_direction"]["reason"]["reason"] == "injected extractor error"
    assert facts["masked_mean"]


def test_unbound_launch_skips_every_source(tmp_path):
    reference = row(4, 0, normal(GRID_TEXT, 4))

    def unexpected(*args):
        raise AssertionError("unbound launch must not load normal candidates")

    facts, diagnostics = adapter.collect_sources([], reference, {}, options(GRID_BINDING),
        (1, 1, 1), None, tmp_path, unexpected, unexpected)
    assert all(not items for items in facts.values())
    assert all(row["status"] == "unavailable" for row in diagnostics.values())


def test_c4_replays_missing_activity_without_aggregate_price(monkeypatch, tmp_path):
    normal_modules = {(4, 0): normal(GRID_TEXT, 4), (8, 1): normal(GRID_TEXT+"\n", 8),
                      (2, 0): normal(GRID_TEXT+"\n\n", 2), (4, 3): normal(GRID_TEXT+"\n\n\n", 4)}
    scored_modules = {key: normal("// scored\n"+module.str_nodebug(), key[0])
                      for key, module in normal_modules.items()}
    members = {key: row(*key, module) | dict(input_sha256=sha256(scored_modules[key].str_nodebug().encode()).hexdigest())
               for key, module in normal_modules.items()}
    reference, alternative, reused, covered = members.values()
    reference["failure"] = "control path or supported value binding could not be proved for every CTA"
    alternative["scenarios"] = [dict(raw=dict(control_flow_scenarios=dict(status="bounded_incomparable")))]
    reused["failure"] = reference["failure"]
    covered["failure"] = "missing typed semantic service"
    report = dict(dynamic_work=dict(baseline=dict(unavailable=["dynamic control has no absolute execution price"]),
                                    candidates=[reused | dynamic(reused)]))
    old = json.dumps(report,sort_keys=True)
    replay = Counter()
    def load_scored(candidate):
        key = candidate["num_warps"], candidate["trial"]
        replay[key] += 1
        return scored_modules[key]

    native = SimpleNamespace(projected_structural_service=lambda module,*_: json.dumps(dict(
        available=True, aggregate_execution_available=False, aggregate_execution_reason="unresolved CFG multiplicity",
        dynamic_control=dynamic(reference)["work"] | dict(unmodeled_control=True,scenarios={}))))
    facts, diagnostics = adapter.collect_sources(list(members.values()),reference,report,options(GRID_BINDING),(4,1,1),
        native,tmp_path,lambda w,t:(normal_modules[w,t],{}),None,load_scored=load_scored)
    assert replay=={(4,0):1,(8,1):1}
    assert json.dumps(report,sort_keys=True)==old
    mask_facts={fact.key:fact for fact in facts["masked_mean"]}
    assert set(mask_facts)=={(4,0),(8,1),(2,0)}
    for key in ((4,0),(8,1)):
        fact=mask_facts[key]
        assert fact.kind=="fact" and not fact.scenarios
        assert fact.facts["memory_operations"] and not fact.facts["physical_per_cta_scenarios"]
        provenance=fact.facts["projection_provenance"]
        assert provenance["input_sha256"]==members[key]["input_sha256"]
        assert not provenance["aggregate_execution_available"] and not provenance["whole_kernel_price_used"]
    proof=diagnostics["masked_mean"]["evidence"]["native_control_replay"]
    assert proof["replay_count"]==2 and proof["reused_receipts"]==1


def test_c4_replay_rejects_wrong_scored_input_before_native_call(tmp_path):
    module=normal(GRID_TEXT,4)
    reference=row(4,0,module) | dict(failure="control path or supported value binding could not be proved for every CTA")
    def forbidden(*_):
        raise AssertionError("mismatched scored input must not enter native analysis")

    facts,diagnostics=adapter.collect_sources([],reference,{},options(GRID_BINDING),(4,1,1),
        SimpleNamespace(projected_structural_service=forbidden),tmp_path,lambda *_:(module,{}),None,
        load_scored=lambda _:module)
    assert not facts["masked_mean"]
    evidence=diagnostics["masked_mean"]["evidence"]["native_control_replay"]
    assert evidence["replay_count"]==0
    assert evidence["targeted"][0]["unavailable"]==["dynamic receipt replay does not bind the verified scored TTGIR"]
