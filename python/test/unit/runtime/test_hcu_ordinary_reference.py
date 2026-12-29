"""Policy tests for the ordinary-reference experiment. No device or target timing."""
from types import SimpleNamespace

import pytest
from triton.backends.hcu.layout_opt.scheduling import ordinary_reference as subject
from triton.backends.hcu.layout_opt.scheduling.evaluator import freeze_pool
from triton.backends.hcu.layout_opt.policy.admission import freeze_unified_costs
from triton.backends.hcu.layout_opt.policy.dispatch import resolve_deployment
from triton.backends.hcu.layout_opt.core.identity import candidate_key, digest, ordinary_event_identity


def module(text, width):
    return SimpleNamespace(str_nodebug=lambda: text, verify=lambda: True,
                           get_int_attr=lambda _: width)


def scenarios(values):
    return [dict(profile_sha256=f"p{i}", predicted_ns=v, failure=None if v else "unpriced")
            for i,v in enumerate(values)]


def make_run(monkeypatch, *, same=False, reference_bad=False, risk=False):
    widths = (4,2,2,2,2,2,2)
    times = [(100,100),(50,50),(120,120),(None,None),(60,60),(70,70),(80,80)]
    new_times = [(300,300),(100,100),(60,60),(100,100),(400,400),(None,None),(70,70)]
    pairs, desc, early_mods, parent_mods, rows = {}, {}, {}, {}, []
    for i, w in enumerate(widths):
        key = (w, i)
        parent = parent_mods[key] = module(f"parent-{i}",w)
        early = early_mods[key] = module(f"early-{i}",w)
        normal = module(f"actual-{i}",w)
        pairs[key] = (normal, {"descriptor": i})
        desc[key] = ordinary_event_identity(*pairs[key])
        rows.append(dict(num_warps=w, trial=i, input_sha256=digest(early.str_nodebug()),
                         materialized_input_sha256=digest(parent.str_nodebug()),scenarios=scenarios(times[i])))
    if same:
        pairs[(4,0)] = (early_mods[4,0], {"descriptor":0})
        desc[(4,0)] = ordinary_event_identity(*pairs[4,0])
    if reference_bad:
        desc[(4,0)] = dict(desc[4,0], normal_with_abi_sha256="bad")
    # The last row has a wrong ABI, and the second-to-last has no quote.
    desc[(2,6)] = dict(desc[2,6], normal_with_abi_sha256="bad")
    profile = SimpleNamespace(profiles=[("","p0",""),("","p1","")], partitions=4,
                              has_partition_issue_bounds=False, partition_saturated_single_cta=False,
                              policy="unified-v2")
    report=freeze_pool(rows, 4, profile)
    previous=freeze_unified_costs(report)
    report["unified_cost"] = previous
    calls = []

    def evaluate(load, fingerprint):
        m=load()
        key=next(key for key,pair in pairs.items() if pair[0] is m)
        assert ordinary_event_identity(*pairs[key])["normal_sha256"] == fingerprint
        calls.append(key)
        return scenarios(new_times[key[1]])

    profile.evaluate = evaluate
    monkeypatch.setattr(subject,"UnifiedEvaluator",lambda *args: profile)
    run=SimpleNamespace(report=report,options=SimpleNamespace(num_warps=4,layout_analytic_wave_risk="strict" if risk else "off"),
                        grid=(1,1,1),frozen_normal=True,frozen_normal_identity=True,
                        describe_verified_event=lambda row:desc[candidate_key(row)],
                        load_verified_event=lambda row:pairs[candidate_key(row)],
                        load_cost_input=lambda row,scored:(early_mods if scored else parent_mods)[candidate_key(row)],
                        fixed_sha="fixture",ttir_file=None,parse_module=lambda _:None)
    native=SimpleNamespace(same_scored_layout=lambda *_:False)
    return run,previous,native,calls,pairs


def test_both_arms_ordinary_and_previous_rejections_absorbing(monkeypatch):
    run,old,native,calls,pairs=make_run(monkeypatch)
    result=subject.reprice_ordinary_reference_pool(run,old,native)
    assert (4,0) in calls and len(calls)==6  # ABI-conflicting candidate excluded before scoring
    assert [candidate_key(d) for d in result["admitted"]] == [(2,1),(2,3)]
    records={candidate_key(d):d for d in result["decisions"]}
    assert records[(2,2)]["blocked"] and records[(2,2)]["rejection"]=="candidate-advantage-below-minimum"
    assert records[(2,4)]["blocked"] and records[(2,4)]["rejection"]=="candidate-advantage-below-minimum"
    assert records[(2,5)]["blocked"] and records[(2,5)]["rejection"]==subject.MISSING
    assert records[(2,6)]["blocked"] and records[(2,6)]["rejection"]==subject.IDENTITY
    assert not result["uncovered"]
    receipt=run.report["ordinary_reference_reprice"]
    assert receipt["previous_pool"] is old and receipt["target_timings_used"] is False
    assert next(d for d in receipt["candidates"] if tuple(d["key"])==(2,2))["ordinary"]["admitted"]
    assert run.report["unified_baseline"]["scenarios"]==scenarios((300,300))
    choice=records[(2,1)]
    subject.check_reference_binding(run.report,choice,run.report["unified_baseline"],*pairs[4,0])
    with pytest.raises(ValueError):
        subject.check_reference_binding(run.report,choice,run.report["unified_baseline"],pairs[4,0][0],None)


def test_registered_complete_veto_absorbing(monkeypatch):
    run,old,native,calls,_=make_run(monkeypatch)
    decision=next(d for d in old["decisions"] if candidate_key(d)==(2,3))
    decision.update(source="guard-fixture",blocked=True,admitted=False,rejection="physical-veto")
    result=subject.reprice_ordinary_reference_pool(run,old,native)
    assert not next(d for d in result["decisions"] if candidate_key(d)==(2,3))["admitted"]
    assert next(d for d in result["decisions"] if candidate_key(d)==(2,3))["rejection"]=="physical-veto"


def test_old_risk_veto_absorbing(monkeypatch):
    from triton.backends.hcu.layout_opt.policy import risk
    run,old,native,_,_=make_run(monkeypatch,risk=True)
    def review(report,*args):
        queue=report["unified_cost"]["admitted"]
        assert {candidate_key(d) for d in queue}=={(2,1),(2,4),(2,5),(2,6)}
        assert report["unified_baseline"]["scenarios"]==scenarios((100,100))
        return [d for d in queue if candidate_key(d)!=(2,1)],dict(removed=[dict(num_warps=2,trial=1,reason="event-resource-reversal")])
    monkeypatch.setattr(risk,"review",review)
    result=subject.reprice_ordinary_reference_pool(run,old,native)
    assert [candidate_key(d) for d in result["admitted"]]==[(2,3)]
    assert next(d for d in result["decisions"] if candidate_key(d)==(2,1))["rejection"]=="event-resource-reversal"


@pytest.mark.parametrize("condition",["same","reference_bad"])
def test_same_reference_and_failed_binding_keep_previous_guard(monkeypatch,condition):
    run,old,native,calls,_=make_run(monkeypatch,**{condition:True})
    assert subject.reprice_ordinary_reference_pool(run,old,native) is old
    assert not calls and "ordinary_reference_reprice" not in run.report


def test_unavailable_cannot_start_width_or_special_chain():
    def forbidden(*args,**kwargs):
        raise AssertionError("fallback must not run")
    report=dict(ordinary_reference_reprice=dict(active=True))
    assert resolve_deployment(report,dict(admitted=[]),[],forbidden,secondary=None,choose_r17=forbidden,
                              choose_special=forbidden,choose_width=forbidden)==(None,"ordinary-reference-no-qualified-event")


@pytest.mark.parametrize("mode", ["missing", "mixed", "other"])
def test_non_event_or_uncovered_preexisting_route_unchanged(monkeypatch,mode):
    run,old,native,calls,_=make_run(monkeypatch)
    if mode=="missing":
        old["admitted"]=[]
    else:
        other=dict(old["admitted"][0],source="verified-other-route")
        old["admitted"]=[other] if mode=="other" else [*old["admitted"],other]
    assert subject.reprice_ordinary_reference_pool(run,old,native) is old
    assert not calls and "ordinary_reference_reprice" not in run.report


def test_all_old_risk_rejected_is_terminal(monkeypatch):
    from triton.backends.hcu.layout_opt.policy import risk
    run,old,native,calls,_=make_run(monkeypatch,risk=True)
    def review(report,*args):
        queue=report["unified_cost"]["admitted"]
        removed=[dict(num_warps=d["num_warps"],trial=d["trial"],reason="event-resource-reversal") for d in queue]
        return [],dict(removed=removed)
    monkeypatch.setattr(risk,"review",review)
    assert subject.reprice_ordinary_reference_pool(run,old,native) is old
    assert not calls and "ordinary_reference_reprice" not in run.report


@pytest.mark.parametrize("policy", ["unified-v1", "unified-v2"])
def test_policy_version_is_consistent_in_all_scenarios(policy):
    from triton.backends.hcu.layout_opt.policy.eligibility import active_policy

    def profile(name):
        return dict(layout_opt_policy=name, schema="early-analytic-service-profile-v3",
                    hardware_profile=dict(target="gfx936", wave_size=64, resources={"compute_units": {"value": 80}}))

    scenarios = [profile(policy) for _ in range(6)]
    from triton.backends.hcu.layout_opt.policy.eligibility import audit_widths
    from triton.backends.hcu.layout_opt.diagnostics.decision_trace import decision_trace

    active = active_policy(scenarios, True)
    assert active == policy
    assert audit_widths({"state": "all"}, [], [2, 4], policy=active)["policy"] == policy
    assert decision_trace({"layout_opt_policy": active})["policy"] == policy
    with pytest.raises(ValueError):
        active_policy(scenarios, False)
    scenarios[1] = profile("unified-v1" if policy == "unified-v2" else "unified-v2")
    with pytest.raises(ValueError, match="same experimental policy"):
        active_policy(scenarios, True)
    with pytest.raises(ValueError):
        active_policy([profile("unregistered")], True)


@pytest.mark.parametrize("invalid", ["absent", "projection", "normal", "parent", "missing-descriptor"])
def test_unverified_reference_does_not_start_an_ordinary_queue(monkeypatch, invalid):
    run, prior, native, calls, _ = make_run(monkeypatch)
    load = run.load_cost_input
    if invalid == "absent":
        run.frozen_normal = None
    elif invalid == "missing-descriptor":
        run.describe_verified_event = lambda row: None
    elif invalid == "normal":
        run.load_verified_event = lambda row: None
    else:
        run.load_cost_input = lambda row, scored: (
            module("mismatch", row["num_warps"]) if scored == (invalid == "projection") else load(row, scored))
    assert subject.reprice_ordinary_reference_pool(run, prior, native) is prior
    assert not calls and "ordinary_reference_reprice" not in run.report
