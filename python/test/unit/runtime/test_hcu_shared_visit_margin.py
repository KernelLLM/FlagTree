import pytest

from triton.backends.hcu.layout_shared_loop_cost import compare_visit_prices


def sequence(name, *children, root=False):
    return dict(kind="root" if root else "sequence", region_id=name, children=children)


def loop(name, body, count=None, **domain):
    return dict(kind="loop", region_id=name, children=[body], trip_count=count, **domain)


def branch(name, yes, no, taken=None):
    return dict(kind="branch", region_id=name, children=[yes, no], taken_arm=taken)


def compare(tree, prices):
    lhs = {key: (old, old) for key, (old, _) in prices.items()}
    rhs = {key: (new, new) for key, (_, new) in prices.items()}
    certificate = dict(proved=True, control_sha256="source-bound", region_tree=tree,
                       priced_region_ids=list(prices), operations=[])
    return compare_visit_prices(certificate, {"early": (lhs, rhs)}, 1.05)


def test_zero_iterations_can_tie_and_activated_paths_get_a_proven_ratio_floor():
    tree = sequence("root", loop("l", sequence("body")), root=True)
    price, detail = compare(tree, {"root": (25., 25.), "body": (12., 9.)})
    assert price.qualifies and price.minimum_speedup == pytest.approx(37 / 34)
    assert detail["scenarios"]["early"]["minimum_delta_ns"] == 0
    assert detail["scenarios"]["early"]["active_margin_minimum_ns"] == pytest.approx(1.3)
    weak, _ = compare(tree, {"root": (120., 120.), "body": (12., 9.)})
    assert not weak.comparable and weak.reason == "below-adoption-margin-on-active-visits"


def test_exact_zero_skips_nonzero_nested_work_and_fixed_totals_keep_the_strict_threshold():
    inactive = loop("l", sequence("body", loop("nested", sequence("inner"))), 0)
    report, detail = compare(sequence("root", inactive, root=True),
                             {"root": (21., 20.), "body": (10., 800.), "inner": (1., 600.)})
    assert not report.qualifies and report.reason == "below-adoption-margin"
    assert detail["scenarios"]["early"]["fixed_quote_ns"] == (21., 20.)
    gained, _ = compare(sequence("root", inactive, root=True),
                        {"root": (22., 20.), "body": (10., 800.), "inner": (1., 600.)})
    assert gained.qualifies and gained.minimum_speedup == 1.1


def test_bounded_shared_count_and_independent_unbounded_loop_directions():
    bounded = loop("n", sequence("body"), minimum_visits=2, maximum_visits=5)
    safe, data = compare(sequence("root", bounded, root=True), {"root": (50., 35.), "body": (4., 6.)})
    assert safe.qualifies
    assert data["scenarios"]["early"]["minimum_delta_ns"] == 5.
    only_bound = loop("n", sequence("body"))
    independent = loop("m", sequence("other"))
    incomplete, detail = compare(sequence("root", only_bound, independent, root=True),
                                 {"root": (50., 35.), "body": (4., 6.), "other": (20., 5.)})
    assert not incomplete.comparable
    assert detail["scenarios"]["early"]["negative_unbounded"]


def test_unknown_branch_inside_unknown_loop_cannot_assert_repeated_positive_mix():
    conditional = branch("if", sequence("good"), sequence("neutral"))
    loops = loop("outer", sequence("body", loop("inner", sequence("visit", conditional))))
    result, proof = compare(sequence("root", loops, root=True),
                            {"root": (0., 0.), "good": (12., 4.), "neutral": (100., 100.)})
    assert not result.comparable and result.reason == "below-adoption-margin-on-active-visits"
    assert proof["scenarios"]["early"]["minimum_delta_ns"] == 0.


def test_known_if_versus_unknown_if_has_distinct_shared_paths():
    controls = branch("if", sequence("good"), sequence("bad"), taken=0)
    atoms = {"root": (10., 10.), "good": (15., 8.), "bad": (5., 100.)}
    result, _ = compare(sequence("root", controls, root=True), atoms)
    assert result.qualifies and result.minimum_speedup == 25. / 18.
    result, detail = compare(sequence("root", controls | {"taken_arm": None}, root=True), atoms)
    assert not result.comparable and detail["scenarios"]["early"]["minimum_delta_ns"] == -95.


def test_same_symbolic_visit_domain_retains_distinct_ratio_floors():
    tree = sequence("root", loop("l", sequence("body")), root=True)
    one, _ = compare(tree, {"root": (0., 0.), "body": (18., 15.)})
    two, _ = compare(tree, {"root": (0., 0.), "body": (18., 10.)})
    assert one.minimum_speedup == pytest.approx(1.2)
    assert two.minimum_speedup == pytest.approx(1.8)
    assert two.minimum_speedup > one.minimum_speedup > 1.05
    invalid, _ = compare(tree, {"root": (0., 0.), "body": (18., 0.)})
    assert not invalid.comparable and invalid.reason == "unproved-finite-active-speedup-floor"


def test_unbound_unsigned_comparison_cannot_match_a_signed_source_domain():
    from triton.backends.hcu.layout_source_visits import _inspect
    from types import SimpleNamespace
    arm = SimpleNamespace(verify=lambda: True, str_nodebug=lambda: "scf.for unsigned %i = %a to %b step %c")
    with pytest.raises(ValueError, match="unsigned-loop-comparison"):
        _inspect(arm, None, "")


def test_priced_transport_binds_all_inputs_and_only_the_exported_text():
    from hashlib import sha256

    from triton.backends.hcu.layout_source_visits import _transport_identity

    def digest(text):
        return sha256(text.encode()).hexdigest()

    text, input_text, context = "typed transport", "recorded input", "launch context"
    export = dict(schema="hcu-layout-transport-module-v1", ttgir=text, sha256=digest(text),
                  input_sha256=digest(input_text), execution_context_sha256=digest(context))
    assert _transport_identity(export, input_text, context) == text
    for key in ("ttgir", "sha256", "input_sha256", "execution_context_sha256", "schema"):
        with pytest.raises(ValueError, match="priced-transport-module"):
            _transport_identity(export | {key: "changed"}, input_text, context)
