"""Paired-control evidence is tied to the exact layout program and launch."""

from types import SimpleNamespace

import pytest

from triton.backends.hcu.layout_opt.core.identity import digest
from triton.backends.hcu.layout_opt.policy import collection


def bound_run():
    context = '{"grid":[64,1,1]}'
    root = dict(policy="verified-ordinary-wave-layout-variants-v1", layout_only=True,
                source_sha256="a" * 64, fixed_program_sha256="b" * 64, context_sha256=digest(context))
    return SimpleNamespace(report=dict(frozen_logical_lineage=root), source=object(), fixed_sha="b" * 64,
                           options=SimpleNamespace(layout_execution_context=context), grid=(64, 1, 1),
                           load_cost_input=lambda row, scored: (row, scored))


@pytest.mark.parametrize("changed", [None, dict(layout_only=1), dict(policy="unknown"),
                                     dict(fixed_program_sha256="0" * 64), dict(context_sha256="0" * 64)])
def test_stale_lineage_cannot_produce_a_shared_control_certificate(monkeypatch, changed):
    run = bound_run()
    if changed is None:
        run.report.clear()
    else:
        run.report["frozen_logical_lineage"].update(changed)
    def unexpected(*args, **kwargs):
        pytest.fail("inspected control flow outside frozen inputs")
    monkeypatch.setattr(collection, "collect_visit_pairs", unexpected)
    facts, receipt = collection._collect_visits(run, [], None, None)
    assert not facts and receipt["status"] == "unavailable"


def test_control_facts_load_scored_inputs_and_verified_source(monkeypatch):
    run = bound_run()
    arm = {"trial": 1}
    def provider(source, rows, baseline, options, grid, native, load, *, source_sha256):
        assert source is run.source and grid == run.grid and options is run.options
        assert rows == [arm] and baseline is arm and load(arm) == (arm, True)
        assert source_sha256 == "a" * 64
        return [], dict(status="collected")
    monkeypatch.setattr(collection, "collect_visit_pairs", provider)
    assert collection._collect_visits(run, [arm], arm, None) == ([], dict(status="collected"))
