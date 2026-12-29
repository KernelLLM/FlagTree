"""Wave admission uses one closed candidate set, including the secondary pass."""
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from triton.backends.hcu import layout_unified_scoring as s


class _Native:
    def __init__(self):
        self.calls = 0
        self.invalid = False

    def run_early_layout_search(self, module, context, profile, grid, fixed, **kw):
        self.calls += 1
        target = "projected " + module.str_nodebug()
        (Path(kw["trace_path"]) / "scored-candidate-0.ttgir").write_text(target)
        trial = dict(trial=0, ir_legal=not self.invalid, materialized_input_sha256=s.digest(module.str_nodebug()),
                     scored_input_sha256=s.digest(target), projection=["frozen"])
        return json.dumps(dict(fixed_program_sha256=fixed, backend_lowering_calls=0, ir_committed=False,
                               scoring_projection=s.UNIFIED_SCORE_PROJECTION_VERSION, trials=[trial]))


class _Inputs:
    def __init__(self, tmp):
        self.tmp = tmp
        self.native = _Native()
        self.inputs = []
        self.calls = 0
        self.add("initial")

    def add(self, text):
        p = self.tmp / f"test-{len(self.inputs)}.ttgir"
        p.write_text(text)
        self.inputs.append((p, sha256(p.read_bytes()).hexdigest()))

    def project(self, *, grid=(2, 1, 1), fixed="program", stage=0, arch="gfx936", defer=True, canonical=None,
                **args):
        self.calls += 1
        path = self.tmp / f"call-{self.calls}"
        opts = SimpleNamespace(**(dict(layout_analytic_thread_locality=True, layout_execution_context="ctx",
                                     layout_analytic_profile="p", layout_analytic_allow_assumptions=False,
                                     layout_analytic_hoist_loop_offsets=True, layout_wave_budget=(4, 4),
                                     num_warps=2) | args))

        def parse(p):
            raw = p.read_text()
            text = canonical if canonical and not raw.startswith("projected") else raw
            return SimpleNamespace(verify=lambda: True, get_int_attr=lambda name: opts.num_warps,
                                   str_nodebug=lambda: text)

        visible = {(opts.num_warps, j): (v[1], stage if j else 0) for j, v in enumerate(self.inputs)}
        r = s.score_frozen_branch(self.native, parse, self.inputs, path, opts, grid, fixed, dict(arch=arch),
                                  defer_calendar=defer, frozen_prefix_stages=visible)
        for j, trial in enumerate(r["trials"]):
            assert s.digest((path / f"scored-candidate-{j}.ttgir").read_text()) == trial["scored_input_sha256"]
        return r


@pytest.mark.parametrize("limit", [1, 2, 5, 8])
def test_freeze_membership_and_budget(limit):
    from triton.backends.hcu.layout_wave_pipeline import _freeze_pool
    rows = [(f"prefix-{i}", str(i)) for i in range(limit + 1)]
    pool = _freeze_pool({1: rows, 4: rows[:1]}, limit)
    rows.append(("late", "late"))
    assert pool[1] == tuple(rows[:-1]) and len(pool[4]) == 1
    with pytest.raises(TypeError):
        pool[1] += (rows[-1],)
    for invalid in ({}, {1: []}, {1: rows}):
        with pytest.raises(ValueError, match="pool size"):
            _freeze_pool(invalid, limit)


@pytest.mark.parametrize("flag", ["layout_analytic_prebroadcast", "layout_analytic_replicated_reads"])
def test_no_post_selection_generation(monkeypatch, flag):
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler_hcu import HIPBackend
    from triton.runtime._layout_model_context import bind_context
    backend = HIPBackend(GPUTarget("hip", "gfx936", 64))
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")
    opts = dict(layout_execution_context=bind_context({}, [], (2,)))
    default = backend.parse_options(opts.copy())
    assert getattr(default, flag) is False
    assert default.hash() == backend.parse_options(dict(opts, **{flag: False})).hash()
    assert default.layout_analytic_local_reduction and default.layout_analytic_lane_locality
    assert default.layout_analytic_secondary_admission and default.layout_analytic_width_secondary
    assert default.layout_analytic_wave_risk == "reserve-service"
    for val in (True, 1):
        with pytest.raises(ValueError, match="post-selection"):
            backend.parse_options(dict(opts, **{flag: val}))


def test_projection_preserves_verified_order(tmp_path):
    state = _Inputs(tmp_path)
    state.add("second")
    trial = state.project(stage=3)["trials"]
    assert [x["trial"] for x in trial] == [0, 1]
    assert [x["first_visible_wave_budget"] for x in trial] == [0, 3]
    assert all(x["projection"] == ["frozen"] for x in trial)
    assert state.native.calls == 2


@pytest.mark.parametrize("change", [
    dict(fixed="other"), dict(grid=(3, 1, 1)), dict(num_warps=1), dict(layout_execution_context="y"),
    dict(layout_analytic_profile="q"), dict(arch="gfx938"), dict(defer=False), dict(canonical="new"),
    dict(layout_analytic_thread_locality=False), dict(layout_analytic_allow_assumptions=True),
    dict(layout_analytic_hoist_loop_offsets=False)])
def test_identity_change_forces_native(tmp_path, change):
    state = _Inputs(tmp_path)
    state.project()
    state.project(**change)
    assert state.native.calls == 2


def test_prior_absent_or_invalid(tmp_path):
    state = _Inputs(tmp_path)
    state.native.invalid = True
    state.project()
    state.native.invalid = False
    state.project()
    assert state.native.calls == 2


def test_updated_file_with_manifest(tmp_path):
    state = _Inputs(tmp_path)
    state.project()
    state.inputs.clear()
    state.add("new")
    state.project()
    assert state.native.calls == 2


def test_updated_file_without_manifest(tmp_path):
    state = _Inputs(tmp_path)
    state.project()
    state.inputs[0][0].write_text("changed")
    with pytest.raises(ValueError, match="does not match"):
        state.project()
    assert state.native.calls == 1
