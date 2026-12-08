import pytest


live_widths = pytest.importorskip("triton.backends.hcu.wave_generator.live_widths")


@pytest.mark.parametrize("saved_candidate", [False, True])
def test_live_generation_retains_materialized_candidate_on_deadline(tmp_path, monkeypatch, saved_candidate):
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified")
    (tmp_path / "w4.ttgir").write_text("ordinary")

    def freeze(args, width, seed, *_):
        if saved_candidate:
            chosen = seed | {"proposal_role": "price-topk", "early_path": "verified.ttgir", "depth": 2}
            live_widths.write(tmp_path / "static/live/w4/CHECKPOINT.json",
                              {"finalists": [seed, chosen], "summary": {"raw_choices": 19}})
        raise live_widths.WidthDeadlineExceeded("deadline")

    monkeypatch.setattr(live_widths, "freeze_width", freeze)
    live_widths.generate(tmp_path, tmp_path / "mock-probe", [4])
    result = live_widths.read(tmp_path / "generated.json")
    assert len(result["rows"]["4"]) == 1 + int(saved_candidate)
    assert result["widths"]["4"]["state"] == ("partial" if saved_candidate else "timed-out")
    if saved_candidate:
        assert result["rows"]["4"][1]["early_path"] == "verified.ttgir"


def test_online_state_budget_keeps_verified_candidates_without_a_timer(tmp_path, monkeypatch):
    (tmp_path / "w4.ttgir").write_text("ordinary")
    monkeypatch.setenv("FLAGTREE_LAYOUT_TUNING_PASS", "wave-unified-ttgir")

    def freeze(args, width, seed, *_):
        assert (args.k, args.x, args.rank_state_budget, args.solve_seconds) == (1, 4, 10_000, None)
        chosen = seed | {"proposal_role": "price-topk", "early_path": "verified.ttgir", "depth": 2}
        return [seed, chosen], {"ranks_exact": False, "rank_search": {"states": 10_000, "cutoff": "max_states"}}

    def fail_timer(*args):
        pytest.fail("The online state policy must not start a time limit")

    monkeypatch.setattr(live_widths, "freeze_width", freeze)
    monkeypatch.setattr(live_widths.signal, "setitimer", fail_timer)
    live_widths.generate(tmp_path, tmp_path / "mock-probe", [4])

    result = live_widths.read(tmp_path / "generated.json")
    width = result["widths"]["4"]
    assert width["generation_budget_seconds"] is None and width["rank_search_budget_seconds"] is None
    assert width["rank_search_state_budget"] == 10_000
    assert width["rank_search"]["cutoff"] == "max_states"
    assert result["rows"]["4"][1]["early_path"] == "verified.ttgir"
