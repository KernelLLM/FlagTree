"""Explicit W16 grid keys must not interpolate or leak outside their assay."""
import pytest
from test_hcu_buffer_phase_supplement import native, run, phase, price


def test_w16_grid_exact_selection_and_unmeasured_abstention(run):
    g4=price(direction="load",b=16,W=16,C=1,issue=4.,completion=40.,grid_ctas=4)
    g6=price(direction="load",b=16,W=16,C=1,issue=6.,completion=60.,grid_ctas=6)
    for grid,value in ((4,40.),(6,60.)):
        report=run(direction="load",b=16,W=16,grid=grid,extra=phase(g4,g6))
        assert report["score_available"],report.get("failure")
        batch,=report["buffer_phase_supplement"]["batches"]
        assert batch["key"]["grid_ctas"]==grid
        assert batch["completion_ns"]==value
        assert batch["wave_batches"]==16*grid
    for unsupported in (1,5,7,80,81):
        report=run(direction="load",b=16,W=16,grid=unsupported,extra=phase(g4,g6),linear=True)
        assert not report["score_available"]
        assert "buffer_phase_supplement" not in report


def test_w16_store_requires_explicit_grid_assay(run):
    exact=price(direction="store",b=16,W=16,C=1,issue=10.,completion=50.,grid_ctas=6)
    report=run(direction="store",b=16,W=16,grid=6,extra=phase(exact))
    assert report["score_available"],report.get("failure")
    batch,=report["buffer_phase_supplement"]["batches"]
    assert batch["key"]["direction"]=="store" and batch["key"]["grid_ctas"]==6
    exact.pop("grid_ctas")
    report=run(direction="store",b=16,W=16,grid=6,extra=phase(exact))
    assert report["failure"]=="invalid independent buffer phase supplement"


@pytest.mark.parametrize("grid",[0,81,True,4.5])
def test_w16_grid_input_rejected(run,grid):
    report=run(extra=phase(price(direction="load",b=16,W=16,C=1,grid_ctas=grid)))
    assert report["failure"]=="invalid independent buffer phase supplement"


def test_w4_grid_key_rejected(run):
    report=run(extra=phase(price(W=4,grid_ctas=6)))
    assert report["failure"]=="invalid independent buffer phase supplement"
