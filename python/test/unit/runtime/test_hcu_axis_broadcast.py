"""Independent of any operator name or tuning budget."""
import pytest

from triton.backends.hcu import layout_matrix_axis_cost as axis


def _guard(bound="%clamped", pred="sge", branch="slt", compare="minsi"):
    return f"""
      %length = tt.load %ptr : !tt.ptr<i32>
      %clamped = arith.minsi %length, %capacity : i32
      %guard = arith.cmpi {pred}, %begin, %clamped : i32
      cf.cond_br %guard, ^bb1, ^bb2
    ^bb2:
      %end = arith.{compare} %extra, {bound} : i32
      %inside = arith.cmpi {branch}, %first, %end : i32
      scf.if %inside {{
    """


def test_clamped_guard_requires_the_same_signed_scalar():
    assert axis._guard_and_branch_share_ssa(_guard())
    assert axis._guard_and_branch_share_ssa(_guard().replace("i32", "i64"))
    for program in (_guard("%length"), _guard(pred="uge"), _guard(branch="sle"),
                    _guard(compare="minui"), _guard().replace("cf.cond_br %guard,", "cf.cond_br %other,"),
                    _guard().replace("%clamped = arith.minsi", "%other = arith.minsi")):
        assert not axis._guard_and_branch_share_ssa(program)


def _pressure(alias=1, operation="tt.broadcast"):
    def footprint(index, group, words, site):
        return dict(value=index, alias_group=group, packed_words=words,
                    unpacked_words=words * 2, definition_operation=site, element_bits=16)

    return dict(allocation_site_schema="normal-ssa-allocation-sites-v1", available=True, unknown_values=[],
                footprints=[footprint(0, 1, 3, 1), footprint(1, alias, 12, 2), footprint(2, 2, 5, 3)],
                allocation_sites=[dict(name=operation, reads=[0], writes=[1], operation=2)],
                live_points=[dict(live_values=[0, 1]), dict(live_values=[1, 2])])


def test_count_register_local_broadcast_once_per_live_group():
    assert axis._broadcast_peaks(_pressure()) == (8, 16)
    assert axis._broadcast_peaks(_pressure(alias=3)) == (17, 34)
    assert axis._broadcast_peaks(_pressure(operation="ttg.convert_layout")) == (17, 34)
    assert axis._broadcast_peaks(dict(_pressure(), live_points=[dict(live_values=[0, 1])])) == (3, 6)


@pytest.mark.parametrize("patch", [dict(live_points=[]), dict(available=False), dict(unknown_values=[1]),
                                   dict(allocation_site_schema="unknown")])
def test_invalid_live_range_fails_closed(patch):
    with pytest.raises(ValueError):
        axis._broadcast_peaks(dict(_pressure(), **patch))


def test_disputed_pressure_requires_both_residency_bounds_and_no_upper_growth():
    default = dict(pressure=(150, 300), resident_waves=(12, 8))
    arm = dict(pressure=(154, 294), resident_waves=(12, 8))
    assert axis._preserves_supply(default, arm)
    assert not axis._preserves_supply(default, dict(arm, pressure=(154, 301)))
    for available in ((8, 8), (12, 4)):
        assert not axis._preserves_supply(default, dict(arm, resident_waves=available))
