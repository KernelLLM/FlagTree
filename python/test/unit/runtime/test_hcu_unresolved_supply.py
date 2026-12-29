"""Supply checks for resource-only admissions with unresolved dependencies."""
import pytest

from triton.backends.hcu.layout_wave_supply import _unresolved_residency_loss


def lost(*, before=180, after=300, old_waves=12, new_waves=8, unresolved=1, target="gfx936"):
    return _unresolved_residency_loss(
        dict(unpacked_words_per_thread=before), dict(packed_words_per_thread=after),
        {("packed", "layout", 3): (4, old_waves)}, {("packed", "layout", 3): (4, new_waves)},
        dict(conditional_or_unresolved_ops=unresolved), target)


def test_unchanged_partition_count_can_hide_residency_loss():
    assert lost()
    assert lost(before=256, after=257)


@pytest.mark.parametrize("change", [dict(new_waves=12), dict(new_waves=16), dict(after=256), dict(before=257),
                                    dict(unresolved=0), dict(target="other")])
def test_residency_review_requires_confirmed_pressure_disagreement(change):
    assert not lost(**change)


def test_incomparable_supply_has_own_gate():
    assert not _unresolved_residency_loss({}, {}, {"original": (4, 12)}, {"projected": (4, 8)},
                                          dict(conditional_or_unresolved_ops=4), "gfx936")


def test_partition_loss_uses_the_existing_partition_gate():
    assert not _unresolved_residency_loss(
        dict(unpacked_words_per_thread=80), dict(packed_words_per_thread=320),
        {"same": (4, 12)}, {"same": (2, 2)}, dict(conditional_or_unresolved_ops=2), "gfx936")
