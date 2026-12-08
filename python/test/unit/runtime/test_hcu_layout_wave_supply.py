import pytest


supply = pytest.importorskip("triton.backends.hcu.layout_wave_supply")


def test_wave_retention_requires_cta_and_partition_capacity_in_every_scenario():
    base = {"packed": (4, 32), "unpacked": (4, 32)}
    candidate = {"packed": (4, 12), "unpacked": (4, 11)}
    assert supply.ready_wave_retention(base, candidate, 4, 1) == 11 / 32
    assert supply.ready_wave_retention(base, dict(candidate, unpacked=(3, 11)), 4, 1) == 0.
    assert supply.ready_wave_retention(base, dict(candidate, unpacked=(4, 7)), 4, 1) == 0.
    assert supply.ready_wave_retention(base, {"packed": (4, 12)}, 4, 1) == 0.
