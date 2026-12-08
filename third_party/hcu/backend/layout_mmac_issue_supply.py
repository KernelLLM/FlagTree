"""Check the shared issue capacity of a frozen projected MMAC comparison."""

import math


ISSUE_SUPPLY_DEPTH = {"single-wave": 1, "two-wave": 2}
POLICY = "projected-mmac-issue-supply-v1"


def compare(grid, compute_units, partitions, warps, cta_capacity, mode):
    """Apply the same balanced CTA distribution and issue test to both layouts."""
    if mode not in ISSUE_SUPPLY_DEPTH:
        raise ValueError("unknown projected MMAC issue supply mode")
    launch_ctas = math.prod(grid)
    active_cus = min(launch_ctas, compute_units)
    if active_cus <= 0 or partitions <= 0:
        raise ValueError("MMAC issue supply requires a positive launch and partition count")
    ctas_per_active_cu, cta_remainder = divmod(launch_ctas, active_cus)
    depth = ISSUE_SUPPLY_DEPTH[mode]
    demand = partitions * depth
    scenarios = {}
    for name, capacities in cta_capacity.items():
        effective_ctas = [min(ctas_per_active_cu, capacity) for capacity in capacities]
        waves = [count * layout_warps for count, layout_warps in zip(effective_ctas, warps, strict=True)]
        issue_capacity = [min(wave_count, demand) for wave_count in waves]
        scenarios[name] = dict(cta_capacity=capacities, ctas_at_balanced_floor=effective_ctas,
                               available_waves=waves, covered_ready_wave_slots=issue_capacity,
                               covered_issue_partitions=[min(wave_count, partitions) for wave_count in waves])
    qualified = set(scenarios) == {"packed", "unpacked"} and all(
        scenario["covered_ready_wave_slots"][1] >= scenario["covered_ready_wave_slots"][0] > 0
        for scenario in scenarios.values()
    )
    return dict(policy=POLICY, mode=mode, qualified=qualified, grid=list(grid), active_cus=active_cus,
                issue_partitions=partitions, waves_per_partition_endpoint=depth, requested_wave_slots=demand,
                cta_count_floor_per_active_cu=ctas_per_active_cu, active_cus_with_extra_cta=cta_remainder,
                warps=list(warps), scenarios=scenarios)
