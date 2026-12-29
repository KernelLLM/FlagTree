"""Compatibility exports for callers using the original Wave cost module."""

from .layout_opt.core.cost import (
    MINIMUM_SPEEDUP, RESOURCE_ADMISSION_SOURCE, RESOURCE_UNPRICED_WORK, RESOURCE_UNKNOWN_ALLOCATION,
    RESOURCE_MISSING_LDS_MODE, RESOURCE_LOST_ISSUE_PARTITIONS, RESOURCE_LOST_RESIDENT_WAVES,
    RESOURCE_LOST_PROJECTED_WAVES, RESOURCE_ENVELOPE_REGRESSION, RESOURCE_CTA_DEMAND_INCREASE,
    RESOURCE_NOMINAL_MARGIN, RESOURCE_NO_INDEPENDENT_REDUCTION, _RESOURCE_MISSING_PRICE,
    _RESOURCE_CAPACITY_LOSSES, _RESOURCE_HARD_REJECTIONS, _SHARED_EXCHANGE_REQUIRED, _SHARED_EXCHANGE_ALLOWED,
    resource_price_missing, resource_capacity_losses, resource_gate_outcome,
    can_refine_unpriced_resource_work, can_refine_resource_shared_exchange, has_aggregate_execution,
    valid_cost, WaveCost, WaveCostComparison, WaveAdmission, DEFAULT_ADMISSION, SECONDARY_ADMISSION,
    compare_costs, stable_cost_key,
)
