"""Ordered HCU model registrations. Data only, without provider imports."""

from dataclasses import dataclass
from types import MappingProxyType


@dataclass(frozen=True)
class Specialist:
    name: str
    module: str
    setting: str
    preset: str = "1"


# First proposal wins. An unsuccessful backend attempt does not reopen the list.
SPECIALISTS = (
    Specialist("matrix_pressure", "matrix_pressure", "FLAGTREE_EARLY_ANALYTIC_MATRIX_PRESSURE",
               "local-lds-all-widths"),
    Specialist("masked_mean", "masked_mean", "FLAGTREE_EARLY_ANALYTIC_MASKED_MEAN"),
    Specialist("atomic_exchange", "atomic_exchange", "FLAGTREE_EARLY_ANALYTIC_ATOMIC_EXCHANGE"),
    Specialist("loop_operand_span", "loop_operand_span", "FLAGTREE_WAVE_LOOP_OPERAND_SPAN"),
    Specialist("grid_predicate_direction", "grid_predicate_direction", "FLAGTREE_WAVE_GRID_PREDICATE_DIRECTION"),
    Specialist("keyed_workload", "keyed_workload", "FLAGTREE_WAVE_KEYED_WORKLOAD", "joint"),
)


@dataclass(frozen=True)
class PriceModel(Specialist):
    """Calibrated provider with a price-specific cache identity."""


# Screen all enabled calibration domains before loading the common normal pool once.
PRICE_MODELS = (
    PriceModel("grouped_read_price", "grouped_read_price", "FLAGTREE_WAVE_GROUPED_READ_PRICE"),
    PriceModel("dual_recurrence_price", "dual_recurrence_price", "FLAGTREE_WAVE_DUAL_RECURRENCE_PRICE"),
    PriceModel("dual_paged_price", "dual_paged_price", "FLAGTREE_WAVE_DUAL_PAGED_PRICE"),
    PriceModel("linked_matrix_price", "linked_matrix_price", "FLAGTREE_WAVE_LINKED_MATRIX_PRICE"),
)

MODELS = MappingProxyType({spec.name: spec for spec in SPECIALISTS + PRICE_MODELS})

R17_ORDER = (
    "projected-sector-guard", "projected-collective-guard", "projected-mmac-guard",
    "projected-loop-exchange-guard", "projected-wave-pair-guard",
)


def nonlocal_conversion(reason):
    return reason.startswith("nonlocal layout conversion")


def dynamic_work(reason):
    return "loop bounds lack a proof" in reason or "data-dependent mask" in reason


# Each supplement sees the still-uncovered rows after its predecessor.
SUPPLEMENTS = (("transport_estimate", nonlocal_conversion), ("dynamic_work", dynamic_work))
EXCHANGES = (("collective_shared_exchange", False), ("collective_loop_exchange", True))

# Historical receipt order is a serialization contract, distinct from evaluation order.
RECEIPT_MODELS = (
    "event", "resource_fallback", "default_source_cost", "matrix_region_cost", "scoped_estimate",
    *(name for name, _ in SUPPLEMENTS), *(name for name, _ in EXCHANGES),
    "matrix_replica_transport", "matrix_axis_cost", "sector_after_event_cutoff", "r17_special",
    *MODELS, "width_cost",
)
