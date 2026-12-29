"""Bind narrowly scoped coverage to an already reconciled native trace."""
from collections import Counter

from ..core.profiles import deployment_limits
from ..models.memory import paired_service
from .ordinary_service import bound_local_prices, local_scope
from ..models.memory.batch_return import packet_range, return_classes


STATIC_MASK = "buffer-static-masked-packet-composition"


def _static_packets(raw):
    # Native static-packet-offsets rows are emitted only for a successful
    # exact masked offset table lookup. A linear or compact-mask batch
    # has a different producer; it cannot establish this obligation.
    priced = raw.get("buffer_concurrency") or {}
    if (not priced.get("source") or priced.get("completion_granularity") != "whole wave batch result"
            or not raw.get("input_sha256") or not raw.get("profile_payload_sha256")
            or not raw.get("execution_context_sha256") or raw.get("score_available") is not True):
        return None
    batches = [b for b in priced.get("batches", ()) if b.get("packet_order") == "static-packet-offsets"]
    if not batches:
        return None
    waves = raw["num_warps"]
    multi = Counter()
    for b in batches:
        if (b.get("direction") not in ("load", "store") or b.get("active_ctas_per_cu") != 1
                or b.get("waves_per_cta") != waves
                or any(type(b.get(k)) is not int or b[k] <= 0
                       for k in ("packets", "wave_batches", "active_packet_lanes", "lane_bytes"))
                or type(waves) is not int or waves <= 0 or b["wave_batches"] % waves
                or b["active_packet_lanes"] > 64 * waves * b["packets"]):
            return None
        if b["packets"] > 1:
            multi[b["direction"], b["lane_bytes"], b["packets"]] += b["wave_batches"]
    if multi and not _bound_static_multi(raw, multi):
        return None
    return dict(source=priced["source"], input_sha256=raw["input_sha256"],
                context_sha256=raw["execution_context_sha256"], table_hits=sum(b["wave_batches"] for b in batches))


def _bound_static_multi(raw, multi):
    # An exact table supplies one endpoint for the entire physical wave
    # result. A split cadence or a different lane width cannot consume it.
    try:
        work = paired_service._work(raw)
        exact, _ = return_classes(raw, work, linear_required=paired_service.LINEAR in deployment_limits(raw))
        for (direction, width, count), required in multi.items():
            matches = (work[op] for op in exact if work[op]["direction"] == direction
                       and work[op].get("lane_bytes_min") == work[op].get("lane_bytes_max") == width)
            if sum(item["packet_wait"]["multi_packet_wave_batches"] for item in matches
                   if (span := packet_range(item)) and span[0] <= count <= span[1]) < required:
                return False
    except (KeyError, TypeError, ValueError):
        return False
    return True


def observe_traced(raw, rates, *, upper, local_prices=None):
    """Observe a reconciled calendar and carry its separate service obligations."""
    limits = deployment_limits(raw)
    proof = _static_packets(raw) if upper and STATIC_MASK in limits else None
    if proof is None:
        endpoint = paired_service.observe(raw, rates, upper=upper)
    else:
        # Never mutate the nominal receipt or remove an unrelated limit.
        traced = dict(raw, deployment_ineligible_reason=None,
                      deployment_ineligible_reasons=sorted(limits - {STATIC_MASK}))
        endpoint = paired_service.observe(traced, rates, upper=True)
        if (not endpoint.get("reason") and not endpoint.get("open_batch_tasks")
                and proof["table_hits"] <= endpoint["wave_batches"]):
            endpoint["static_packet_binding"] = proof
            endpoint["covered_limits"] = sorted(set(endpoint.get("covered_limits", ())) | {STATIC_MASK})
    if binding := raw.get("calendar_trace_binding"):
        endpoint["trace_binding"] = binding
        try:
            if scope := local_scope(raw, binding):
                endpoint["ordinary_local_scope"] = scope
                if scope.get("serial_cut") and not scope["unbound_limits"]:
                    rest = dict(raw, deployment_ineligible_reason=None,
                                deployment_ineligible_reasons=sorted(limits - set(scope["limits"])))
                    residual = paired_service.observe(rest, rates, upper=upper, cut=scope["serial_cut"])
                    residual["trace_binding"] = binding
                    endpoint["residual"] = residual
                if prices := bound_local_prices(raw, scope, local_prices):
                    endpoint["ordinary_local_prices"] = prices
        except (KeyError, IndexError, OverflowError, TypeError, ValueError) as error:
            endpoint["ordinary_local_scope_failure"] = str(error)[:240] or type(error).__name__
    return endpoint
