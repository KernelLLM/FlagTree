"""Expose ordinary TTGIR global requests already priced by the native graph.

A non-buffer vector access has no buffer-domain rows. Its queue reservation
is still observable. Keep the calibrated per-wave demand and the endpoint
in which one request at a time can make progress, on the same two arms.
"""
from math import isclose
import re

from ..core.cost import valid_cost
from ..core.receipts import _fingerprint

_QUEUE = re.compile(r"cu\d+:slot\d+:wave\d+:global_inflight")


def required(point):
    return any(k.startswith(("tt.load|tensor:!tt.ptr<", "tt.store|tensor:!tt.ptr<"))
               for k in point.get("coverage") or () if isinstance(k, str))


def observe(raw):
    """Report demand in ns, not packet counts multiplied by an assumed wait."""
    try:
        entries = raw["global_wave_requests"]
        queue = raw["global_request_queue"]
        channels = queue["requests_per_wave"]
        if (raw.get("score_available") is not True or raw.get("time_unit") != "ns" or not entries
                or type(channels) is not int or channels < 1 or "calendar_demand_pruned" in raw
                or raw.get("width_specific_memory_services") is not True):
            return None
        widths = {}
        for e in entries:
            direction, width, amount = (e[k] for k in ("direction", "lane_bytes", "wave_requests"))
            if (direction not in ("load", "store") or type(width) is not int or width <= 0
                    or type(amount) is not int or amount <= 0 or (direction, width) in widths):
                return None
            widths[direction, width] = amount
        requests = sum(widths.values())
        if type(queue["modeled_packets"]) is not int or requests != queue["modeled_packets"]:
            return None
        busy = {}
        for service in raw["resource_demands"]:
            name = service["resource"]
            if not name.endswith(":global_inflight"):
                continue
            value, lower = service["busy_channel_ns"], service["demand_lower_bound_ns"]
            if (not _QUEUE.fullmatch(name) or name in busy or type(service["channels"]) is not int
                    or service["channels"] != channels or not valid_cost(value) or not valid_cost(lower)
                    or not isclose(value / channels, lower, rel_tol=1.e-9)):
                return None
            busy[name] = value
        if not busy or len(busy) > requests:
            return None
        return dict(queue_sha256=_fingerprint([entries, queue, busy]), calibrated_channels=channels,
                    requests=requests, wave_slots=len(busy), maximum_busy_ns=max(busy.values()),
                    by_width=[list(k) + [v] for k, v in sorted(widths.items())])
    except (AttributeError, ArithmeticError, KeyError, TypeError, ValueError):
        return None


def seal(point, evidence):
    binding = point["service_receipt"]
    keys = ("input_sha256", "context_sha256", "profile_sha256")
    data = {k: binding[k] for k in keys}
    return dict(**data, tasks=point["service_tasks"], demand=evidence,
                proof_sha256=_fingerprint([data, point["service_tasks"], evidence]))


def pair(report, before, after):
    """An empty tuple means outside this domain. None means incomplete."""
    if not required(before) and not required(after):
        return ()
    results = []
    try:
        for point in (before, after):
            source = point["service_receipt"]["input_sha256"]
            proof = report["completion_requests"][source][point["profile_sha256"]]
            evidence = proof["demand"]
            if (proof != seal(point, evidence) or not evidence["queue_sha256"]
                    or proof["profile_sha256"] != point["profile_sha256"]
                    or not valid_cost(evidence["maximum_busy_ns"])):
                return None
            results.append(evidence)
        if results[0]["calibrated_channels"] != results[1]["calibrated_channels"]:
            return None
        return tuple(d["maximum_busy_ns"] for d in results)
    except (AttributeError, ArithmeticError, KeyError, TypeError, ValueError):
        return None
