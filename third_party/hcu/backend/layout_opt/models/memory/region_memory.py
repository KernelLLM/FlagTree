"""One Normal TTGIR memory inventory per region invocation, before grid scaling."""

from collections import defaultdict
from dataclasses import dataclass
from math import isfinite


def _count(value):
    if type(value) not in (float, int) or not isfinite(value) or value < 0 or int(value) != value:
        raise ValueError("invalid VMEM inventory count")
    return int(value)


@dataclass
class RegionMemory:
    # A nominal issue group need not be one segment or one outstanding request.
    issue_packets: int = 0
    payload_bytes: int = 0
    unmasked_packets: int = 0
    unmasked_payload_bytes: int = 0
    issue_slots_upper: int = 0
    segment_requests_upper: int = 0
    traffic_bytes_upper: int = 0
    # Neither register ownership nor a transaction ceiling proves a wait.
    # None means unknown, including when the issue or bandwidth quote is known.
    exposed_wait_ns: float | None = None

    def add(self, row, *, require_mask):
        mask = row.get("has_ssa_mask")
        if require_mask and type(mask) is not bool:
            raise ValueError("unpriced-normal-memory-mask")
        packets = _count(row["charged_wave_packets"])
        payload = _count(row["charged_payload_bytes"])
        slots = _count(row["maximum_wave_issue_slots"])
        segments = _count(row["maximum_aligned_segment_requests"])
        size = _count(row["segment_bytes"])
        traffic = segments * size
        if not size or packets > slots or payload > traffic:
            raise ValueError("native VMEM bound does not cover the original charge")
        self.issue_packets += packets
        self.payload_bytes += payload
        if mask is False:
            self.unmasked_packets += packets
            self.unmasked_payload_bytes += payload
        self.issue_slots_upper += slots
        self.segment_requests_upper += segments
        self.traffic_bytes_upper += traffic

    def scenarios(self):
        # Compatibility interface for issue and link pricing. The upper
        # endpoint replaces the nominal payload, never adds a second charge.
        return {"nominal": (self.issue_packets, self.payload_bytes),
                "masked-empty": (self.unmasked_packets, self.unmasked_payload_bytes),
                "segment-upper": (self.issue_slots_upper, self.traffic_bytes_upper)}


def region_memory(projection, physical, *, require_mask=True):
    report = projection.get("projected_memory_request_bounds")
    if not report or report.get("schema") != "hcu-early-region-memory-request-bounds-v1":
        return None
    totals = defaultdict(RegionMemory)
    ids = set()
    for row in report["operations"]:
        region = row["control_region"]
        if (row["bound_available"] is not True or not region or row["operation"] in ids or
                row["kind"] not in {"load", "store"}):
            raise ValueError("unproved same-stage VMEM request bound")
        ids.add(row["operation"])
        totals[region].add(row, require_mask=require_mask)
    for region in physical.keys() | totals.keys():
        work = physical.get(region, {})
        entry = totals[region]
        if (entry.issue_packets != _count(work.get("global_wave_packets", 0)) or
                entry.payload_bytes != _count(work.get("global_payload_bytes", 0))):
            raise ValueError("same-stage VMEM operations do not reconcile to the region charge")
    return dict(totals)


def normal_memory(projection, physical):
    totals = region_memory(projection, physical)
    if totals is None:
        raise ValueError("unavailable-same-normal-memory-inventory")
    return {region: totals[region].scenarios() for region in physical}
