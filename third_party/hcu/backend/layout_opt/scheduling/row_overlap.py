"""A CTA-local admission scenario for newly introduced row LDS traffic."""

from collections import defaultdict
import re

from ..core.cost import valid_cost


_PARTIAL = re.compile(r"^(cta\d+:reduce\d+):w(\d+):row\d+:partial_store$")
_RESULT = re.compile(r"^(cta\d+:reduce\d+):w(\d+):result_read\d+$")
_BARRIER = re.compile(r"^(cta\d+:reduce(\d+)):barrier([12])$")
_ISSUE = re.compile(r"^(cu\d+):slot\d+:wave(\d+):lgkm_issue$")


def row_overlap_stages(report):
    """Find explicit row-plan phases with requests from multiple waves."""
    stages = {}
    for reduction in report.get("reduction_implementations", ()):
        if reduction.get("register_packets_per_wave") != 1 or reduction.get("simultaneous_rows_per_packet") != 1:
            continue
        waves = reduction.get("wave_lds_batches", ())
        merging = [index for index, wave in enumerate(waves)
                   if any(batch["transferred_words"] for phase in ("partial_read", "merged_store")
                          for batch in wave[phase])]
        if len(merging) != 1:
            continue
        for phase in ("partial_store", "result_read"):
            participants = [index for index, wave in enumerate(waves)
                            if any(batch["transferred_words"] for batch in wave[phase])]
            if len(participants) > 1:
                stages.setdefault(str(reduction["operation"]), {})[phase] = participants
    return stages


def add_row_stage_issue_constraints(graph, stages):
    """Couple admission within each barrier epoch while preserving each per-wave request.

    The common request runs concurrently with the original issue request.
    Using this resource is a conservative admission scenario for unverified
    overlap. Its rate is the existing per-wave reservation, not a measured
    cross-wave throughput. Each CTA and barrier epoch owns separate resources.
    """
    barriers = {}
    for task in graph["tasks"]:
        match = _BARRIER.fullmatch(task["label"])
        if match is None:
            continue
        row, operation, boundary = match.groups()
        phase = "partial_store" if boundary == "1" else "result_read"
        participants = stages.get(operation, {}).get(phase)
        if participants:
            barriers[task["id"]] = (row, operation, phase, set(participants), task["dependencies"])

    partial_epochs = defaultdict(list)
    for epoch, (_, _, phase, _, dependencies) in barriers.items():
        if phase == "partial_store":
            for dependency in dependencies:
                partial_epochs[dependency].append(epoch)

    resources = {resource["id"]: resource for resource in graph["resources"]}
    grouped = defaultdict(list)
    for task in graph["tasks"]:
        partial = _PARTIAL.fullmatch(task["label"])
        match = partial or _RESULT.fullmatch(task["label"])
        if match is None:
            continue
        row, wave = match.groups()
        phase = "partial_store" if partial else "result_read"
        operation = row.split(":reduce")[1]
        if int(wave) not in stages.get(operation, {}).get(phase, ()):
            continue
        epochs = partial_epochs[task["id"]] if partial else task["dependencies"]
        matching = [epoch for epoch in epochs
                    if epoch in barriers and barriers[epoch][:3] == (row, operation, phase)]
        reservation = [(issue, service) for service in task["services"]
                       if (issue := _ISSUE.fullmatch(service["resource"])) and valid_cost(service["duration_ns"])]
        if len(matching) != 1 or len(reservation) != 1:
            return False
        issue, service = reservation[0]
        if issue.group(2) != wave or service["resource"] not in resources:
            return False
        grouped[matching[0]].append((int(wave), issue.group(1), service, task))

    observed = {(operation, phase) for _, operation, phase, _, _ in barriers.values()}
    expected = {(operation, phase) for operation, phases in stages.items() for phase in phases}
    if observed != expected:
        return False
    for epoch, (_, _, _, participants, _) in barriers.items():
        requests = grouped[epoch]
        if {request[0] for request in requests} != participants or len({request[1] for request in requests}) != 1:
            return False

    for epoch, requests in grouped.items():
        # Barrier IDs distinguish multiple dynamic instances of one TTGIR op.
        name = f"cta-row-issue:{epoch}"
        template = requests[0][2]["resource"]
        graph["resources"].append(dict(resources[template], id=name))
        for _, _, service, task in requests:
            task["services"].append(dict(service, resource=name))
    return bool(grouped)
