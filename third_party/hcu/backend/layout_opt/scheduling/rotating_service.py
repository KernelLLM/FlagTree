"""Paired rotating-feed service estimate, conditional on independent ready waves."""
import json
from math import isfinite, prod

from ..analysis.rotating_feed import rotating_feed
from ..calibration.physical_tariffs import matrix_tariffs
from ..core.identity import digest
from .exposed_wait import exposed_wait


def _hash(record):
    return digest(json.dumps(record, sort_keys=True, allow_nan=False))


def _price(arm, feed, rates, endpoint):
    parts, lanes = rates["parts"], rates["lanes"]
    loop = feed["loop"]
    width = arm["width"]
    program = arm["program"]
    if (len(program) != feed["depth"] + 1 or program[0][0] != loop
            or any(row[1:] != program[0][1:] for row in program)
            or width % parts or program[0][-1] % width):
        raise ValueError("unmatched-feed-program")
    matrix = program[0][-1] / parts * rates["mmac"][endpoint]

    def demand(work):
        return dict(lds=(work[8] + work[10]) / rates["shared_bandwidth"],
                    issue=work[1] * rates["global_batch_interval"] / parts,
                    valu=work[3] * lanes / rates["local_compute_rate"],
                    link=work[0] * rates["units"] / rates["global_bandwidth"])

    row = arm["regions"][loop]
    stage = demand(row)
    other = demand([a - b for a, b in zip(arm["totals"], row, strict=True)])
    # The memory and instruction streams share a wave's issue order.
    # Only another ready wave on the same partition may cover this work.
    # Never scale CU throughput with wave count. Count bytes including
    # replicated reads, and charge entry/drain outside the steady window.
    core = stage["issue"] + stage["valu"] + matrix
    lds = stage["lds"]
    exposed = exposed_wait(core, lds, width, parts)
    period = max(core, lds + exposed, stage["link"])
    boundary = other["lds"] + other["issue"] + other["valu"] + feed["depth"] * matrix
    total = max(boundary, other["link"]) + feed["visits"] * period
    return dict(loop=stage, other=other, core=core, mmac=matrix, period=period,
                hidden=core - exposed, boundary=boundary, service_ns=total)


def _evaluate(a, b, feed, rates, grid):
    if (not all(type(v) in (int, float) and isfinite(v) and v > 0
                for v in [*rates["mmac"], *(v for k, v in rates.items() if k != "mmac")])
            or not a["shared"] or a["shared"] != b["shared"] or grid < rates["units"]
            or a["peak"] != b["peak"] or a["peak"] != 1 or a["resident"] != b["resident"]
            or not rates["parts"] == a["width"] < b["width"] or b["width"] != 2 * rates["parts"]
            or not a["program"] or a["program"] != b["program"] or feed["depth"] < 2
            or feed["visits"] < feed["depth"] or a["regions"].keys() != b["regions"].keys()):
        raise ValueError("unpaired-pipeline-supply")
    for k, x in a["regions"].items():
        y = b["regions"][k]
        if (any(x[4:7] + y[4:7]) or x[0] - x[2] != y[0] - y[2] or x[9:] != y[9:]
                or (k == feed["loop"] and (not all(x[i] for i in (0, 1, 7, 8, 9, 10))
                                           or x[:3] != y[:3]))):
            raise ValueError("unpaired-pipeline-work")
    scenarios = []
    for endpoint in (0, 1):
        old, new = [_price(x, feed, rates, endpoint) for x in (a, b)]
        gain = old["service_ns"] / new["service_ns"]
        scenarios.append(dict(reference=old, candidate=new, ratio=gain))
    return dict(policy="rotating-normal-service-v1", grid=grid, feed=feed, rates=rates,
                binding=_hash([a, b]), scenarios=scenarios, whole_kernel_time=False,
                minimum=min(row["ratio"] for row in scenarios))


def quote(a, b, left, right, native, context, profile, grid):
    if not a["program"] or min(len(a["program"]), len(b["program"])) < 3:
        raise ValueError("missing-pipeline-drain")
    feed = rotating_feed(left, native, context)
    if feed != rotating_feed(right, native, context):
        raise ValueError("different-pipeline-provenance")
    rates = {k: profile["parameters"][k] for k in
             ("global_batch_interval", "global_bandwidth", "local_compute_rate", "shared_bandwidth")}
    rates.update(parts=profile["partitions"], lanes=profile["caps"]["wave_size"],
                 units=profile["caps"]["compute_units"], mmac=list(matrix_tariffs(profile)[a["program"][0][1]][:2]))
    return _evaluate(a, b, feed, rates, prod(grid))


def verify(width, item, baseline):
    try:
        a = width["reference"]
        candidate, = [x for x in width["candidates"] if x["num_warps"] == item["num_warps"]]
        b, proof = candidate["inventory"], candidate["pipeline_service"]
        return (item["trial"] == candidate["trial"] == 0 and candidate["admitted"]
                and a["width"] == baseline["num_warps"] and b["width"] == item["num_warps"]
                and a["normal_sha256"] == item["baseline_normal_sha256"]
                and b["normal_sha256"] == item["normal_projection_sha256"]
                and a["normal_with_abi_sha256"] == item["width_reference_abi"]
                and b["normal_with_abi_sha256"] == item["width_candidate_abi"]
                and candidate["materialized_input_sha256"] == item["materialized_input_sha256"]
                and candidate["widening_review"]["raw_safe"]
                and proof["minimum"] == candidate["pressure_ratio"] == item["pressure_ratio"] > 1
                and item["pipeline_service_sha256"] == _hash(proof)
                and proof == _evaluate(a, b, proof["feed"], proof["rates"], proof["grid"]))
    except (TypeError, ValueError, ArithmeticError, KeyError, IndexError):
        return False
