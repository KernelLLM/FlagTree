"""C550 time inference for the fixed 64x64, FP32, 1 GiB logical-traffic workload."""
from functools import lru_cache
import json
import math
from pathlib import Path

from . import graph
from .parser import PARSE_ERRORS, require


def dominates_store(nodes, private_ids):
    """Test domination on value paths only. Control edges do not carry values."""
    dominators = {}
    for op in nodes:
        parents = op["data"]
        common = set.intersection(*(dominators[p] for p in parents)) if parents else set()
        dominators[op["id"]] = common | {op["id"]}
    return bool(private_ids & dominators[nodes[-1]["id"]])


def _features(g):
    analysis = graph.analyse(g)
    nodes = g["ops"]
    require(sum(n["kind"] == "load" for n in nodes) == 1, "one input tile")
    private_ids = analysis["private_ids"]
    dominates = dominates_store(nodes, private_ids)
    tc = g["facts"]["threads_per_warp"][1]
    v = g["facts"]["size_per_thread"][1]
    d64 = analysis["dispersion"]
    early = bool(analysis["early"])
    return {
        "lane_gap": math.log2(8 / tc),
        "span_gap": math.log2(16 / (tc * v)),
        "shared_work": 2 * d64 * (early or dominates),
        "shared_private": 2 * d64 * bool(private_ids),
        "tree": analysis["tree_depth"] / 4,
        "early": early,
        "dominates": dominates,
        "private": bool(private_ids),
        "D64": d64,
    }


def extract(text):
    return _features(graph.build(text))


def components(x, profile):
    """One full input and one full output let us sum the stage byte fractions exactly."""
    w = profile["weights"]
    scale = profile["ref_us"]
    mapped = scale * math.exp(sum(w[k] * x[k] for k in ("lane_gap", "span_gap")))
    log_amp = sum(w[k] * x[k] for k in profile["write"])
    read = 0.5 * mapped
    write = read * math.exp(log_amp)
    path = scale * sum(w[k] * x[k] for k in profile["path"])
    total = read + write + path
    if not math.isfinite(total) or total <= 0:
        raise ArithmeticError("invalid time estimate")
    return dict(read_us=read, write_us=write, path_us=path, time_us=total)


@lru_cache(maxsize=1)
def _default():
    return json.loads(Path(__file__).with_name("profile.json").read_bytes())


def _analyze(ttgir):
    """Build once for both scoring and optional graph inspection."""
    if not isinstance(ttgir, str):
        return None
    try:
        g = graph.build(ttgir)
        x = _features(g)
    except PARSE_ERRORS:
        return None
    profile = _default()
    result = {"model": profile["version"], "features": x, **components(x, profile)}
    return result, g


def explain(ttgir):
    """Return fitted contributions in microseconds."""
    analysis = _analyze(ttgir)
    return analysis[0] if analysis is not None else None


def score(ttgir):
    """Predict microseconds on the fixed workload. Return None outside supported IR."""
    result = explain(ttgir)
    return result["time_us"] if result is not None else None
