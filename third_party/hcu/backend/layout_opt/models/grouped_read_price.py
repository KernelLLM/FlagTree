"""Opt-in grouped BF16 read ordering based on independently calibrated prices."""

from collections.abc import Mapping
import json

from .memory.grouped_read_geometry import describe, physical_digest
from ..calibration.grouped_read_price_data import INDEPENDENT_PRICE


POLICY = "grouped_bf16_typical_time_v1"


def eligible_context(execution_context):
    """Screen static launch bindings before asking the native ownership reader."""
    try:
        binding = json.loads(execution_context) if isinstance(execution_context, str) else execution_context
        if not isinstance(binding, Mapping) or binding.get("schema") != "hcu-layout-execution-context-v1":
            return None, "missing static launch binding"
        grid = binding["grid"]
        args = {item["index"]: item for item in binding["arguments"]}
        io = [args[index]["tensor"] for index in (0, 1, 2)]
        rows, cols = io[0]["shape"]
        span = INDEPENDENT_PRICE["ctas_per_group"]
        lo, hi = INDEPENDENT_PRICE["grid_anchors"]
        if any(item["shape"] != [rows, cols] or item["element_bytes"] != 2 for item in io):
            return None, "unpriced shape or type"
        if [item["strides"] for item in io] != [[cols, 1], [1, 0], [cols, 1]]:
            return None, "unpriced access strides"
        if cols != INDEPENDENT_PRICE["group_elements"] or grid != [rows * span, 1, 1]:
            return None, "unpriced group or CTA geometry"
        if not lo <= grid[0] <= hi:
            return None, "outside independent grid interval"
    except (KeyError, IndexError, TypeError, ValueError):
        return None, "missing static launch binding"
    return grid[0], "eligible static launch binding"


def accepts_context(execution_context):
    return eligible_context(execution_context)[0] is not None


def price_region(key_digest, active_ctas):
    row = INDEPENDENT_PRICE["prices"].get(key_digest)
    if not row:
        return None
    lo, hi = INDEPENDENT_PRICE["grid_anchors"]
    weight = (active_ctas - lo) / (hi - lo)
    return {alias: left + (right - left) * weight for alias, (left, right) in row.items()}


def rank_priced(priced, current, alias=None):
    """Require a 10% improvement over the ordinary choice in each possible alias state."""
    aliases = ("distinct", "inplace") if alias is None else (alias,)
    if any(state not in ("distinct", "inplace") for state in aliases):
        raise ValueError("unknown explicit alias class")
    sizes = {point["identity"]: point for point in priced}
    baseline = sizes.get(current)
    if baseline is None:
        return None, {"model": {"policy": POLICY}, "reason": "unpriced ordinary choice", "candidates": list(sizes.values())}
    for point in sizes.values():
        ratios = {state: baseline["predicted_ns"][state] / point["predicted_ns"][state] for state in aliases}
        point["speedup"] = min(ratios.values())
        point["conditioned_speedups"] = ratios

    def rank(point):
        trial = point["identity"][1]
        return (-point["speedup"], point["identity"] != current,
                trial if isinstance(trial, int) else float("inf"), point["key"])

    top = min(sizes.values(), key=rank)
    selected = top["identity"] if top["speedup"] > 1.10 else None
    return selected, dict(model={"policy": POLICY},
                          reason="qualified grouped read price" if selected is not None else "ordinary choice",
                          alias=alias, candidates=list(sizes.values()), selected=selected,
                          default=current, default_predicted_ns=baseline["predicted_ns"],
                          selected_weakest_speedup=top["speedup"] if selected is not None else 1.0)


def quote_candidates(normal_by_candidate, execution_context):
    """Return matched measured-region prices before any comparison."""
    active, reason = eligible_context(execution_context)
    if active is None:
        return {"model": {"policy": POLICY}, "reason": reason, "candidates": []}
    if not isinstance(execution_context, str):
        execution_context = json.dumps(execution_context, separators=(",", ":"))
    priced = []
    unpriced = []
    for identity, module in normal_by_candidate:
        try:
            text = module.str_nodebug()
            if "arith.addf" not in text or text.count("ttg.convert_layout") != 2:
                unpriced.append(identity)
                continue
            key = physical_digest(describe(module, execution_context, INDEPENDENT_PRICE["ctas_per_group"]))
        except (KeyError, RuntimeError, StopIteration, TypeError, ValueError):
            unpriced.append(identity)
            continue
        price = price_region(key, active)
        if price is None:
            unpriced.append(identity)
        else:
            priced.append(dict(identity=identity, key=key, predicted_ns=price))
    return dict(grid=active, unpriced=unpriced, calibration=INDEPENDENT_PRICE["training_sha256"],
                candidates=priced)


def choose_grouped_read_price(normal_by_candidate, default, execution_context, alias=None):
    """Evaluate ``[(identity, ordinary_ir_module)]`` and return ``(winner, receipt)``.

    The caller supplies a proved alias class only when the allocation relation
    is part of the launch contract. Rank in the two calibrated scenarios by
    default. The only emitted candidate identity is already present in the pool.
    """
    quotes = quote_candidates(normal_by_candidate, execution_context)
    if "reason" in quotes:
        return None, quotes
    result, receipt = rank_priced(quotes["candidates"], default, alias)
    receipt.update(grid=quotes["grid"], unpriced=quotes["unpriced"], calibration=quotes["calibration"])
    return result, receipt
