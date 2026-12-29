"""Try to put a split reduction in one wave without changing its lanes or vector size."""
from math import prod
import os
import subprocess
from unittest.mock import patch

from .price_diversity import blocked
from .register_reduction import reduction_axes


def proposal(native):
    """One typed two-node change. Preserve register coverage, lanes, order, and all memory operations."""
    ops = native["ops"]
    if any(x["op"] == "tt.dot" or "atomic" in x["op"] for x in ops.values()):
        return {}
    ranked = []
    for node, axis in reduction_axes(native).items():
        op = ops[node]
        original = op["original"]
        shape = blocked(original)
        if not shape or len(shape[2]) != 2 or axis not in (0, 1) or shape[2][axis] <= 1:
            continue
        facts = op.get("unary_facts", {})
        old = facts.get(original, {})
        if old.get("reduction_wave_slots", 0) <= 1:
            continue
        inputs = [g for g in native["groups"] if any(u["op"] == node for u in g["uses"])]
        if len(inputs) != 1 or len(inputs[0]["uses"]) != 1:
            continue
        edge = inputs[0]
        src = edge["producer"]
        producer = ops.get(src, {})
        if (producer.get("op") != "math.absf" or producer.get("original") != original
                or producer["block"] != op["block"]):
            continue
        # Only move waves between axes. Additional rows must use actual,
        # distinct data. Do not shrink the participating set or change vectorization.
        for label in sorted(set(producer["legal"]).intersection(op["legal"])):
            new = facts.get(label, {})
            target = blocked(label)
            if (not target or target[:2] != shape[:2] or target[3] != shape[3] or len(target[2]) != 2
                    or target[2][axis] != 1 or prod(target[2]) != prod(shape[2])):
                continue
            unchanged = ("shape_elements", "element_type", "element_bits", "register_slots", "distinct_register_slots",
                         "distinct_lane_slots", "distinct_wave_slots", "reduction_axis_elements", "reduction_lane_slots")
            if (not all(k in new and new[k] == old.get(k) for k in unchanged)
                    or new.get("reduction_wave_slots") != 1 or new["distinct_wave_slots"] != prod(target[2])
                    or new.get("reduction_local_slots", 0) * new["reduction_lane_slots"]
                    != new["reduction_axis_elements"]):
                continue
            if edge["result"].get(label) != edge["uses"][0]["port"].get(label) or label not in edge["result"]:
                continue
            ranked.append((-old["reduction_wave_slots"], -old["shape_elements"], node, src, label))
    if not ranked:
        return {}
    _, _, node, src, label = min(ranked)
    return {node: label, src: label}


def append_candidate(finalists, args, seed, directory, source, catalogue, keep, model, mixed, verify,
                     write, env, readback):
    """Use a separate legal domain for one structural proposal. Do not change the price-ranked DP."""
    try:
        changes = proposal(catalogue)
        if not changes:
            return
        path = directory / "local-domains.json"
        widened = {node: sorted(set(keep[node]) | {label}) for node, label in changes.items()}
        write(path, keep | widened)
        settings = env | {"LAYOUT_BUDGET_DOMAINS": str(path)}
        target = directory.relative_to(args.output) / "wave-local"
        with patch.dict(os.environ, settings), patch.object(mixed, "native_readback", readback):
            written = mixed.materialize(args.output, target, source, model, dict(assignment=changes),
                                        args.probe, catalogue, verify)
        if written["early_sha256"] in {row["early_sha256"] for row in finalists}:
            return
        finalists.append(seed | dict(proposal_role="wave-local-reduction", depth=len(finalists) + 1,
                                      early_path=written["early_path"], early_sha256=written["early_sha256"],
                                      plan_path=written["plan_path"]))
    except (ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError, OSError,
            subprocess.SubprocessError):
        # A failed optional writeback never displaces or invalidates the original pool.
        return
