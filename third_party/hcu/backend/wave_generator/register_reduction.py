"""Explore a full register-local reduction when the baseline communicates across lanes."""
import re

if __package__:
    from .price_diversity import blocked
else:
    from price_diversity import blocked


def _axis(result_type):
    found = re.search(r"#ttg\.slice<\{dim = (\d+), parent =", result_type)
    return int(found[1]) if found else None


def reduction_axes(native):
    axes = {}
    for group in native["groups"]:
        producer = group["producer"]
        # A block argument can supply a port group without defining an operation.
        op = native["ops"].get(producer)
        if op is None or op["op"] != "tt.reduce" or not op["legal"]:
            continue
        result = group["result"][op["original"]]
        axis = _axis(native["types"][result])
        if axis is not None:
            axes[producer] = axis
    return axes


def explicit_full_local(op, axis, label):
    if axis is None:
        return False
    geometry = blocked(label)
    if not geometry or len(geometry[0]) <= axis:
        return False
    facts = op.get("unary_facts", {})
    original = facts.get(op["original"], {})
    if max(original.get("reduction_lane_slots", 0), original.get("reduction_wave_slots", 0)) <= 1:
        return False
    candidate = facts.get(label, {})
    extent = candidate.get("reduction_axis_elements", 0)
    return (extent > 1 and candidate.get("reduction_local_slots") == extent
            and candidate.get("reduction_lane_slots") == candidate.get("reduction_wave_slots") == 1
            and geometry[0][axis] == extent)


def preserve_seed(op, axis, ranked, seeds, prices):
    if len(seeds) < 2:
        return seeds
    viable = [label for label in ranked if explicit_full_local(op, axis, label)]
    if not viable or any(label in seeds for label in viable):
        return seeds
    best = viable[0]
    if prices[best] != prices[ranked[0]]:
        return seeds
    return [*seeds[:-1], best]


def representative(model, coherent):
    axes = reduction_axes(model.native)
    if not axes:
        return None
    options = []
    for row in coherent:
        assignment = row["assignment"]
        count = sum(explicit_full_local(model.native["ops"][node], axis, assignment[node])
                    for node, axis in axes.items())
        if count:
            edits = tuple(sorted((node, label) for node, label in assignment.items() if model.ordinary[node] != label))
            options.append(((-count, row["score"], len(edits), edits), row))
    return min(options, key=lambda item: item[0])[1] if options else None
