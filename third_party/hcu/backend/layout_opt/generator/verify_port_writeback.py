"""Compare each planned normalized use-def port with a fresh native readback."""

import argparse
from collections import Counter
from pathlib import Path

from .propagate_ports import FIXED, digest, local_minima, read, write


def operations(native):
    return sorted(native["ops"])


def port_rows(native, assignment):
    ids = {node: f"op{i}" for i, node in enumerate(operations(native))}
    rows = {}
    for group in native["groups"]:
        producer = group["producer"]
        value = ids.get(producer, producer) + ":" + group["value"].split(":")[1]
        source, = (typ for label, typ in group["result"].items() if label == assignment.get(producer, FIXED))
        for use in group["uses"]:
            consumer = use["op"]
            operand = (ids[consumer], use["ordinal"])
            target = use["port"][assignment.get(consumer, FIXED)]
            assert operand not in rows
            rows[operand] = (group["block"], value, native["types"][source], native["types"][target])
    return rows


def original(native):
    return {node: item["original"] for node, item in native["ops"].items() if item["legal"]}


def provenance(native, evidence, plan):
    minima = local_minima(native)
    groups = {(group["value"], group["block"]): group for group in native["groups"]}
    reverse, normalized = 0, 0
    for endpoint, record in evidence["selected_paths"].items():
        node, layout = record["seed"], record["layout"]
        assert record["basis"] == "native-unary-minimum"
        assert layout in minima[node]
        directions = set()
        for edge in record["path"]:
            group = groups[edge["value"], edge["block"]]
            assert group["producer"] == edge["producer"]
            use, = (use for use in group["uses"] if use["op"] == edge["consumer"]
                    and use["ordinal"] == edge["operand"])
            assert use["through"] == edge["through"]
            assert (group["result"][edge["producer_layout"]] == edge["port_type"]
                    == use["port"][edge["consumer_layout"]])
            producer = (edge["producer"], edge["producer_layout"])
            consumer = (edge["consumer"], edge["consumer_layout"])
            direction = edge["direction"]
            directions.add(direction)
            src, dst = (producer, consumer) if direction == "producer-to-consumer" else (consumer, producer)
            assert src == (node, layout)
            node, layout = dst
            normalized += bool(use["through"])
        assert (node, layout) == (endpoint, plan[endpoint])
        reverse += "consumer-to-producer" in directions
    assert set(evidence["selected_paths"]) == set(plan)
    return dict(paths=len(plan), paths_with_backward=reverse, chosen_steps_across_explicit_conversions=normalized)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("provenance", type=Path)
    parser.add_argument("before_early", type=Path)
    parser.add_argument("after_early", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    before, after, plan, evidence = map(read, (args.before, args.after, args.plan, args.provenance))
    expected = original(before) | plan
    actual = original(after)
    pairs = list(zip(operations(before), operations(after), strict=True))
    for left, right in pairs:
        old, new = before["ops"][left], after["ops"][right]
        assert (old["op"], old["location"], old["block"]) == (new["op"], new["location"], new["block"])
        assert expected.get(left) == actual.get(right), (left, right, expected.get(left), actual.get(right))
    expected_ports, actual_ports = port_rows(before, expected), port_rows(after, actual)
    assert expected_ports == actual_ports
    receipt = dict(semantic_operations=len(pairs), normalized_ports=len(actual_ports),
                   explicit_before=len(before["explicit"]), explicit_after=len(after["explicit"]),
                   changed_operations=Counter(before["ops"][node]["op"] for node in plan),
                   verified_provenance=provenance(before, evidence, plan),
                   before_early_sha256=digest(args.before_early), after_early_sha256=digest(args.after_early))
    write(args.output, receipt)


if __name__ == "__main__":
    main()
