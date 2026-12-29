"""Offline input-contract checks for frozen LayoutOpt launch captures.

Only report recognised accesses. No match is unknown, not a safety proof.
Usage: python layout_opt_input_audit.py /path/to/inputs/*.cap
An overrun is a reason to quarantine timing, never to change a layout.
"""

import argparse
import gzip
import json
from pathlib import Path
import re


_SYMBOL = r"%[\w.$-]+"


def audit(text, bindings):
    """Find contiguous masked reads with a static, unit-stride affine range."""
    ops, args, loops = {}, {}, {}
    for line in text.splitlines():
        if "tt.func " in line:
            formals = re.findall("(" + _SYMBOL + r"):\s*(!tt.ptr<[^>]+>|[^\s,)]+)", line)
            if args or len(formals) != len(bindings):
                return []
            args = dict(zip((v for v, _ in formals), bindings))
        loop = re.search(r"scf.for (" + _SYMBOL + ") = (" + _SYMBOL + ") to (" + _SYMBOL
                         + ") step (" + _SYMBOL + ")", line)
        if loop:
            loops[loop[1]] = loop.groups()[1:]
        match = re.match(r"\s*(" + _SYMBOL + ") = ([a-z_.]+) (.*)", line)
        if match:
            name, op, rhs = match.groups()
            if name in ops:
                # Textual SSA names can repeat in sibling blocks. Never
                # resolve a dependency through an ambiguous definition.
                ops[name] = "ambiguous", (), ""
                continue
            ops[name] = op, re.findall(_SYMBOL, rhs.split(" : ")[0]), rhs

    def integer(value):
        op, _, rhs = ops[value]
        match = re.match(r"(?:dense<)?(-?\d+)(?:>| )", rhs)
        if op != "arith.constant" or not match:
            raise ValueError
        return int(match[1])

    def interval(value):
        op, operands, rhs = ops[value]
        if op == "tt.make_range":
            lo = re.search("start = (-?[0-9]+)", rhs)
            hi = re.search("end = (-?[0-9]+)", rhs)
            if not lo or not hi or int(hi[1]) <= int(lo[1]):
                raise ValueError
            return int(lo[1]), int(hi[1])
        if op != "arith.addi":
            raise ValueError
        a, b = operands
        if ops[b][0] == "tt.splat":
            a, b = b, a
        if ops[a][0] != "tt.splat" or ops[b][0] != "tt.make_range":
            raise ValueError
        mul = ops[ops[a][1][0]]
        if mul[0] != "arith.muli":
            raise ValueError
        v, c = mul[1]
        if c in loops:
            c, v = v, c
        start, stop, step = map(integer, loops[v])
        lo, hi = interval(b)
        scale = integer(c)
        if step != 1 or not 0 <= start < stop or scale != hi - lo:
            raise ValueError
        return lo + start * scale, lo + stop * scale

    results = []
    for op, uses, _ in ops.values():
        if op != "tt.load" or len(uses) < 2:
            continue
        try:
            add, mask = ops[uses[0]], ops[uses[1]]
            if add[0] != "tt.addptr" or mask[0] != "arith.cmpi" or not mask[2].startswith("slt, "):
                continue
            ptr, offset = add[1]
            if ops[ptr][0] != "tt.splat" or mask[1][0] != offset:
                continue
            root, = ops[ptr][1]
            arg = args[root]
            if not isinstance(arg, dict) or len(arg["shape"]) != 1 or arg["stride"] != [1]:
                continue
            lo, stop = interval(offset)
            hi = min(stop, integer(mask[1][1]))
            if not 0 <= lo < hi <= stop < 2 ** 31:
                continue
            results.append(dict(argument=list(args).index(root), extent=arg["shape"][0],
                                first=lo, end=hi, invalid=hi > arg["shape"][0]))
        except (TypeError, ValueError, KeyError, IndexError):
            continue
    return results


def check_capture(path):
    with gzip.open(path) as stream:
        capture = json.load(stream)
    for index, kernel in enumerate(capture["kernels"]):
        launch = kernel["binding"]["launch"]
        args = [v for kind, v in zip(launch["signature"].values(), launch["binding"], strict=True)
                if kind != "constexpr"]
        hits = audit(kernel["ttir"], args)
        yield dict(case=capture["j"], slot=index, accesses=hits, quarantine=any(h["invalid"] for h in hits))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("captures", type=Path, nargs="+")
    invalid = False
    for path in parser.parse_args().captures:
        for result in check_capture(path):
            print(json.dumps(result, sort_keys=True))
            invalid |= result["quarantine"]
    raise SystemExit(int(invalid))
