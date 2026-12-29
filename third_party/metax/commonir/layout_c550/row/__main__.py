"""Select a C550 row layout from TTGIR. Omit the input to use the L2Norm example."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path

from . import generate, select

EXAMPLES = Path(__file__).with_name("examples")
LAUNCH = dict(shape=(4194304, 32), grid=131072)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ir", nargs="?", type=Path, help="Canonical TTGIR file")
    parser.add_argument("--shape", nargs="+", type=int, help="Full tensor shape")
    parser.add_argument("--grid", type=int, help="Number of CTAs")
    parser.add_argument("--out", type=Path, help="New directory for the selected TTGIR and candidate costs")
    args = parser.parse_args()
    if args.ir is None:
        if args.shape is not None or args.grid is not None:
            parser.error("provide a TTGIR file when overriding the launch")
        args.ir = EXAMPLES / "l2norm.ttgir"
        args.shape, args.grid = LAUNCH["shape"], LAUNCH["grid"]
    if not args.shape or args.grid is None:
        parser.error("provide both --shape and --grid")
    try:
        pool = generate(args.ir.read_bytes().decode("utf-8"), shape=tuple(args.shape), grid=args.grid)
        winner = select(pool)
        summary = dict(
            selected=asdict(winner.layout), cost_us=winner.cost_us, candidates=[
                dict(layout=asdict(c.layout), initial=c.initial, cost_us=c.cost_us, active=c.active) for c in pool
            ])
        text = json.dumps(summary, indent=2, allow_nan=False)
        if args.out:
            args.out.mkdir(parents=True, exist_ok=False)
            (args.out / "selection.json").write_text(text + "\n", encoding="utf-8")
            (args.out / "selected.ttgir").write_bytes(winner.ir.encode("utf-8"))
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(text)


if __name__ == "__main__":
    main()
