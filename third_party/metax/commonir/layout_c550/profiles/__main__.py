"""Rank a fixed full-tile C550 attention or shared-memory layout pool."""
import argparse
import json

from . import attention, smem


def rank(name, first, second):
    if name == "smem":
        layouts = {item.tag: item for item in smem.LAYOUTS}
        seed, predict = smem.ORIGINAL.tag, smem.explain
    elif name == "attention":
        layouts = attention.LAYOUTS
        seed, predict = "v0", attention.explain
    else:
        raise ValueError("unknown profile")
    rows = [dict(tag=tag, time_us=predict(layout, first, second)["time_us"]) for tag, layout in layouts.items()]
    return sorted(rows, key=lambda r: (r["time_us"], r["tag"] != seed, r["tag"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="profile")
    att = commands.add_parser("attention", help="Dense non-causal attention")
    att.add_argument("--q", type=int, default=64)
    att.add_argument("--k", type=int, default=448)
    shared = commands.add_parser("smem", help="Recurrent block")
    shared.add_argument("--batch", type=int, choices=smem.BATCHES, default=78)
    shared.add_argument("--length", type=int, choices=(48, 96), default=96)
    args = parser.parse_args()
    try:
        if args.profile == "attention":
            result = rank("attention", args.q, args.k)
        elif args.profile == "smem":
            result = rank("smem", args.batch, args.length)
        else:
            result = {"attention": rank("attention", 64, 448), "smem": rank("smem", 78, 96)}
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
