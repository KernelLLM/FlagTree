"""Rank the fixed C550 KDA State layouts by estimated runtime."""
import argparse
import json

from . import LENGTHS, generate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--length", type=int, choices=LENGTHS, default=2048)
    args = parser.parse_args()
    print(json.dumps(generate(length=args.length), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
