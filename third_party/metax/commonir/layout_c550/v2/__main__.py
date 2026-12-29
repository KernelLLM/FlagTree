"""python -B -m layout_c550.v2 file.ttgir [--explain]"""
import argparse
import json
from pathlib import Path

from . import explain


def main():
    parser = argparse.ArgumentParser(description="C550 v2.0, fixed 64x64 FP32 tiles, grid 32768, 128 B aligned.")
    parser.add_argument("file", type=Path, help="one TTGIR module")
    parser.add_argument("--explain", action="store_true", help="show contributions in microseconds")
    args = parser.parse_args()
    try:
        result = explain(args.file.read_text(encoding="utf-8-sig"))
    except (OSError, UnicodeError) as exc:
        parser.error(str(exc))
    if result is None:
        parser.error("unsupported TTGIR under the fixed C550 profile")
    print(json.dumps(result, indent=2) if args.explain else result["time_us"])


if __name__ == "__main__":
    main()
