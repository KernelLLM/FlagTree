"""Print a read-only summary of an archived HCU layout decision."""

import argparse
import gzip
import json
from pathlib import Path
import zlib

from .diagnostics.summary import decision_summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path, help="Triton metadata, a search report or a replay receipt (JSON or gzip)")
    path = parser.parse_args(argv).report
    try:
        data = path.read_bytes()
        document = json.loads(gzip.decompress(data) if data.startswith(b"\x1f\x8b") else data)
        if not isinstance(document, dict):
            raise ValueError("expected a JSON object with Triton metadata or a layout search report")
        report = document.get("layout_analytic_search", document.get("report", document))
        if report is None:
            raise ValueError("no layout_analytic_search record found")
        output = json.dumps(decision_summary(report), indent=2, allow_nan=False)
    except (OSError, EOFError, zlib.error, ValueError, TypeError) as error:
        parser.error(f"{path}: {error}")
    print(output)


if __name__ == "__main__":
    main()
