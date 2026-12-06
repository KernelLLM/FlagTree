"""Run the registered width generator on current compiler IR in an isolated process."""
from argparse import ArgumentParser
from pathlib import Path
import subprocess
from time import monotonic
from types import SimpleNamespace

from budgeted_search import digest, freeze_width, write
import memo_search
import mixed_layout
import prior
import verify_port_writeback
from wave_policy import GENERATOR


def generate(root, probe, widths):
    args = SimpleNamespace(data=root, output=root, probe=probe, **GENERATOR)
    rows, summaries = {}, {}
    for w in widths:
        path = Path(f"w{w}.ttgir")
        key = digest(root / path)
        width = dict(warps=w, early_sha256=key, early_path=str(path))
        seed = width | dict(proposal_role="t0", t0_sha256=key, depth=1)
        args.started = monotonic()
        try:
            finalists, report = freeze_width(args, width, seed, mixed_layout, memo_search,
                                             prior, verify_port_writeback)
        except (ValueError, RuntimeError, KeyError, OSError, ArithmeticError, subprocess.SubprocessError) as exc:
            finalists, report = [seed], dict(state="fallback", reason=str(exc))
        rows[w] = finalists
        summaries[w] = {k: report[k] for k in ("state", "reason", "raw_choices", "seed_choices", "dp_choices",
                                                "ranks_exact", "rank_search", "writeback_failures") if k in report}
    write(root / "generated.json", dict(rows=rows, widths=summaries))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("widths", nargs="+", type=int)
    args = parser.parse_args()
    generate(args.root, args.probe, args.widths)
