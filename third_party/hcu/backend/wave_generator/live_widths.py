"""Run the registered width generator on current compiler IR in an isolated process."""
from argparse import ArgumentParser
from pathlib import Path
import signal
import subprocess
from time import monotonic
from types import SimpleNamespace

from budgeted_search import digest, freeze_width, read, write
import memo_search
import mixed_layout
import prior
import verify_port_writeback
from wave_policy import ONLINE_WIDTH_SECONDS, generator_config


class WidthDeadlineExceeded(Exception):
    pass


def _width_deadline(_signum, _frame):
    raise WidthDeadlineExceeded("online width generation exceeded its time budget")


def generate(root, probe, widths, *, result="generated.json", k=None, x=None):
    args = SimpleNamespace(data=root, output=root, probe=probe, online_checkpoint=True,
                           reuse_native_port_inventory=True, **generator_config(k=k, x=x))
    rows, summaries = {}, {}
    for w in widths:
        path = Path(f"w{w}.ttgir")
        key = digest(root / path)
        width = dict(warps=w, early_sha256=key, early_path=str(path))
        seed = width | dict(proposal_role="t0", t0_sha256=key, depth=1)
        args.started = monotonic()
        previous_handler = signal.signal(signal.SIGALRM, _width_deadline)
        try:
            signal.setitimer(signal.ITIMER_REAL, ONLINE_WIDTH_SECONDS)
            finalists, report = freeze_width(args, width, seed, mixed_layout, memo_search,
                                             prior, verify_port_writeback)
        except WidthDeadlineExceeded as exc:
            checkpoint = root / "static/live" / f"w{w}" / "CHECKPOINT.json"
            if checkpoint.is_file():
                saved = read(checkpoint)
                finalists = saved["finalists"]
                report = saved["summary"] | dict(state="partial", reason=str(exc))
            else:
                finalists, report = [seed], dict(state="timed-out", reason=str(exc))
        except (ValueError, RuntimeError, KeyError, OSError, ArithmeticError, subprocess.SubprocessError) as exc:
            finalists, report = [seed], dict(state="fallback", reason=str(exc))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
        report.update(generation_seconds=monotonic() - args.started, generation_budget_seconds=ONLINE_WIDTH_SECONDS)
        rows[w] = finalists
        summaries[w] = {k: report[k] for k in ("state", "reason", "raw_choices", "seed_choices", "dp_choices",
                                                "ranks_exact", "rank_search", "writeback_failures",
                                                "generation_seconds", "generation_budget_seconds") if k in report}
    write(root / result, dict(rows=rows, widths=summaries))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("widths", nargs="+", type=int)
    parser.add_argument("--result", default="generated.json")
    parser.add_argument("--k", type=int, help="priced layout seed budget per node")
    parser.add_argument("--x", type=int, help="candidate limit per warp count, excluding its ordinary layout")
    args = parser.parse_args()
    generate(args.root, args.probe, args.widths, result=args.result, k=args.k, x=args.x)
