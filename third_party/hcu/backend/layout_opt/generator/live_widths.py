"""Run the registered width generator on current compiler IR in an isolated process."""
from argparse import ArgumentParser
from pathlib import Path
import signal
import subprocess
from time import monotonic
from types import SimpleNamespace

from .budgeted_search import digest, freeze_width, read, write
from . import memo_search
from . import mixed_layout
from . import prior
from . import verify_port_writeback
from .settings import (ONLINE_WIDTH_SECONDS, PREFIX_RANK_STATES, effective_wave_budget,
                       generation_timeout, generator_config)


class WidthDeadlineExceeded(Exception):
    pass


def _width_deadline(_signum, _frame):
    raise WidthDeadlineExceeded("online width generation exceeded its time budget")


def bound_visit_proof(evidence, material_sha, context_sha):
    if not context_sha:
        return None
    try:
        payload = read(evidence)
        if (payload.get("schema") == "hcu-frozen-generator-visits-v1" and payload.get("input_sha256") == material_sha
                and payload.get("execution_context_sha256") == context_sha):
            rows = payload["structured_control"]
            if isinstance(rows, list) and all(isinstance(row, dict) and "kind" in row and "region" in row for row in rows):
                return rows
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        pass
    return None


def generate(root, probe, widths, *, result="generated.json", wave_budget=(), visit_context_sha="", local_reduction=False):
    budget = effective_wave_budget(wave_budget=wave_budget)
    args = SimpleNamespace(data=root, output=root, probe=probe, online_checkpoint=True,
                           reuse_native_port_inventory=True, local_reduction=local_reduction,
                           **generator_config(wave_budget=wave_budget))
    if budget:
        args.rank_state_budget = PREFIX_RANK_STATES
        args.online_checkpoint = False
    args.solve_seconds = generation_timeout(args.solve_seconds)
    width_seconds = generation_timeout(ONLINE_WIDTH_SECONDS)
    rows, summaries = {}, {}
    for w in widths:
        path = Path(f"w{w}.ttgir")
        key = digest(root / path)
        width = dict(warps=w, early_sha256=key, early_path=str(path))
        proof = bound_visit_proof((root / path).with_suffix(".visits.json"), key, visit_context_sha)
        if proof is not None:
            width["structured_visits"] = proof
        seed = width | dict(proposal_role="t0", t0_sha256=key, depth=1)
        args.started = monotonic()
        if width_seconds is not None:
            previous_handler = signal.signal(signal.SIGALRM, _width_deadline)
        try:
            if width_seconds is not None:
                signal.setitimer(signal.ITIMER_REAL, width_seconds)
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
            if width_seconds is not None:
                signal.setitimer(signal.ITIMER_REAL, 0)
                signal.signal(signal.SIGALRM, previous_handler)
        report.update(generation_seconds=monotonic() - args.started, generation_budget_seconds=width_seconds,
                      rank_search_budget_seconds=args.solve_seconds,
                      rank_search_state_budget=getattr(args, "rank_state_budget", None), k=args.k, x=args.x)
        rows[w] = finalists
        summaries[w] = {k: report[k] for k in ("state", "reason", "raw_choices", "seed_choices", "dp_choices",
                                                "ranks_exact", "rank_search", "writeback_failures", "ranking_objective", "ordinary_visit_cost_vector",
                                                "generator_visit_proof", "structural_demand",
                                                "coherent_warm_seconds", "coherent_sparse_scoring", "coherent_joint_priority",
                                                "local_rank_search", "component_rank_search",
                                                "generation_seconds", "generation_budget_seconds",
                                                "rank_search_budget_seconds", "rank_search_state_budget",
                                                "k", "x") if k in report}
    write(root / result, dict(rows=rows, widths=summaries))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("probe", type=Path)
    parser.add_argument("widths", nargs="+", type=int)
    parser.add_argument("--result", default="generated.json")
    parser.add_argument("--wave-budget", type=int, nargs=2, metavar=("K", "X"), default=())
    parser.add_argument("--visit-context-sha", default="")
    parser.add_argument("--local-reduction", action="store_true")
    args = parser.parse_args()
    generate(args.root, args.probe, args.widths, result=args.result, wave_budget=args.wave_budget,
             visit_context_sha=args.visit_context_sha, local_reduction=args.local_reduction)


if __name__ == "__main__":
    main()
