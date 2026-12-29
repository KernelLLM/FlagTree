"""Offline replay of the 72 archived IRs or diagnosis of one supported TTGIR."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

from . import diagnose
from .cases import cases, profiles
from ..v2.model import components


def replay():
    records, reductions, layouts = [], [], {}
    folds = profiles()
    for task, layout, text, us in cases():
        key = f"{task}_{layout}"
        item = diagnose(text)
        if item is None:
            raise ValueError(f"Archived case not supported: {key}")
        x = item["features"]
        heldout = components(x, folds[task])["time_us"]
        frozen = item["time_us"]
        windows = item["windows64"]
        if layouts.setdefault(layout, windows) != windows:
            raise ValueError(f"Inconsistent window map: {key}")
        reductions.extend(dict(case=key, **r) for r in item["reductions"])
        records.append(
            dict(case=key, task=task, layout=layout, measured_us=us, frozen_us=frozen,
                 frozen_error_pct=100 * (frozen / us - 1), heldout_us=heldout,
                 heldout_error_pct=100 * (heldout / us - 1), read_us=item["read_us"], write_us=item["write_us"],
                 path_us=item["path_us"], D64=x["D64"], early=x["early"], dominates=x["dominates"],
                 reductions=len(item["reductions"])))
    if len(records) != 72 or len({r["case"] for r in records}) != 72 or len(layouts) != 9:
        raise ValueError("Expected the complete 8 x 9 archive")
    return records, reductions, layouts


def selection(rows, k):
    """Worst achievable retention at a tied cutoff, for evaluation only."""
    losses = []
    for task in sorted({r["task"] for r in rows}):
        group = [r for r in rows if r["task"] == task]
        threshold = sorted(r["heldout_us"] for r in group)[k - 1]
        required = [r["measured_us"] for r in group if r["heldout_us"] < threshold - 1e-9]
        ties = [r["measured_us"] for r in group if abs(r["heldout_us"] - threshold) <= 1e-9]
        kept = required + sorted(ties, reverse=True)[:k - len(required)]
        losses.append(100 * (min(kept) / min(r["measured_us"] for r in group) - 1))
    return dict(mean_regret_pct=mean(losses), max_regret_pct=max(losses))


def summary(rows):

    def metrics(name):
        errors = [r[name + "_us"] - r["measured_us"] for r in rows]
        ape = [abs(r[name + "_error_pct"]) for r in rows]
        return dict(mape_pct=mean(ape), mae_us=mean(map(abs, errors)), rmse_us=math.sqrt(mean(e * e for e in errors)),
                    max_ape_pct=max(ape), worst_case=rows[ape.index(max(ape))]["case"],
                    within_10pct=sum(e <= 10 for e in ape))

    return dict(cases=len(rows), task_holdout=metrics("heldout"), frozen_development=metrics("frozen"),
                new_blind_cases=0, heldout_top1=selection(rows, 1), heldout_top4_set=selection(rows, 4))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ir", type=Path, help="inspect one IR without reading the archive")
    parser.add_argument("--out", type=Path, help="create a new report directory")
    args = parser.parse_args()
    if args.ir:
        try:
            result = diagnose(args.ir.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        if result is None:
            parser.error("unsupported TTGIR under the fixed C550 v2.0 profile")
    else:
        rows, reductions, windows = replay()
        result = summary(rows)
    if args.out:
        if args.out.exists():
            parser.error("choose a new directory to avoid overwriting prior reports")
        args.out.mkdir(parents=True)
        report = "diagnostics.json" if args.ir else "summary.json"
        (args.out / report).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        if not args.ir:
            for filename, data in (("predictions.csv", rows), ("reductions.csv", reductions)):
                with (args.out / filename).open("w", newline="", encoding="utf-8") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(data[0]))
                    writer.writeheader()
                    writer.writerows(data)
            (args.out / "windows64.json").write_text(json.dumps(windows) + "\n", encoding="utf-8")
        if args.ir:
            print(args.out / report)
            return
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
