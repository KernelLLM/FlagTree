"""Reconstruct the fixed examples from one TTGIR body per task."""
import csv
import json
import math
from pathlib import Path
from statistics import mean

DATA = Path(__file__).with_name("data")
LAYOUTS = "ABCDEFGHI"
TASKS = ("COPY", "ADD1", "ROWSUM", "COLSUM", "SOFTMAX", "COLSOFTMAX", "RMSNORM", "COLRMSNORM")


def profiles():
    """One archived fit per excluded task. Only fitted values vary by fold."""
    result = json.loads((DATA / "folds.json").read_bytes())
    if set(result) != set(TASKS):
        raise ValueError("Expected one profile per held-out task")
    for task, profile in result.items():
        anchor = "ADD1_D" if task == "COPY" else "COPY_D"
        if profile["anchor"] != anchor:
            raise ValueError(f"Unexpected training anchor for {task}")
        profile.update(write=["shared_work", "shared_private"], path=["tree"])
    return result


def cases():
    """Yield task, layout, TTGIR, measured microseconds. Inference never calls this."""
    headers = json.loads((DATA / "layouts.json").read_bytes())
    if set(headers) != set(LAYOUTS) or len(set(headers.values())) != 9:
        raise ValueError("Expected nine distinct layouts")
    bodies = {}
    for task in TASKS:
        head, body = (DATA / f"{task}.ttgir").read_text(encoding="utf-8").split("\n", 1)
        if head != headers["C"]:
            raise ValueError(f"Unexpected layout in {task}")
        bodies[task] = body
    expected = {(task, layout) for task in TASKS for layout in LAYOUTS}
    with (DATA / "timings.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            task, layout = row["task"], row["layout"]
            key = task, layout
            if key not in expected:
                raise ValueError(f"Unexpected or duplicate case {key}")
            expected.remove(key)
            times = [float(row[column]) for column in ("b1_us", "b2_us")]
            if not all(math.isfinite(t) and t > 0 for t in times):
                raise ValueError(f"Invalid measurements for {key}")
            yield task, layout, headers[layout] + "\n" + bodies[task], mean(times)
    if expected:
        raise ValueError(f"Missing cases {sorted(expected)}")
