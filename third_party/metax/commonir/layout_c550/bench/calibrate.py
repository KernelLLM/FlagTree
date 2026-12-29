"""Refit the five v2.0 coefficients and check the archived profiles in memory.

Run from the source directory with python -B -m layout_c550.bench.calibrate.
NumPy is required only for this optional calibration check.
"""

import numpy as np

from ..v2.model import _default, extract
from .cases import cases, profiles

FEATURES = ("lane_gap", "span_gap", "shared_work", "shared_private", "tree")
RIDGE = 0.01


def _model(x, w):
    """Return log(time / reference) and its Jacobian with respect to w."""
    mapping, sharing, tree = x[:, :2], x[:, 2:4], x[:, 4]
    read = 0.5 * np.exp(mapping @ w[:2])
    write = read * np.exp(sharing @ w[2:4])
    memory = read + write
    total = memory + tree * w[4]
    jac = np.column_stack((mapping * memory[:, None], sharing * write[:, None], tree))
    return np.log(total), jac / total[:, None]


def _solve(x, target, initial):
    """Damped Gauss-Newton with nonnegative coefficients and backtracking."""

    def objective(w):
        predicted, jac = _model(x, w)
        residual = predicted - target
        loss = residual @ residual + RIDGE * (w @ w)
        grad = jac.T @ residual + RIDGE * w
        hessian = jac.T @ jac + RIDGE * np.eye(w.size)
        return loss, grad, hessian

    w = initial.copy()
    damping = 0.01
    for _ in range(250):
        loss, grad, hessian = objective(w)
        if np.max(np.abs(w - np.maximum(0, w - grad))) < 1e-7:
            break

        # Hold coefficients at zero if the step would leave the feasible set.
        locked = (w <= 0) & (grad >= 0)
        while True:
            free = ~locked
            step = np.zeros_like(w)
            sub = hessian[free][:, free]
            step[free] = np.linalg.solve(sub + damping * np.diag(np.diag(sub)), -grad[free])
            blocked = (w <= 0) & (step < 0)
            if not blocked.any():
                break
            locked |= blocked
        for j in range(30):
            candidate = np.maximum(0, w + step * 0.5**j)
            slope = grad @ (candidate - w)
            if slope < 0 and objective(candidate)[0] <= loss + 1e-4 * slope:
                w = candidate
                damping = max(1e-10, damping * 0.5)
                break
        else:
            damping *= 10
            if damping > 1e9:
                break
    loss, grad, _ = objective(w)
    return loss, w, np.max(np.abs(w - np.maximum(0, w - grad)))


def _fit(x, target):
    starts = [np.zeros(5), np.array([0.25, 0.1, 0.5, 0.5, 0.01])]
    starts.extend(np.random.default_rng(137).uniform(0, 1.5, size=(6, 5)))
    fits = (_solve(x, target, initial) for initial in starts)
    _, w, gradient = min(fits, key=lambda fit: fit[0])
    if not np.isfinite(gradient) or gradient > 1e-5:
        raise ArithmeticError(f"Fit did not converge (projected gradient {gradient:g})")
    return w


def main():
    rows = {}
    for task, layout, text, measured in cases():
        if (task, layout) in rows:
            raise ValueError(f"Duplicate case {task}_{layout}")
        features = extract(text)
        rows[task, layout] = ([features[k] for k in FEATURES], measured)
    archived = profiles()
    if len(archived) != 8 or set(rows) != {(t, l) for t in archived for l in "ABCDEFGHI"}:
        raise ValueError("Expected eight tasks with nine layouts each")

    x = np.array([v[0] for v in rows.values()], dtype=float)
    measured = np.array([v[1] for v in rows.values()], dtype=float)
    heldout = np.empty_like(measured)
    for omit in (None, *archived):
        train = np.array([task != omit for task, _ in rows])
        # The scale must also come from training data when COPY is held out.
        anchor = "ADD1" if omit == "COPY" else "COPY"
        reference = rows[anchor, "D"][1]
        weights = _fit(x[train], np.log(measured[train] / reference))

        expected = _default() if omit is None else archived[omit]
        if expected["anchor"] != anchor + "_D" or expected["ref_us"] != reference:
            raise ValueError(f"Reference mismatch for {omit or 'full fit'}")
        baseline = np.array([expected["weights"][k] for k in FEATURES])
        # Allow small differences in the optimizer across BLAS implementations.
        np.testing.assert_allclose(weights, baseline, rtol=0, atol=1e-6, equal_nan=False)
        print(f"{omit or 'full fit':12s}  max coefficient difference {max(abs(weights - baseline)):.3g}")
        if omit is not None:
            heldout[~train] = reference * np.exp(_model(x[~train], weights)[0])

    error = heldout - measured
    ape = 100 * np.abs(error) / measured
    metrics = [ape.mean(), np.abs(error).mean(), np.sqrt(np.mean(error**2)), ape.max()]
    np.testing.assert_allclose(metrics, [4.083711, 94.386172, 303.269635, 22.631652], rtol=1e-5, atol=1e-5)
    print("Task holdout (72 cases): MAPE %.3f%%, MAE %.2f us, RMSE %.2f us, max APE %.2f%%" % tuple(metrics))


if __name__ == "__main__":
    main()
