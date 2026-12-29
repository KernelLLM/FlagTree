"""Publish the receipt and optional observations while private IR is still accessible."""

import json
import os
from pathlib import Path

from .context import SearchContext


def publish_report(metadata, report, options, dump):
    """Keep the in-memory decision available even if a V1 diagnostic path is unusable."""
    release = getattr(options, "layout_analytic_release", "")
    if release:
        report["layout_opt_release"] = release
    metadata["layout_analytic_search"] = report
    if not dump:
        return
    payload = json.dumps(report, sort_keys=True, indent=2, allow_nan=False) + "\n"
    try:
        path = Path(dump)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
    except OSError as error:
        if not release:
            raise
        report["diagnostic_error"] = dict(stage="dump", kind=type(error).__name__, errno=error.errno)


def bind_report(run: SearchContext, *, unified, rank_only, preflight, dump, late_service_directory, isolated):
    """Capture the single-use sidecar destination and defer all observations until publication."""
    from triton._C.libtriton import ir, hcu, passes
    from triton.backends.compiler import GPUTarget

    report, metadata, options = run.report, run.metadata, run.options
    root, ttir_file, temporary = run.root, run.ttir_file, str(run.ttir_file.parent)
    parse_module, frozen_normal = run.parse_module, run.frozen_normal
    backend_cls, grid, fixed_sha = run.backend_cls, run.grid, run.fixed_sha
    load_cost_input = run.load_cost_input

    def persist():
        nonlocal late_service_directory
        if (unified and not rank_only and report.get("deployment_action")
                and report.get("layout_opt_policy") and report.get("unified_rows")):
            from .diagnostics.decision_trace import decision_trace
            report["unified_decision_trace"] = decision_trace(report)
        if (unified and not rank_only and not preflight and report.get("deployment_action")
                and os.environ.get("FLAGTREE_WAVE_EVIDENCE") == "shadow" and "wave_shadow" not in report):
            # The chooser has returned. Use private IR for extra observations.
            try:
                from .models.matrix.cost import measure_normal_shared_bytes
                from .diagnostics.shadow import observe

                def read_normal(row):
                    w, t = row["num_warps"], row["trial"]
                    normal = frozen_normal(w, t, {}, compiler_default=t == 0)
                    if normal is None:
                        return None
                    path = Path(temporary) / "shadow-normal.ttgir"
                    path.write_text(str(normal))
                    return parse_module(path, isolated=isolated)

                def measure(normal):
                    if getattr(backend_cls, "instrumentation", None):
                        return None
                    return measure_normal_shared_bytes(normal, options.arch, ir, hcu, passes)

                report["wave_shadow"] = observe(
                    report, parse_module(ttir_file), options, grid, hcu, fixed_sha, load_cost_input,
                    read_normal if frozen_normal is not None else None, measure)
            except Exception as error:
                # A failure to observe must not invalidate a successful compile.
                report["wave_shadow"] = dict(schema="hcu-wave-shadow-v1", used_for_selection=False,
                                             models={}, errors={"observer": str(error)})
        publish_report(metadata, report, options, dump)
        if late_service_directory and report.get("deployment_action"):
            destination, late_service_directory = late_service_directory, None
            try:
                from .diagnostics.late_service import observe, read_pinned_stage
                from .core.identity import load_candidate

                observation_context = None

                def parse_observation(path):
                    nonlocal observation_context
                    if observation_context is None:
                        context = ir.context()
                        ir.load_dialects(context)
                        backend_cls(GPUTarget("hip", options.arch, options.warp_size)).load_dialects(context)
                        observation_context = context
                    module = ir.parse_mlir_module(str(path), observation_context)
                    module.context = observation_context
                    return module

                def load_frozen(row, scored, parse):
                    return load_candidate(root, row, parse, scored=scored)

                def load_observation(row, scored):
                    return read_pinned_stage(load_frozen, row, scored, parse_observation, temporary)

                normal_audit = report.get("wave_generation", {}).get("normal_ttgir_checked", {})
                observe(destination, hcu, load_observation, options, grid, fixed_sha, report.get("unified_baseline"),
                        report.get("unified_rows", ()), normal_audit)
            except Exception:
                # The sidecar has no effect on the result of the normal selection.
                pass

    return persist
