"""Publish only the result of a complete, validated backend attempt."""

import hashlib
import time

from ..context import SearchContext


def commit_winner(run: SearchContext, persist, validated_stages, attempt, module, candidate_metadata,
                  stages, selection_policy):
    report, metadata, started = run.report, run.metadata, run.started
    warps, trial = attempt["num_warps"], attempt["trial"]
    if validated_stages is not None:
        validated_stages.update(stages)
    attempt.update(status="backend-compilable", hsaco_sha256=hashlib.sha256(stages["hsaco"][1]).hexdigest())
    report.update(available=True, deployment_action="analytic-layout", selected_num_warps=warps,
                  selected_trial=trial, elapsed_seconds=time.perf_counter()-started)
    if selection_policy is not None:
        report["selection_policy"] = selection_policy
    metadata.update(candidate_metadata)
    metadata["num_warps"] = warps
    persist()
    return module


def restore_default(run: SearchContext, persist, reason, default_module, default_metadata, default_options):
    report, options, started = run.report, run.options, run.started
    metadata, source, backend_cls = run.metadata, run.source, run.backend_cls
    frozen_normal = run.frozen_normal
    report.update(deployment_action="compiler-default", deployed_num_warps=options.num_warps,
                  fallback_reason=reason, elapsed_seconds=time.perf_counter()-started)
    persist()
    if default_module is not None:
        metadata.update(default_metadata)
        return default_module
    normal = (frozen_normal(options.num_warps, 0, metadata, compiler_default=True)
              if frozen_normal is not None else None)
    return normal if normal is not None else backend_cls.make_ttgir(source, metadata, default_options)
