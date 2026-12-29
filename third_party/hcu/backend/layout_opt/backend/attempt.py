"""Materialize a candidate privately and validate its complete lowering before committing."""

from dataclasses import replace

from ..context import SearchContext
from ..core.identity import digest
from .commit import commit_winner
from .validation import validate_backend


def try_ordinary_winner(run: SearchContext, selected, load, *, default_options, unified, secondary,
                        lower_to_assembly, validated_stages, persist, selection_policy=None,
                        scored_projection=None, normal_projection_sha=None, ordinary_event_binding=None,
                        prepared=None, post_layout=None):
    from triton._C.libtriton import hcu
    from triton.runtime.errors import HSACOError

    options, backend_cls, metadata, report = run.options, run.backend_cls, run.metadata, run.report
    frozen_normal, frozen_normal_identity = run.frozen_normal, run.frozen_normal_identity
    root, parse_module, grid = run.root, run.parse_module, run.grid
    load_verified_event, measure_local = run.load_verified_event, run.measure_local

    warps, trial = selected["num_warps"], selected["trial"]
    candidate_metadata = dict(metadata)
    candidate_options = replace(default_options, num_warps=warps)
    attempt = dict(num_warps=warps, trial=trial, physical_sha256=selected["materialized_input_sha256"])
    if selection_policy is not None:
        attempt["selection_policy"] = selection_policy
    report["backend_attempts"].append(attempt)
    try:
        if prepared is not None:
            module, private = prepared
            candidate_metadata = dict(private)
            if frozen_normal_identity is None:
                raise ValueError("missing frozen identity for prepared normal TTGIR")
            ordinary_event_binding = frozen_normal_identity(warps, trial, compiler_default=trial == 0)
            if ordinary_event_binding is None:
                raise ValueError("prepared normal TTGIR outside frozen pool")
            attempt["normal_ttgir_reused"] = True
        else:
            module = load(warps, trial)
            if digest(module.str_nodebug()) != selected["materialized_input_sha256"]:
                raise ValueError("frozen ordinary materialization changed")
            normal = (frozen_normal(warps, trial, candidate_metadata,
                                    compiler_default=trial == 0 and (
                                        normal_projection_sha is not None
                                        or (report.get("ordinary_reference_reprice", {}).get("active")
                                            and ordinary_event_binding is not None)))
                      if frozen_normal is not None else None)
            if normal is not None:
                attempt["normal_ttgir_reused"] = True
                module = normal
            else:
                module = backend_cls.make_ttgir_after_layout_slot(module, candidate_metadata, candidate_options)
        if "physical_input_sha256" in selected:
            from ..core.identity import ordinary_event_identity
            actual = ordinary_event_identity(module, candidate_metadata.get("tensordesc_meta"))
            if (actual["normal_sha256"] != selected["physical_input_sha256"]
                    or actual["normal_with_abi_sha256"] != selected["normal_ttgir_sha256"]):
                raise ValueError("backend received a different normal TTGIR or descriptor ABI")
            attempt["physical_input"] = actual

        def validate(arm, attrs, expected, binding):
            return validate_backend(
                arm, attrs, candidate_options, native=hcu, lower=lower_to_assembly,
                make_hsaco=backend_cls.make_hsaco, normal_sha=expected, binding=binding,
                projection=scored_projection)

        placement = None
        if (unified and getattr(options, "layout_analytic_matrix_cast_placement", False)
                and prepared is None and scored_projection is None and ordinary_event_binding is None
                and normal_projection_sha is not None and frozen_normal is not None
                and frozen_normal_identity is not None and secondary is None
                and not getattr(backend_cls, "instrumentation", None)):
            from ..models.matrix.conversion import POLICY as matrix_policy
            if selection_policy == matrix_policy:
                from ..transforms.cast_placement import lower as place_cast

                def duplicate(original):
                    path = root / "cast-placement.ttgir"
                    path.write_text(str(original))
                    return parse_module(path)

                placement = place_cast(
                    module, candidate_metadata, selected, report, options, grid, hcu,
                    load_verified_event, measure_local, duplicate, normal_projection_sha, validate, HSACOError)
        if post_layout is not None:
            if (placement is not None or ordinary_event_binding is not None or scored_projection is not None
                    or normal_projection_sha != post_layout.parent["normal_sha256"]):
                raise ValueError("conflicting normal layout bindings")
            module, bound = post_layout.bind(module, candidate_metadata)
            attempt["post_layout"] = bound
            stages = validate(module, candidate_metadata, bound["normal_sha256"], bound)
            post_layout.check_backend(stages, candidate_metadata)
        elif placement is not None:
            module, candidate_metadata, stages = placement
            attempt["post_layout"] = report["matrix_cast_placement"]["binding"]
        else:
            stages = validate(module, candidate_metadata, normal_projection_sha, ordinary_event_binding)
        if selection_policy == "ordinary-register-reduction-v1":
            from ..models.exchange.register_reduction import check_backend
            check_backend(stages, candidate_metadata.get("shared"))
    except (ValueError, RuntimeError, HSACOError) as error:
        attempt.update(status="backend-rejected", reason=str(error))
        return None

    return commit_winner(run, persist, validated_stages, attempt, module, candidate_metadata,
                         stages, selection_policy)
