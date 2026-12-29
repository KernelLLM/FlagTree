"""Bind the frozen ranking to the compiler and execute the policy's ordered requests."""

from dataclasses import replace

from .backend.commit import restore_default
from .context import SearchContext
from .core.identity import candidate_key, digest, ordinary_event_identity, same_scored_layout
from .core.profiles import STAGE, UNIFIED_POLICIES
from .policy.dispatch import resolve_deployment


def deploy_pool(run: SearchContext, cost_pool, default_options, try_ordinary_winner, persist, *,
                secondary, frozen_local_reductions, frozen_conversion_axes):
    from triton._C.libtriton import hcu
    from triton.runtime.errors import HSACOError
    from .policy import decision
    from .policy.portfolio import uncovered_rows
    from .policy.specialists import propose_special

    report, metadata, options = run.report, run.metadata, run.options
    backend_cls, grid, fixed_sha = run.backend_cls, run.grid, run.fixed_sha
    root, ttir_file, parse_module = run.root, run.ttir_file, run.parse_module
    branch_options, baseline = run.branch_options, report["unified_baseline"]
    load_cost_input, measure_local = run.load_cost_input, run.measure_local
    load_verified_event, describe_verified_event = run.load_verified_event, run.describe_verified_event
    frozen_normal, frozen_normal_identity = run.frozen_normal, run.frozen_normal_identity
    physical = getattr(run, "physical", None)
    active = physical is not None and physical.active
    if active:
        load_verified_event, measure_local = physical.event, physical.measure
    default_module, default_metadata = None, dict(metadata)

    def load_default_normal(target_metadata):
        if frozen_normal is not None:
            normal = frozen_normal(options.num_warps, 0, target_metadata, compiler_default=True)
            if normal is not None:
                return normal
        return backend_cls.make_ttgir(parse_module(ttir_file), target_metadata, default_options)

    by_key = {candidate_key(row): row for row in report["unified_rows"]}
    default_prefix_checked = False
    default_projection_checked = False
    attempted = set()

    def check_default_prefix():
        nonlocal default_prefix_checked
        if not default_prefix_checked:
            prefix = parse_module(ttir_file)
            backend_cls.make_ttgir_layout_prefix(prefix, default_options, prepare_addresses=False)
            if not same_scored_layout(hcu, load_cost_input(baseline, False), prefix):
                raise ValueError("compiler-default-changes-frozen-prefix")
            default_prefix_checked = True

    def check_default_projection():
        nonlocal default_module, default_projection_checked
        if not default_projection_checked:
            if default_module is None:
                default_module = load_default_normal(default_metadata)
            if not same_scored_layout(hcu, load_cost_input(baseline, True), default_module):
                raise ValueError("compiler-default-changes-scored-ir")
            default_projection_checked = True

    def attempt_proposal(proposal):
        decision.require_permit(report, proposal)
        row = by_key[proposal.key]
        identity = proposal.backend_identity(row)
        if identity in attempted:
            return None
        attempted.add(identity)
        choice = proposal.cost
        source = proposal.policy
        projection = None
        if choice is not None:
            try:
                proof_sha = choice.get("candidate_projection_sha256")
                if choice["materialized_input_sha256"] != row["materialized_input_sha256"]:
                    raise ValueError("cost candidate differs from the frozen ordinary input")
                if source != "unified-event-calendar":
                    check_default_prefix()
                if "baseline_normal_sha256" in choice:
                    current_default = load_default_normal(default_metadata)
                    if digest(current_default.str_nodebug()) != choice["baseline_normal_sha256"]:
                        raise ValueError("frozen ordinary reference normal TTGIR changed")
                if "normal_pair" in choice:
                    if frozen_normal_identity is None:
                        raise ValueError("calibrated ordinary identity unavailable")
                    for bound, role in ((baseline, "reference"), (row, "candidate")):
                        binding = describe_verified_event(bound)
                        if not binding or binding["normal_with_abi_sha256"] != choice["normal_pair"][role]:
                            raise ValueError("calibrated proposal differs from frozen ordinary ABI")
                if "width_candidate_abi" in choice:
                    for bound_row, field in ((baseline, "width_reference_abi"), (row, "width_candidate_abi")):
                        binding = describe_verified_event(bound_row)
                        if not binding or binding["normal_with_abi_sha256"] != choice[field]:
                            raise ValueError("width proposal differs from frozen descriptor ABI")
                if active:
                    check_default_prefix()
                    physical.check_decision(baseline, row, choice, proposal.normal_sha, proof_sha)
                elif source == "unified-event-calendar" or proof_sha:
                    actual_reference = (report.get("ordinary_reference_reprice", {}).get("active")
                                        and source == "unified-event-calendar" and not proof_sha
                                        and choice.get("ordinary_event_binding") is not None)
                    if actual_reference:
                        check_default_prefix()
                    else:
                        check_default_projection()
                    if proof_sha and choice["baseline_projection_sha256"] != baseline["input_sha256"]:
                        raise ValueError("resource proof differs from the frozen default projection")
                    binding = choice.get("ordinary_event_binding")
                    if binding is not None:
                        if (source != "unified-event-calendar" or proof_sha
                                or binding != row.get("ordinary_event_binding")
                                or binding["materialized_input_sha256"] != row["materialized_input_sha256"]
                                or binding["early_input_sha256"] != row["input_sha256"]):
                            raise ValueError("repriced event graph differs from the frozen candidate")
                        reference_metadata = dict(metadata)
                        reference = load_default_normal(reference_metadata)
                        if actual_reference:
                            from .scheduling.ordinary_reference import check_reference_binding
                            check_reference_binding(report, choice, baseline, reference,
                                                    reference_metadata.get("tensordesc_meta"))
                        elif ordinary_event_identity(reference, reference_metadata.get("tensordesc_meta")) != binding["reference"]:
                            raise ValueError("repriced event graph has a different ordinary reference")
                    else:
                        projected = row if not proof_sha else dict(row, input_sha256=proof_sha)
                        projection = load_cost_input(projected, True)
            except (KeyError, ValueError, RuntimeError, HSACOError) as error:
                report["backend_attempts"].append(dict(
                    num_warps=row["num_warps"], trial=row["trial"], physical_sha256=identity[1],
                    selection_policy=source, status="backend-rejected", reason=str(error)))
                return None
        return try_ordinary_winner(
            row, lambda _w, _t: load_cost_input(row, False), selection_policy=source,
            scored_projection=projection,
            normal_projection_sha=row["physical_input_sha256"] if active else proposal.normal_sha,
            ordinary_event_binding=(choice.get("ordinary_event_binding") or choice.get("locality_binding"))
            if choice is not None else None,
            prepared=proposal.prepared, post_layout=proposal.post_layout)

    registered = report.get("layout_opt_policy") in UNIFIED_POLICIES
    fallback_rows = uncovered_rows(report, cost_pool)

    def choose_r17():
        if registered:
            return None
        if not (options.layout_analytic_r17_special_prices and baseline and len(fallback_rows) > 1):
            return None
        from .models.r17_mechanisms import choose as choose_r17_mechanism

        def load_r17(warps, trial):
            row = by_key[(warps, trial)]
            module = load_cost_input(row, False)
            if not module.verify() or module.get_int_attr("ttg.num-warps") != warps:
                raise ValueError("unified R17 fallback received invalid TTGIR")
            return module, branch_options[warps]

        try:
            check_default_prefix()
            chosen, report["r17_special"] = choose_r17_mechanism(
                fallback_rows, options.num_warps, grid, options.layout_analytic_resource_fallback_profile,
                options.layout_analytic_r17_special_prices, load_r17, reference_trial=0)
            return chosen | {"source": report["r17_special"]["decision"]} if chosen is not None else None
        except (ValueError, RuntimeError) as error:
            report["r17_special"] = dict(decision="unavailable", reason=str(error))
            return None

    def choose_special():
        if registered:
            return None
        def load_normal(warps, trial):
            private = dict(metadata)
            module = frozen_normal(warps, trial, private, compiler_default=trial == 0)
            return module, private

        def load_ordinary(row):
            return load_cost_input(row, False), branch_options[row["num_warps"]]

        return propose_special(fallback_rows, baseline, report, options, grid, hcu, root, STAGE,
                               load_normal if frozen_normal is not None else None, load_ordinary)

    def reviewed(pool):
        risk = getattr(options, "layout_analytic_wave_risk", "off")
        if risk == "off" or frozen_normal is None:
            return pool["admitted"]
        from .policy.risk import review
        queue, report["wave_risk"] = review(
            report, risk, options, grid, physical.analysis(hcu) if active else hcu, fixed_sha,
            physical.read if active else load_cost_input, lambda: parse_module(ttir_file))
        return queue

    locality = (not report.get("ordinary_reference_reprice", {}).get("active")
                and getattr(options, "layout_analytic_lane_locality", False)
                and secondary is None and frozen_normal is not None and frozen_normal_identity is not None
                and options.layout_analytic_resource_fallback_profile
                and not getattr(backend_cls, "instrumentation", None))

    def width_fallback():
        from .policy.width import refine_width_queue

        def duplicate_normal(module):
            path = root / "paired-cast-normal.ttgir"
            path.write_text(str(module))
            return parse_module(path)

        return refine_width_queue(
            cost_pool, report, options, grid, hcu, load_verified_event, measure_local, reviewed,
            locality=locality, frozen_normal=frozen_normal, frozen_normal_identity=frozen_normal_identity,
            backend_cls=backend_cls, secondary=secondary, frozen_local_reductions=frozen_local_reductions,
            frozen_conversion_axes=frozen_conversion_axes, duplicate_normal=duplicate_normal,
            measure_private_normal=run.measure_local)

    queue = reviewed(cost_pool)
    if locality and len(queue) > 1:
        from .policy.lane_locality import reorder
        ranked = reorder(queue, report, options, grid, hcu, load_verified_event, measure_local)
        if not active and ranked is not queue and not queue[0]["trial"] and not queue[0].get("normal_projection_sha256"):
            # Reproduce the earlier head through the same suffix the old proposal would use.
            # A default normal and an explicit T0 may diverge. In that case leave the queue alone.
            try:
                head = by_key[(queue[0]["num_warps"], 0)]
                prior_metadata = dict(metadata)
                prior = backend_cls.make_ttgir_after_layout_slot(
                    load_cost_input(head, False), prior_metadata,
                    replace(default_options, num_warps=head["num_warps"]))
                actual = ordinary_event_identity(prior, prior_metadata.get("tensordesc_meta"))
                if not prior.verify() or actual != report["wave_locality"]["baseline"]:
                    raise ValueError("unmatched head materialization")
            except (KeyError, ValueError, RuntimeError, HSACOError) as exc:
                report["wave_locality"]["unavailable"] = str(exc)
                report["wave_locality"].pop("winner")
                ranked = queue
        queue = ranked
    queue = decision.seal(report, queue)
    result, unavailable = resolve_deployment(
        report, cost_pool, queue, attempt_proposal, secondary=secondary,
        choose_r17=choose_r17, choose_special=choose_special, choose_width=width_fallback)
    if result is not None:
        return result
    return restore_default(run, persist, unavailable, default_module, default_metadata, default_options)
