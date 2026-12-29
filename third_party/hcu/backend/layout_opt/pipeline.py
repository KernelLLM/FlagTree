"""Score a Wave pool of ordinary TTGIR layouts before generating machine code."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from types import MappingProxyType

from .core.identity import ordinary_event_identity
from .backend.search import search_analytic_layouts
from .backend.probe import packaged_probe
from .report import publish_report
from .generator.matrix_operand_pool import MATRIX_OPERAND_FIRST_X, matrix_operand_proposals
from .generator.settings import (ONLINE_WIDTH_SECONDS, PREFIX_RANK_STATES, effective_wave_budget, generation_timeout,
                                 generator_config, online_wave_pass, register_reduction_pool_enabled)


PARALLEL_IR_MIN_BYTES = 192 * 1024


def _generator_visit_proof(native, module, execution_context, source_sha):
    original = module.str_nodebug()
    closure = json.loads(native.analyze_current_layout_transport_closure(module, execution_context))
    if module.str_nodebug() != original:
        raise ValueError("generator visit observation changed frozen source")
    controls = closure["scoped_work"]["structured_control"]
    exact = [{name: row[name] for name in ("kind", "region", "exact_condition", "exact_trips") if name in row}
             for row in controls]
    return dict(schema="hcu-frozen-generator-visits-v1", input_sha256=source_sha,
                execution_context_sha256=sha256(execution_context.encode()).hexdigest(), structured_control=exact)


def _freeze_pool(pool, limit):
    """Seal membership once. T0 is in addition to the X alternatives at each width."""
    frozen = {width: tuple(rows) for width, rows in pool.items()}
    if not frozen or any(not 1 <= len(rows) <= limit + 1 for rows in frozen.values()):
        raise ValueError("invalid verified Wave pool size")
    return MappingProxyType(frozen)


def _ttgir_members(warps, candidates, normalize, limit, *, retain_prefix_stage=False, axis_rows=(),
                   matrix_operand_rows=()):
    # Equal normal TTGIR in this width has the same backend inputs. Keep the
    # earliest materialization for scoring and retain the true ordinary seed.
    seen = set()
    kept, checked = [], []
    def ordered_candidates():
        axes = axis_rows
        for row in candidates:
            # Give the first distinct ordinary alternative priority over the axes.
            if axes and len(kept) >= 2:
                yield from axes
                axes = ()
            yield row
        yield from axes

    endpoint_admitted = False

    def merged_candidates():
        # Preserve the ordinary and axis slots. A duplicate or invalid endpoint
        # does not consume the single distinct matrix endpoint reservation.
        endpoints = iter(matrix_operand_rows)

        def eligible_endpoints():
            while not endpoint_admitted and MATRIX_OPERAND_FIRST_X <= len(kept) <= limit:
                row = next(endpoints, None)
                if row is None:
                    break
                yield row, True

        for row in ordered_candidates():
            yield from eligible_endpoints()
            yield row, False
        yield from eligible_endpoints()

    for index, (row, endpoint) in enumerate(merged_candidates()):
        local = row.get("proposal_role") == "wave-local-reduction"
        if local and len(kept) > limit:
            continue
        point = dict(num_warps=warps, raw_trial=index, early_sha256=row["early_sha256"])
        if local:
            point["local_reduction"] = True
        if "visit_cost_vector" in row:
            point["generator_visit_cost_vector"] = row["visit_cost_vector"]
            point["generator_visit_rank_code"] = row["early_dp_rank_code"]
        if endpoint:
            point["matrix_operand_proof"] = row["matrix_operand_proof"]
        if "matrix_warp_split" in row:
            point["matrix_warp_split"] = row["matrix_warp_split"]
            if row.get("matrix_conversion"):
                point["matrix_conversion"] = True
        try:
            identity = normalize(row)
        except (ValueError, RuntimeError) as error:
            if index == 0:
                raise ValueError(f"Normal TTGIR rejected the W{warps} ordinary head") from error
            point["failure"] = str(error)
        else:
            point["normal_ttgir_sha256"] = identity
            if identity not in seen and len(kept) <= limit:
                if endpoint:
                    endpoint_admitted = True
                seen.add(identity)
                point["trial"] = len(kept)
                if retain_prefix_stage:
                    stage = 0 if index == 0 else row.get("prefix_stage")
                    if type(stage) is int and stage >= 0:
                        point["prefix_stage"] = stage
                kept.append(row)
        checked.append(point)
    return kept, checked


def _generation_default(source, metadata, ordinary, backend, options, reason, *, error=None, freeze=None):
    """Use the original TTIR before any proposal has been priced or lowered."""
    module = backend.make_ttgir(source, metadata, ordinary)
    report = dict(available=False, deployment_action="compiler-default", fallback_reason=reason,
                  deployed_num_warps=options.num_warps)
    if error is not None:
        report["generation_error"] = dict(kind=type(error).__name__, detail=str(error)[-512:])
    if freeze is not None:
        freeze(report)
    dump = os.getenv("FLAGTREE_LAYOUT_TUNING_DUMP") if getattr(options, "layout_analytic_release", "") else None
    publish_report(metadata, report, options, dump)
    return module


def compile_wave(source, metadata, options, backend, validated_stages):
    from triton._C import libtriton
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget

    pass_name = online_wave_pass()
    wave_budget = effective_wave_budget(pass_name, wave_budget=options.layout_wave_budget)
    generator = generator_config(pass_name, wave_budget=wave_budget)
    direct = bool(wave_budget)
    ordinary = replace(options, layout_num_warps=(), layout_wave_budget=(), **{
        f.name: f.default for f in fields(options) if f.name.startswith("layout_analytic_")
    })
    release = getattr(options, "layout_analytic_release", "")
    probe = packaged_probe()
    if not os.access(probe, os.X_OK):
        if release:
            return _generation_default(source, metadata, ordinary, backend, options, "layout-probe-unavailable")
        raise RuntimeError(f"wave-unified requires its packaged layout probe at {probe}")
    worker = Path(__file__).with_name("live_widths.py")
    widths = options.layout_num_warps or (options.num_warps,)
    with TemporaryDirectory(prefix="triton-wave-") as temporary:
        root = Path(temporary)
        source_path = root / "fixed.ttir"
        source_path.write_text(str(source))

        def parse(path, context=source.context):
            module = ir.parse_mlir_module(str(path), context)
            module.context = context
            return module

        context_backend = backend(GPUTarget("hip", options.arch, options.warp_size))

        def isolated_context():
            context = ir.context()
            ir.load_dialects(context)
            context_backend.load_dialects(context)
            return context

        source_bytes = source_path.stat().st_size
        parallel_prefix = len(widths) > 1 and source_bytes >= PARALLEL_IR_MIN_BYTES

        visit_context = options.layout_execution_context
        visit_context_sha = sha256(visit_context.encode()).hexdigest() if visit_context else ""

        def prepare_width(w):
            try:
                context = isolated_context() if parallel_prefix else source.context
                mod = parse(source_path, context)
                backend.make_ttgir_layout_prefix(mod, replace(ordinary, num_warps=w), prepare_addresses=False)
                if not mod.verify() or mod.get_int_attr("ttg.num-warps") != w:
                    raise ValueError("invalid ordinary early TTGIR")
                path = root / f"w{w}.ttgir"
                contents = str(mod).encode()
                path.write_bytes(contents)
                material_sha = sha256(contents).hexdigest()
                if visit_context and (b"scf.for " in contents or b"scf.while " in contents or b"scf.if " in contents):
                    try:
                        proof = _generator_visit_proof(libtriton.hcu, mod, visit_context, material_sha)
                        path.with_suffix(".visits.json").write_text(json.dumps(proof, separators=(",", ":")))
                    except (ValueError, RuntimeError, KeyError, TypeError, OSError):
                        # A missing proof leaves the affected visits symbolic.
                        pass
                return (path, material_sha), None
            except (ValueError, RuntimeError) as exc:
                if w == options.num_warps:
                    raise
                return None, str(exc)

        prefix_start = perf_counter()
        if parallel_prefix:
            with ThreadPoolExecutor(max_workers=min(4, len(widths))) as executor:
                prefixes = list(executor.map(prepare_width, widths))
        else:
            prefixes = list(map(prepare_width, widths))
        prefix_seconds = perf_counter() - prefix_start
        heads, rejected_widths = {}, {}
        for w, (head, error) in zip(widths, prefixes, strict=True):
            if error is None:
                heads[w] = head
            else:
                rejected_widths[w] = error
        seeds = list(heads)

        def generate_width(w):
            result = f"generated-w{w}.json"
            # Each width has its own process, probe state, output directory,
            # and ranking budget. Read the results in the original warp order.
            with (root / f"generator-w{w}.log").open("w+") as log:
                cmd = [sys.executable, str(worker), str(root), str(probe), str(w), "--result", result]
                if direct:
                    cmd.extend(("--wave-budget", *map(str, wave_budget)))
                    if (getattr(options, "layout_analytic_local_reduction", False)
                            and w > options.num_warps and options.num_ctas == 1):
                        cmd.append("--local-reduction")
                if visit_context_sha:
                    cmd.extend(("--visit-context-sha", visit_context_sha))
                worker_env = os.environ | {"PYTHONHASHSEED": "0", "FLAGTREE_LAYOUT_TUNING_PASS": pass_name}
                proc = subprocess.run(cmd, env=worker_env, stdout=log, stderr=log)
                if proc.returncode:
                    log.seek(0)
                    raise RuntimeError(f"Wave W{w} candidate generation failed: " + log.read()[-2000:])
            return json.loads((root / result).read_bytes())

        searched_widths = seeds
        preselection = {"state": "fewer-than-two-widths"}
        seed_scores = ()
        seed_projections = {}
        scores = ()
        if len(seeds) >= 2 and not rejected_widths and options.num_warps in seeds:
            from .policy.width_preselection import preselect_widths

            def parse_preselection(path, *, isolated):
                return parse(path, isolated_context())

            try:
                preselection, scores, seed_projections = preselect_widths(
                    root / "width-preselection", heads, options, backend, parse_preselection)
            except (ValueError, RuntimeError) as error:
                preselection = {"state": "scoring-rejected", "reason": str(error)}
            if preselection["state"] == "single-width":
                winner = preselection["best"]
                searched_widths = [winner]
                seeds = [w for w in seeds if w in (winner, options.num_warps)]
                seed_scores = scores
            else:
                seed_scores = [row | {"deferred_only": True} for row in scores]
        elif rejected_widths:
            preselection = {"state": "invalid-ordinary-width"}

        # The worker runs on private prefixes. A failed batch cannot certify a
        # smaller pool. Discard all partial results before ordinary lowering.
        try:
            if len(searched_widths) == 1:
                batches = [generate_width(searched_widths[0])]
            else:
                with ThreadPoolExecutor(max_workers=min(4, len(searched_widths))) as executor:
                    batches = list(executor.map(generate_width, searched_widths))
        except (OSError, RuntimeError, subprocess.SubprocessError, json.JSONDecodeError, UnicodeDecodeError) as error:
            if not release:
                raise
            return _generation_default(source, metadata, ordinary, backend, options, "layout-generation-failed",
                                       error=error)
        if preselection["state"] == "single-width" and options.num_warps != winner:
            w = options.num_warps
            path, fingerprint = heads[w]
            seed = dict(warps=w, early_sha256=fingerprint, early_path=path.name,
                        proposal_role="t0", t0_sha256=fingerprint, depth=1)
            batches.append(dict(rows={str(w): [seed]}, widths={str(w): dict(state="default-t0-only")}))
        generated = {kind: {w: row for batch in batches for w, row in batch[kind].items()}
                     for kind in ("rows", "widths")}
        pool, checked, normalized, matrix_operands = {}, {}, {}, {}
        estimated_suffix_bytes = (source_bytes * len(seeds) if direct else source_bytes * sum(
            len(generated["rows"][str(w)]) for w in seeds))
        parallel_suffix = (len(seeds) > 1 and estimated_suffix_bytes >= PARALLEL_IR_MIN_BYTES
                           and not options.layout_analytic_mmac_operand_placement
                           and os.environ.get("FLAGTREE_NICETREE_DP", "") in ("", "0", "false"))
        normal_suffix_seconds = 0.0

        def freeze(report):
            report["wave_generation"] = dict(policy=pass_name, k=generator["k"], x=generator["x"],
                generation_budget_seconds=generation_timeout(ONLINE_WIDTH_SECONDS, pass_name),
                rank_search_budget_seconds=generation_timeout(generator["solve_seconds"], pass_name),
                rank_search_state_budget=PREFIX_RANK_STATES if direct else None,
                widths=generated["widths"], rejected_widths=rejected_widths,
                deduplication_stage="normal-ttgir", normal_ttgir_checked=checked,
                matrix_operand_generation=matrix_operands,
                parallel_layout_prefix=parallel_prefix, layout_prefix_seconds=prefix_seconds,
                ordinary_early_sha256={w: fingerprint for w, (_, fingerprint) in heads.items()},
                parallel_normal_suffix=parallel_suffix and bool(checked),
                normal_suffix_seconds=normal_suffix_seconds,
                backend_compiles_before_scoring=0, width_preselection=preselection,
                searched_widths=searched_widths,
                frozen_early_sha256={w: [sha for _, sha in rows] for w, rows in pool.items()},
                timing_used_for_selection=False)

        # No result survived the online generation deadline. Reuse the true
        # compiler default without replaying and scoring the other widths.
        if all(generated["widths"][str(w)].get("state") == "timed-out" for w in seeds):
            return _generation_default(source, metadata, ordinary, backend, options,
                                       "online-generation-deadline-all-widths", freeze=freeze)

        def matrix_axis_rows(w, context):
            if not register_reduction_pool_enabled(pass_name) or generator["x"] < 2:
                return ()
            if options.matrix_instr_nonkdim not in (0, 16) or options.mmac_layout_force != -1:
                return ()
            native = libtriton.hcu.passes.ttgpuir
            get_axes = getattr(native, "matrix_warp_split_candidates", None)
            if get_axes is None:
                return ()
            path, _ = heads[w]
            module = parse(path, context)
            axes = get_axes(module)
            conversion = False
            if (not axes and getattr(options, "layout_analytic_matrix_conversion", False)
                    and options.arch == "gfx936" and w > options.num_warps):
                propose = getattr(native, "matrix_conversion_warp_splits", None)
                if propose is not None:
                    axes = propose(module)
                    conversion = True
            rows = []
            for m, n in axes:
                candidate = parse(path, context)
                if not native.set_matrix_warp_split(candidate, m, n) or not candidate.verify():
                    continue
                axis_path = root / f"axis-w{w}-{m}x{n}.ttgir"
                contents = str(candidate).encode()
                axis_path.write_bytes(contents)
                rows.append(dict(early_path=axis_path.name, proposal_role="matrix-axis",
                                 early_sha256=sha256(contents).hexdigest(),
                                 matrix_warp_split=[m, n], matrix_conversion=conversion))
            return rows

        def normalize_width(w):
            context = isolated_context() if parallel_suffix else source.context
            width_options = replace(ordinary, num_warps=w)
            base_metadata = dict(metadata, num_warps=w)
            verified = {}
            identities = {}

            def normalize(row):
                ordinary_head = row["proposal_role"] == "t0"
                key = row["early_sha256"], ordinary_head
                if key in identities:
                    return identities[key]
                meta = dict(base_metadata)
                if ordinary_head:
                    normal = backend.make_ttgir(parse(source_path, context), meta, width_options)
                else:
                    normal = backend.make_ttgir_after_layout_slot(
                        parse(root / row["early_path"], context), meta, width_options)
                if not normal.verify() or normal.get_int_attr("ttg.num-warps") != w:
                    raise ValueError("normal suffix changed width or produced invalid TTGIR")
                if row["proposal_role"] == "wave-local-reduction":
                    from .models.exchange.local_reduction import check_rewrite
                    first = verified[generated["rows"][str(w)][0]["early_sha256"], True][0]
                    try:
                        check_rewrite(first, normal, libtriton.hcu)
                    except (ValueError, RuntimeError, KeyError, TypeError, IndexError, AttributeError) as exc:
                        raise ValueError("unverified change to reduction ownership") from exc
                # The descriptor ABI participates in both identity and replay.
                updates = {name: value for name, value in meta.items()
                           if name not in base_metadata or value != base_metadata[name]}
                identity = ordinary_event_identity(normal, meta.get("tensordesc_meta"))
                verified[key] = (normal, updates, ordinary_head, identity)
                identities[key] = identity["normal_with_abi_sha256"]
                return identities[key]

            endpoint_rows, endpoint_report = (), None
            if direct and generator["x"] >= MATRIX_OPERAND_FIRST_X and w in searched_widths and options.num_ctas == 1:
                seed_path, _ = heads[w]
                timeout = generation_timeout(12, pass_name)
                endpoint_rows, report = matrix_operand_proposals(probe, seed_path, root, timeout=timeout)
                if report is not None:
                    endpoint_report = {"narrow_endpoint": report}
            try:
                kept, audit = _ttgir_members(
                    w, generated["rows"][str(w)], normalize, generator["x"],
                    axis_rows=matrix_axis_rows(w, context),
                    matrix_operand_rows=endpoint_rows)
            except ValueError as exc:
                if w == options.num_warps:
                    raise
                return None, None, None, endpoint_report, str(exc)
            paths = [(root / row["early_path"], row["early_sha256"]) for row in kept]
            return paths, audit, [verified[row["early_sha256"], row["proposal_role"] == "t0"]
                                  for row in kept], endpoint_report, None

        def record_width(w, result):
            paths, audit, verified, endpoint_report, error = result
            if endpoint_report is not None:
                matrix_operands[w] = endpoint_report
            if error is not None:
                rejected_widths[w] = error
                return
            pool[w], checked[w], normalized[w] = paths, audit, verified

        normalize_start = perf_counter()
        if parallel_suffix:
            with ThreadPoolExecutor(max_workers=min(4, len(seeds))) as executor:
                for w, result in zip(seeds, executor.map(normalize_width, seeds), strict=True):
                    record_width(w, result)
        else:
            for w in seeds:
                record_width(w, normalize_width(w))
        normal_suffix_seconds = perf_counter() - normalize_start
        pool = _freeze_pool(pool, generator["x"])

        def load_normal(w, trial, target_metadata, *, compiler_default=False):
            normal, updates, ordinary_head, _ = normalized[w][trial]
            # An ordinary head was validated through the full compilation
            # entry. Explicit candidates use only the suffix after the slot.
            if ordinary_head != compiler_default or options.layout_analytic_mmac_operand_placement:
                return None
            if parallel_suffix:
                replay = root / "verified-normal.ttgir"
                replay.write_text(str(normal))
                normal = parse(replay)
            target_metadata.update(updates)
            return normal

        def normal_identity(w, trial, *, compiler_default=False):
            _, _, ordinary_head, identity = normalized[w][trial]
            if ordinary_head != compiler_default or options.layout_analytic_mmac_operand_placement:
                return None
            return identity

        # The selection code checks every retained IR hash as it consumes the pool.
        pool_options = replace(options, layout_num_warps=tuple(pool), layout_analytic_trials=sum(map(len, pool.values())),
                               layout_wave_budget=wave_budget if direct else options.layout_wave_budget)

        matrix_axes = {(w, point["trial"]) for w, points in checked.items() for point in points
                       if "trial" in point and "matrix_warp_split" in point}
        conversion_axes = {(w, point["trial"]) for w, points in checked.items() for point in points
                           if "trial" in point and point.get("matrix_conversion")}
        matrix_axes -= conversion_axes
        local_reductions = {(w, point["trial"]) for w, points in checked.items() for point in points
                            if "trial" in point and point.get("local_reduction")}
        lineage = dict(policy="verified-ordinary-wave-layout-variants-v1",
                       source_sha256=sha256(source_path.read_bytes()).hexdigest(),
                       context_sha256=sha256(options.layout_execution_context.encode()).hexdigest(),
                       members={w: [fingerprint for _, fingerprint in rows] for w, rows in pool.items()})
        def price(target, secondary=None):
            return search_analytic_layouts(
                source, target, pool_options, backend, validated_stages=validated_stages,
                frozen_matrix_axes=matrix_axes, frozen_lineage=lineage, frozen_candidates=pool,
                frozen_conversion_axes=conversion_axes, frozen_local_reductions=local_reductions,
                on_frozen_scores=freeze, parallel_frozen_calendar=True,
                frozen_seed_scores=seed_scores, frozen_seed_projections=seed_projections,
                frozen_normal=load_normal, frozen_normal_identity=normal_identity, secondary=secondary)

        if not getattr(options, "layout_analytic_secondary_admission", False):
            return price(metadata)

        # Preserve the pre-default metadata. Retry the same verified pool, including
        # variants and wider layouts, with fresh calendar limits and no generation.
        from .policy.dispatch import secondary_request
        original = dict(metadata)
        result = price(metadata)
        request = secondary_request(metadata["layout_analytic_search"])
        if request is None:
            return result
        result = price(original, request)
        metadata.clear()
        metadata.update(original)
        return result
