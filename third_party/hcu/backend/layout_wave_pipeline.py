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

from .layout_analytic import search_analytic_layouts
from .wave_generator.wave_policy import (
    ONLINE_WIDTH_SECONDS, generation_timeout, generator_config, online_wave_pass, rank_state_budget,
)


PARALLEL_IR_MIN_BYTES = 192 * 1024


def _ttgir_members(warps, candidates, normalize, limit):
    # Equal normal TTGIR in this width has the same backend inputs. Keep the
    # earliest materialization for scoring and retain the true ordinary seed.
    seen = set()
    kept, checked = [], []
    for index, row in enumerate(candidates):
        point = dict(num_warps=warps, raw_trial=index, early_sha256=row["early_sha256"])
        try:
            identity = normalize(row)
        except (ValueError, RuntimeError) as error:
            if index == 0:
                raise ValueError(f"Normal TTGIR rejected the W{warps} ordinary head") from error
            point["failure"] = str(error)
        else:
            point["normal_ttgir_sha256"] = identity
            if identity not in seen and len(kept) <= limit:
                seen.add(identity)
                point["trial"] = len(kept)
                kept.append(row)
        checked.append(point)
    return kept, checked


def compile_wave(source, metadata, options, backend, validated_stages):
    from triton._C import libtriton
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget

    generator = generator_config(k=options.layout_wave_k, x=options.layout_wave_x)
    pass_name = online_wave_pass()
    probe = Path(libtriton.__file__).with_name("triton-layout-wave-probe")
    if not os.access(probe, os.X_OK):
        raise RuntimeError(f"wave-unified requires its packaged layout probe at {probe}")
    worker = Path(__file__).with_name("wave_generator") / "live_widths.py"
    ordinary = replace(options, layout_num_warps=(), **{
        f.name: f.default for f in fields(options) if f.name.startswith("layout_analytic_")
    })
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
                return (path, sha256(contents).hexdigest()), None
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
                cmd = [sys.executable, str(worker), str(root), str(probe), str(w), "--result", result,
                       "--k", str(generator["k"]), "--x", str(generator["x"])]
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
            from .layout_wave_width_preselection import preselect_widths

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

        if len(searched_widths) == 1:
            batches = [generate_width(searched_widths[0])]
        else:
            with ThreadPoolExecutor(max_workers=min(4, len(searched_widths))) as executor:
                batches = list(executor.map(generate_width, searched_widths))
        if preselection["state"] == "single-width" and options.num_warps != winner:
            w = options.num_warps
            path, fingerprint = heads[w]
            seed = dict(warps=w, early_sha256=fingerprint, early_path=path.name,
                        proposal_role="t0", t0_sha256=fingerprint, depth=1)
            batches.append(dict(rows={str(w): [seed]}, widths={str(w): dict(state="default-t0-only")}))
        generated = {kind: {w: row for batch in batches for w, row in batch[kind].items()}
                     for kind in ("rows", "widths")}
        pool, checked, normalized = {}, {}, {}
        estimated_suffix_bytes = source_bytes * sum(
            len(generated["rows"][str(w)]) for w in seeds)
        parallel_suffix = (len(seeds) > 1 and estimated_suffix_bytes >= PARALLEL_IR_MIN_BYTES
                           and not options.layout_analytic_mmac_operand_placement
                           and os.environ.get("FLAGTREE_NICETREE_DP", "") in ("", "0", "false"))
        normal_suffix_seconds = 0.0

        def freeze(report):
            report["wave_generation"] = dict(policy=pass_name, k=generator["k"], x=generator["x"],
                generation_budget_seconds=generation_timeout(ONLINE_WIDTH_SECONDS, pass_name),
                rank_search_budget_seconds=generation_timeout(generator["solve_seconds"], pass_name),
                rank_search_state_budget=rank_state_budget(pass_name),
                widths=generated["widths"], rejected_widths=rejected_widths,
                deduplication_stage="normal-ttgir", normal_ttgir_checked=checked,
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
            module = backend.make_ttgir(source, metadata, ordinary)
            report = dict(available=False, deployment_action="compiler-default",
                          fallback_reason="online-generation-deadline-all-widths",
                          deployed_num_warps=options.num_warps)
            freeze(report)
            metadata["layout_analytic_search"] = report
            return module

        def normalize_width(w):
            context = isolated_context() if parallel_suffix else source.context
            width_options = replace(ordinary, num_warps=w)
            base_metadata = dict(metadata, num_warps=w)
            verified = {}

            def normalize(row):
                meta = dict(base_metadata)
                ordinary_head = row["proposal_role"] == "t0"
                if ordinary_head:
                    normal = backend.make_ttgir(parse(source_path, context), meta, width_options)
                else:
                    normal = backend.make_ttgir_after_layout_slot(
                        parse(root / row["early_path"], context), meta, width_options)
                if not ordinary_head and normal.get_int_attr("ttg.layout_pin_conflict"):
                    raise ValueError("Wave pin conflicts with an explicit TLE layout")
                if not normal.verify() or normal.get_int_attr("ttg.num-warps") != w:
                    raise ValueError("normal suffix changed width or produced invalid TTGIR")
                # The descriptor ABI participates in both identity and replay.
                abi = json.dumps(meta.get("tensordesc_meta"), sort_keys=True, separators=(",", ":"))
                updates = {name: value for name, value in meta.items()
                           if name not in base_metadata or value != base_metadata[name]}
                verified[row["early_sha256"], ordinary_head] = (normal, updates, ordinary_head)
                return sha256((abi + "\n" + normal.str_nodebug()).encode()).hexdigest()

            try:
                kept, audit = _ttgir_members(w, generated["rows"][str(w)], normalize, generator["x"])
            except ValueError as exc:
                if w == options.num_warps:
                    raise
                return None, None, None, str(exc)
            paths = [(root / row["early_path"], row["early_sha256"]) for row in kept]
            return paths, audit, [verified[row["early_sha256"], row["proposal_role"] == "t0"]
                                  for row in kept], None

        def record_width(w, result):
            paths, audit, verified, error = result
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

        def load_normal(w, trial, target_metadata, *, compiler_default=False):
            normal, updates, ordinary_head = normalized[w][trial]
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

        # The selection code checks every retained IR hash as it consumes the pool.
        pool_options = replace(options, layout_num_warps=tuple(pool), layout_analytic_trials=sum(map(len, pool.values())))

        return search_analytic_layouts(source, metadata, pool_options, backend, validated_stages=validated_stages,
                                       frozen_candidates=pool, on_frozen_scores=freeze,
                                       parallel_frozen_calendar=True, frozen_seed_scores=seed_scores,
                                       frozen_seed_projections=seed_projections, frozen_normal=load_normal)
