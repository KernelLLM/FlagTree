"""Construct the Wave physical pool from this compilation, then score that exact pool."""
from dataclasses import fields, replace
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from .layout_analytic import search_analytic_layouts
from .wave_generator.registered import physical_members
from .wave_generator.wave_policy import GENERATOR


def compile_wave(source, metadata, options, backend, validated_stages):
    from triton._C import libtriton
    from triton._C.libtriton import ir

    probe = Path(libtriton.__file__).with_name("triton-layout-wave-probe")
    if not os.access(probe, os.X_OK):
        raise RuntimeError(f"wave-unified requires its packaged layout probe at {probe}")
    worker = Path(__file__).with_name("wave_generator") / "live_widths.py"
    ordinary = replace(options, layout_num_warps=(), **{
        f.name: f.default for f in fields(options) if f.name.startswith("layout_analytic_")
    })
    widths = options.layout_num_warps or (options.num_warps,)
    with TemporaryDirectory(prefix="triton-wave-k16-") as temporary:
        root = Path(temporary)
        source_path = root / "fixed.ttir"
        source_path.write_text(str(source))

        def parse(path):
            module = ir.parse_mlir_module(str(path), source.context)
            module.context = source.context
            return module

        seeds, rejected_widths = [], {}
        for w in widths:
            try:
                mod = parse(source_path)
                backend.make_ttgir_layout_prefix(mod, replace(ordinary, num_warps=w), prepare_addresses=False)
                if not mod.verify() or mod.get_int_attr("ttg.num-warps") != w:
                    raise ValueError("invalid ordinary early TTGIR")
                (root / f"w{w}.ttgir").write_text(str(mod))
                seeds.append(w)
            except (ValueError, RuntimeError) as exc:
                if w == options.num_warps:
                    raise
                rejected_widths[w] = str(exc)

        # The registered generator uses process-scoped probe settings. Keep them
        # outside the JIT process so concurrent compiles cannot share domains.
        with (root / "generator.log").open("w+") as log:
            proc = subprocess.run([sys.executable, str(worker), str(root), str(probe), *map(str, seeds)],
                                  env=os.environ | {"PYTHONHASHSEED": "0"}, stdout=log, stderr=log)
            if proc.returncode:
                log.seek(0)
                raise RuntimeError("Wave candidate generation failed: " + log.read()[-2000:])
        generated = json.loads((root / "generated.json").read_bytes())
        pool, compiled = {}, {}
        for w in seeds:
            width_options = replace(ordinary, num_warps=w)

            def lower(row):
                meta = dict(metadata, num_warps=w)
                if row["proposal_role"] == "t0":
                    normal = backend.make_ttgir(parse(source_path), meta, width_options)
                else:
                    normal = backend.make_ttgir_after_layout_slot(parse(root / row["early_path"]), meta, width_options)
                    if normal.get_int_attr("ttg.layout_pin_conflict"):
                        raise ValueError("Wave pin conflicts with an explicit TLE layout")
                if not normal.verify() or normal.get_int_attr("ttg.num-warps") != w:
                    raise ValueError("normal suffix changed width or produced invalid TTGIR")
                llir = backend.make_llir(normal, meta, width_options)
                elf = backend.make_hsaco(backend.make_amdgcn(llir, meta, width_options), meta, width_options)
                if not isinstance(meta["target"], dict):
                    meta["target"] = vars(meta["target"])
                return elf, meta

            try:
                kept, compiled[w] = physical_members(w, generated["rows"][str(w)], lower, GENERATOR["x"])
            except ValueError as exc:
                if w == options.num_warps:
                    raise
                rejected_widths[w] = str(exc)
                continue
            pool[w] = [(root / row["early_path"], row["early_sha256"]) for row in kept]

        # The selection code checks every retained IR hash as it consumes the pool.
        pool_options = replace(options, layout_num_warps=tuple(pool), layout_analytic_trials=sum(map(len, pool.values())))

        def freeze(report):
            report["wave_generation"] = dict(policy="wave-unified", k=GENERATOR["k"], x=GENERATOR["x"],
                widths=generated["widths"], rejected_widths=rejected_widths, compiled=compiled,
                frozen_early_sha256={w: [sha for _, sha in rows] for w, rows in pool.items()},
                timing_used_for_selection=False)

        return search_analytic_layouts(source, metadata, pool_options, backend, validated_stages=validated_stages,
                                       frozen_candidates=pool, on_frozen_scores=freeze)
