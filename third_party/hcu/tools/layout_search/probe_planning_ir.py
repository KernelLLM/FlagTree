#!/usr/bin/env python3
"""Compile frozen TTIR to an early HCU planning catalog, CPU-only.

Input records are generic compiler test inputs, not optimization rules. Each
case runs in its own process; an assertion/parse failure cannot suppress later
cases. No candidate kernel is executed and no performance label is consumed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from probe_inputs import source_record_options


def worker(record, output, cap):
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_search.native import baseline_materialization
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    options_data = source_record_options(record)
    options = backend.parse_options(options_data)
    context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
    source = Path(record['ttir'])
    module = ir.parse_mlir_module(str(source), context); module.context = context
    metadata = dict(options.__dict__)
    begin = time.monotonic()
    planned = backend.make_layout_planning_ttgir(module, metadata, options)
    assert planned.verify(), 'Planning prefix produced invalid IR'
    (output / 'planning.ttgir').write_text(planned.str())
    catalog = json.loads(hcu.layout.analyze(planned, cap))
    (output / 'catalog.json').write_text(json.dumps(catalog, indent=2))
    spec = baseline_materialization(catalog)
    private = hcu.layout.materialize(planned, json.dumps(spec)); private.context = context
    assert private.verify(), 'Complete baseline materialization failed'
    (output / 'baseline-materialization.json').write_text(json.dumps(spec, indent=2))
    report = {'id': record['id'], 'status': 'planning_catalog_only', 'gpu_execution': False,
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'num_warps': catalog['num_warps'], 'operations': len(catalog['operations']),
              'domain_truncated': catalog['domain_truncated'], 'seconds': time.monotonic() - begin,
              'legacy_layout_cost_model_called': False}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--case-json', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--candidate-cap', type=int, default=64)
    parser.add_argument('--wall-time', type=int, default=1800)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.case_json:
        worker(json.loads(args.case_json.read_text()), args.output, args.candidate_cap)
        return
    request = json.loads(args.request.read_text())
    deadline = time.monotonic() + args.wall_time
    reports = []
    for index, record in enumerate(request['cases']):
        case_dir = args.output / str(index); case_dir.mkdir(exist_ok=True)
        input_file = case_dir / 'input.json'; input_file.write_text(json.dumps(record, indent=2))
        command = [sys.executable, '-B', __file__, '--case-json', str(input_file),
                   '--output', str(case_dir), '--candidate-cap', str(args.candidate_cap)]
        if time.monotonic() >= deadline:
            reports.append({'id': record['id'], 'exit_code': 124, 'output': str(case_dir)})
            continue
        with (case_dir / 'worker.log').open('wb') as log:
            try:
                result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=max(.001, deadline - time.monotonic()))
                status = result.returncode
            except subprocess.TimeoutExpired:
                status = 124
        report = {'id': record['id'], 'exit_code': status, 'output': str(case_dir)}
        reports.append(report)
        print(json.dumps(report), flush=True)
    (args.output / 'summary.json').write_text(json.dumps({'gpu_execution': False, 'cases': reports}, indent=2))
    raise SystemExit(1 if any(r['exit_code'] for r in reports) else 0)


if __name__ == '__main__': main()
