#!/usr/bin/env python3
"""CPU-only planning/materialization/suffix/LLVM/GCN integration probe."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from probe_propagation import roots
from probe_inputs import source_record_options


def worker(record, output, max_roots):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from triton.backends.hcu.layout_search.compiler import KernelCompiler
    from triton.backends.hcu.layout_search.native import baseline_materialization
    from triton.backends.hcu.layout_search.propagation import InferenceMemo, PropagationPolicy, derive_complete_plan
    options = source_record_options(record)
    begin = time.monotonic()
    compiler = KernelCompiler(record['ttir'], options)
    memo = InferenceMemo(compiler.infer)
    reports = []; baseline_ok = False; changed_ok = False
    try:
        result = compiler.lower(baseline_materialization(compiler.catalog), output / 'variants')
        reports.append({'kind': 'baseline', 'status': 'gcn_lowered', 'variant_id': result.id,
                        'directory': str(result.directory), 'certificate_passed': result.certificate['passed']})
        baseline_ok = True
    except Exception as error:
        reports.append({'kind': 'baseline', 'status': 'failed', 'error_type': type(error).__name__, 'reason': str(error)})
    for i, root in enumerate(roots(compiler.catalog)):
        if i >= max_roots or changed_ok: break
        for preserve in (True, False):
            try:
                plan = derive_complete_plan(compiler.catalog, memo, root,
                    policy=PropagationPolicy(preserve_global_loads=preserve, preserve_narrowing_casts=True))
                if not plan.changed_operations: continue
                result = compiler.lower(plan.specification, output / 'variants')
                reports.append({'kind': 'propagated', 'root': root[:3], 'preserve_global_loads': preserve,
                                'status': 'gcn_lowered', 'variant_id': result.id,
                                'directory': str(result.directory), 'changed_operations': len(plan.changed_operations),
                                'certificate_passed': result.certificate['passed']})
                changed_ok = True; break
            except Exception as error:
                reports.append({'kind': 'propagated', 'root': root[:3], 'status': 'rejected',
                                'error_type': type(error).__name__, 'reason': str(error)})
    report = {'id': record['id'], 'gpu_execution': False, 'model_selection_performed': False,
              'baseline_lowered': baseline_ok, 'changed_lowered': changed_ok,
              'seconds': time.monotonic() - begin, 'variants': reports}
    (output / 'result.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'variants'}), flush=True)
    raise SystemExit(0 if baseline_ok and changed_ok else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--case-json', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-roots', type=int, default=6)
    parser.add_argument('--wall-time', type=int, default=1800)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.case_json:
        worker(json.loads(args.case_json.read_text()), args.output, args.max_roots); return
    deadline = time.monotonic() + args.wall_time
    reports = []
    for i, record in enumerate(json.loads(args.request.read_text())['cases']):
        directory = args.output / str(i); directory.mkdir(exist_ok=True)
        source = directory / 'input.json'; source.write_text(json.dumps(record))
        command = [sys.executable, '-B', __file__, '--case-json', str(source), '--output', str(directory),
                   '--max-roots', str(args.max_roots)]
        if time.monotonic() >= deadline:
            reports.append({'id': record['id'], 'exit_code': 124, 'output': str(directory)})
            continue
        with (directory / 'worker.log').open('wb') as stream:
            try: status = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT,
                                         timeout=max(.001, deadline - time.monotonic())).returncode
            except subprocess.TimeoutExpired: status = 124
        row = {'id': record['id'], 'exit_code': status, 'output': str(directory)}
        reports.append(row); print(json.dumps(row), flush=True)
    (args.output / 'summary.json').write_text(json.dumps({'gpu_execution': False, 'cases': reports}, indent=2))
    raise SystemExit(1 if any(x['exit_code'] for x in reports) else 0)


if __name__ == '__main__': main()
