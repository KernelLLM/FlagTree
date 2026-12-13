#!/usr/bin/env python3
"""Verify generic propagated complete plans on supplied planning TTGIR.

This is a compiler development probe, not a model selector or GPU benchmark.
Unsupported/invalid candidates are recorded, never converted into success.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time


def roots(catalog):
    groups = {'coupled-compute': [], 'reduction-input': [], 'soft-memory': []}
    for op in catalog['operations']:
        kind = op['kind']
        if kind not in groups: continue
        if kind == 'coupled-compute': role, side = 'results', 'result'
        elif kind == 'reduction-input': role, side = 'operands', 'operand'
        else:
            role, side = ('results', 'result') if any(p.get('tensor') for p in op['results']) else ('operands', 'operand')
        for i, port in enumerate(op[role]):
            if not port.get('tensor'): continue
            for candidate in port.get('candidates', []):
                if candidate['encoding'] == port['encoding']: continue
                if kind == 'coupled-compute' and candidate.get('encoding_kind') != 'mma': continue
                if kind == 'reduction-input' and candidate.get('encoding_kind') != 'blocked': continue
                if kind == 'soft-memory' and candidate.get('encoding_kind') not in ('blocked', 'slice', 'dot_operand'): continue
                groups[kind].append((op['id'], side, i, candidate['encoding']))
                break
            break
    # Semantic round-robin, not a kernel-name decision table.
    position = 0
    while any(position < len(group) for group in groups.values()):
        for group in groups.values():
            if position < len(group): yield group[position]
        position += 1


def worker(record, output, max_roots, close):
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_search.propagation import (
        InferenceMemo, PropagationPolicy, close_layout_candidates, derive_complete_plan)
    context = ir.context(); ir.load_dialects(context)
    HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(context)
    module = ir.parse_mlir_module(record['ttgir'], context); module.context = context
    assert module.verify()
    catalog = json.loads(hcu.layout.analyze(module, 64))
    memo = InferenceMemo(lambda operation, side, index, encoding:
                         hcu.layout.infer(module, operation, side, index, encoding))
    begin = time.monotonic(); closure = None
    if close:
        c = close_layout_candidates(catalog, memo, domain_cap=64, request_cap=200000)
        closure = {'truncated': c.truncated, 'requests': c.requests,
                   'local_configurations': len(c.local_configurations), 'native_rejections': c.unsupported_boundaries}
    results = []
    for i, root in enumerate(roots(catalog)):
        if i >= max_roots: break
        for preserve in (False, True):
            policy = PropagationPolicy(preserve_global_loads=preserve)
            try:
                derived = derive_complete_plan(catalog, memo, root, policy=policy)
                native = hcu.layout.materialize(module, json.dumps(derived.specification)); native.context = context
                assert native.verify()
                name = f'plan-{i}-{int(preserve)}'
                (output / (name + '.ttgir')).write_text(native.str())
                (output / (name + '.json')).write_text(json.dumps(derived.specification, indent=2))
                results.append({'root': root[:3], 'preserve_global_loads': preserve,
                                'status': 'derived_verified_only', 'changed_operations': len(derived.changed_operations),
                                'boundary_conversions': len(derived.boundary_conversions), 'artifact': name})
            except (ValueError, AssertionError) as error:
                results.append({'root': root[:3], 'preserve_global_loads': preserve,
                                'status': 'rejected', 'reason': str(error)})
    result = {'id': record['id'], 'gpu_execution': False, 'model_selection_performed': False,
              'closure': closure, 'native_inferences': len(memo.cache), 'native_rejections': len(memo.errors),
              'seconds': time.monotonic() - begin, 'plans': results}
    (output / 'result.json').write_text(json.dumps(result, indent=2))
    good = sum(x['status'] == 'derived_verified_only' for x in results)
    print(json.dumps({'id': record['id'], 'verified': good, 'rejected': len(results) - good,
                      'native_inferences': len(memo.cache), 'seconds': result['seconds']}), flush=True)
    raise SystemExit(0 if good else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path)
    parser.add_argument('--case-json', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--max-roots', type=int, default=6)
    parser.add_argument('--wall-time', type=int, default=1800)
    parser.add_argument('--close', action='store_true')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    if args.case_json:
        worker(json.loads(args.case_json.read_text()), args.output, args.max_roots, args.close)
        return
    deadline = time.monotonic() + args.wall_time
    reports = []
    for index, record in enumerate(json.loads(args.request.read_text())['cases']):
        directory = args.output / str(index); directory.mkdir(exist_ok=True)
        path = directory / 'input.json'; path.write_text(json.dumps(record))
        command = [sys.executable, '-B', __file__, '--case-json', str(path), '--output', str(directory),
                   '--max-roots', str(args.max_roots)] + (['--close'] if args.close else [])
        if time.monotonic() >= deadline:
            reports.append({'id': record['id'], 'exit_code': 124, 'output': str(directory)})
            continue
        with (directory / 'worker.log').open('wb') as log:
            try: status = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                         timeout=max(.001, deadline - time.monotonic())).returncode
            except subprocess.TimeoutExpired: status = 124
        report = {'id': record['id'], 'exit_code': status, 'output': str(directory)}
        reports.append(report); print(json.dumps(report), flush=True)
    (args.output / 'summary.json').write_text(json.dumps({'gpu_execution': False, 'cases': reports}, indent=2))
    raise SystemExit(1 if any(x['exit_code'] for x in reports) else 0)


if __name__ == '__main__': main()
