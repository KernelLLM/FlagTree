"""Serial end-to-end complete-pool construction benchmark, without a model.

The parent measures each child from process launch through exit, including
imports, native discovery, plan construction, validation, disk serialization
and worker shutdown. A failed case does not stop the remaining cases.
Coverage observation and GPU oracle checks are separate consumers of the
immutable completed pool, and are never inputs to production enumeration.
"""
import argparse
import hashlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    temporary.replace(path)


def build(request, output):
    # The encompassing parent timer starts before this process is launched.
    started = time.perf_counter()
    from triton.backends.hcu.layout_search import generate_layout_candidates, KernelSource, CandidateLimits
    from triton.backends.hcu.layout_search.contracts import OperatorPlan
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict, kernel_plan_from_dict
    try:
        from triton.backends.hcu.layout_search.candidate_records import unpack_candidate_record
    except ModuleNotFoundError as error:
        if not error.name.endswith('.candidate_records'):
            raise
        unpack_candidate_record = lambda record: record
    raw = json.loads(Path(request['input']).read_text())
    provenance = raw.get('provenance', {})
    if provenance.get('complete_operator_binding') is not True:
        raise ValueError('A complete captured operator binding is required; isolated kernel inputs are insufficient')
    capture_path = Path(provenance['capture'])
    capture_bytes = capture_path.read_bytes()
    if hashlib.sha256(capture_bytes).hexdigest() != provenance['capture_sha256']:
        raise ValueError('Captured caller identity changed')
    capture = json.loads(capture_bytes)
    if not capture.get('actual_gpu_tensor_metadata') or capture['graph'] != raw['graph'] or \
            capture['ordered_calls'] != [call['id'] for call in raw['graph']['calls']] or \
            set(capture['ordered_calls']) != set(raw['sources']):
        raise ValueError('The complete input does not reproduce its real captured caller')
    for name, source in raw['sources'].items():
        if hashlib.sha256(Path(source['ttir']).read_bytes()).hexdigest() != capture['source_sha256'][name]:
            raise ValueError('The captured kernel source changed')
    graph = operator_graph_from_dict(raw['graph'])
    sources = {name: KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir'))
               for name, value in raw['sources'].items()}
    output.mkdir(parents=True, exist_ok=False)
    with generate_layout_candidates(graph, sources, output / 'candidates',
                                    CandidateLimits()) as collection:
        plans = list(collection.iter_operator_plans())
        if not collection.report['discovery_complete'] or not collection.report.get('policy_complete'):
            raise ValueError('The complete source-policy pool was not exhausted')
        # Validate what was actually persisted, not just the live Python list.
        variants = {}
        choice_cache = {}
        cache_supported = 'choice_cache' in inspect.signature(kernel_plan_from_dict).parameters
        plan_bytes = 0
        for path in sorted((output / 'candidates/plans').glob('*.json')):
            record = unpack_candidate_record(json.loads(path.read_text()))
            plan = kernel_plan_from_dict(record['plan'], choice_cache=choice_cache) if cache_supported else \
                kernel_plan_from_dict(record['plan'])
            if plan.id != path.stem:
                raise ValueError('Persisted kernel plan identity changed')
            if plan.id not in collection.variants or plan != collection.variants[plan.id].plan or \
                    record['specification'] != collection.variants[plan.id].specification:
                raise ValueError('Persisted kernel plan does not reproduce its complete materialization')
            variants[plan.id] = plan
            plan_bytes += path.stat().st_size
        if set(variants) != set(collection.variants):
            raise ValueError('The persisted kernel domain is incomplete')
        equivalences = {}
        for path in sorted((output / 'candidates/equivalent-plans').glob('*.json')):
            record = unpack_candidate_record(json.loads(path.read_text()))
            plan = kernel_plan_from_dict(record['plan'], choice_cache=choice_cache) if cache_supported else \
                kernel_plan_from_dict(record['plan'])
            representative = record['representative']
            if plan.id != path.stem or representative not in collection.variants or \
                    collection.canonical_plan_ids.get(plan.id) != representative:
                raise ValueError('Equivalent source plan lost its canonical mapping')
            certificate = record['native_verification']
            canonical = collection.variants[representative].native_verification
            if not certificate.get('final_layout_verified') or not canonical.get('final_layout_verified') or \
                    certificate['codegen_context'] != canonical['codegen_context'] or \
                    Path(certificate.get('equivalence_ttgir', certificate['canonical_ttgir'])).read_bytes() != \
                    Path(canonical.get('equivalence_ttgir', canonical['canonical_ttgir'])).read_bytes():
                raise ValueError('Persisted equivalence does not preserve complete final codegen input')
            if json.loads(Path(certificate['final_verification']).read_text())['context'] != \
                    json.loads(Path(canonical['final_verification']).read_text())['context']:
                raise ValueError('Persisted equivalent source changed complete codegen metadata or ABI')
            equivalences[plan.id] = representative
            plan_bytes += path.stat().st_size
        expected_equivalences = {p: c for p, c in getattr(collection, 'canonical_plan_ids', {}).items()
                                 if c is not None and p != c}
        if equivalences != expected_equivalences:
            raise ValueError('Equivalent candidate source records were not fully preserved')
        persisted = set()
        for path in sorted((output / 'candidates/operator-plans').glob('*.json')):
            record = json.loads(path.read_text())['plan']
            plan = OperatorPlan(record['graph_id'], tuple(tuple(x) for x in record['assignments']))
            if plan.id != path.stem:
                raise ValueError('Persisted operator plan identity changed')
            plan.validate(graph, variants)
            persisted.add(plan.id)
            plan_bytes += path.stat().st_size
        if persisted != {plan.id for plan in plans}:
            raise ValueError('The persisted complete operator pool is incomplete')
        result = dict(status='complete', candidate_policy=collection.report['candidate_policy'],
                      graph_id=graph.id, complete_operator_candidates=len(plans),
                      kernel_candidates=len(variants), plan_bytes=plan_bytes,
                      equivalent_source_plans=len(equivalences),
                      plan_set_sha256=hashlib.sha256('\n'.join(sorted(persisted)).encode()).hexdigest(),
                      discovery_complete=True, policy_complete=True,
                      enumeration_exhausted=collection.report['enumeration_exhausted'],
                      persisted_plan_records_verified=True,
                      native_materializations_verified=collection.report.get('native_verification_complete', False),
                      final_layouts_verified=collection.report.get('final_layout_verification_complete', False),
                      model_called=False, gpu_execution=False)
        result['capture_sha256'] = provenance['capture_sha256']
        result['complete_operator_binding'] = True
        result['acceptance_ready'] = result['native_materializations_verified'] and result['final_layouts_verified']
        (output / 'capture.json').write_bytes(capture_bytes)
    result['child_elapsed_seconds'] = time.perf_counter() - started
    write(output / 'construction.json', result)
    return result


def suite(args):
    requests = json.loads(args.cases.read_text())
    rows = requests['cases'] if isinstance(requests, dict) else requests
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    environment = dict(os.environ, HIP_VISIBLE_DEVICES='', ROCR_VISIBLE_DEVICES='',
                       HCU_LAYOUT_TEST_NO_MODEL='1', FLAGTREE_BACKEND='hcu', PYTHONDONTWRITEBYTECODE='1')
    for ordinal, request in enumerate(rows):
        output = args.output / str(ordinal)
        request_file = args.output / ('request-%03d.json' % ordinal)
        write(request_file, request)
        started = time.perf_counter()
        with (args.output / ('case-%03d.log' % ordinal)).open('wb') as log:
            process = subprocess.run([sys.executable, '-B', __file__, '--worker', str(request_file),
                                      '--output', str(output)], stdout=log, stderr=subprocess.STDOUT,
                                     env=environment)
        elapsed = time.perf_counter() - started
        result_file = output / 'construction.json'
        result = json.loads(result_file.read_text()) if result_file.exists() else dict(status='failed')
        result.update(scope=request['scope'], case=request['case'], exit_code=process.returncode,
                      command_wall_seconds=elapsed,
                      within_120_seconds=process.returncode == 0 and elapsed <= 120 and result.get('acceptance_ready', False),
                      output=str(output))
        result['within_100_candidates'] = process.returncode == 0 and \
            result.get('complete_operator_candidates', 101) <= 100
        results.append(result)
        write(args.output / 'summary.json', results)
        print(json.dumps(result), flush=True)
    return 0 if all(row['exit_code'] == 0 and row['within_120_seconds'] for row in results) else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--cases', type=Path)
    mode.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.worker:
        try:
            build(json.loads(arguments.worker.read_text()), arguments.output)
        except Exception:
            traceback.print_exc()
            raise SystemExit(1)
    else:
        raise SystemExit(suite(arguments))
