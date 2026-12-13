"""Diagnostic policy replay over immutable Native discovery responses.

This does not certify materialization or coverage. It gives an upper bound on
operator plans before Native final-IR equivalence, without reading references.
The full Native suite remains the acceptance check.
"""
import argparse
import json
from pathlib import Path


def key(request):
    return (request['source_sha256'], json.dumps(request['options'], sort_keys=True),
            request.get('late_pipeline', False), request.get('structural_mode', 'identity'),
            request.get('source_stage', 'ttir'), request.get('candidate_policy'),
            tuple(request.get('heuristic_rules', ())), request.get('catalog_seeds'),
            request.get('shared_snapshot_key'), json.dumps(request.get('wave_requests', ()), sort_keys=True))


def run(suite, archived, output):
    from emit_candidate_ttgir import NoModelImports
    import sys
    sys.meta_path.insert(0, NoModelImports())
    from triton.backends.hcu.layout_search import candidates
    from triton.backends.hcu.layout_search import KernelSource
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    records = []
    for index, case in enumerate(json.loads(suite.read_text())):
        frozen = archived / str(index) / 'candidates/workers'
        responses = {}
        if not frozen.exists():
            continue
        for path in frozen.glob('task-*/request.json'):
            request = json.loads(path.read_text())
            if request['phase'] != 'discover' or not path.with_name('response.json').exists():
                continue
            responses[key(request)] = path.with_name('response.json')
        class FrozenWorkers:
            def __init__(self, *args): pass
            def close(self): pass
            def run(self, request):
                if request['phase'] != 'discover':
                    raise ValueError('Diagnostic replay cannot invoke a Native worker')
                result = json.loads(responses[key(request)].read_text())
                result['materialization_verification_supported'] = False
                result['candidate_normalization_supported'] = False
                if result.get('original'):
                    result['original']['native_verification'] = None
                return result
        original_workers = candidates.CandidateWorkers
        candidates.CandidateWorkers = FrozenWorkers
        try:
            graph = operator_graph_from_dict(case['input']['graph'])
            sources = {name: KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir'))
                       for name, value in case['input']['sources'].items()}
            with candidates.CandidateCollection(graph, sources, output / str(index)) as collection:
                plans = list(collection.iter_operator_plans())
                row = dict(scope=case['scope'], case=case['case'], diagnostic_only=True,
                    references_read=False, native_final_ir_verified=False,
                    pre_native_equivalence_operator_plans=len(plans),
                    raw_kernel_plans=len(collection.variants))
                records.append(row)
                print(json.dumps(row), flush=True)
        except Exception as error:
            row = dict(scope=case['scope'], case=case['case'], diagnostic_only=True,
                       error_type=type(error).__name__, error=str(error), references_read=False)
            records.append(row)
            print(json.dumps(row), flush=True)
        finally:
            candidates.CandidateWorkers = original_workers
        (output / 'summary.json').write_text(json.dumps(records, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--archived', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.suite, args.archived, args.output)
