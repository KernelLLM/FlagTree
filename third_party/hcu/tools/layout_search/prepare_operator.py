#!/usr/bin/env python3
"""Compile-time whole-operator search from an explicit, metadata-only AOT graph.

This is an integration/diagnostic entry point. It does not claim automatic
operator capture, does not execute an operator and does not run candidate kernels.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--no-finalize', action='store_true')
    parser.add_argument('--compile-mode', choices=('cost-model', 'all-candidates'), default='cost-model',
                        help='cost-model selects one plan; all-candidates lowers and finalizes every complete plan')
    args = parser.parse_args()
    from triton.backends.hcu.layout_search import _require_enabled
    _require_enabled()
    from triton.backends.hcu.layout_search.search import KernelSource, SearchLimits, OperatorSearch
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    data = json.loads(args.input.read_text())
    graph = operator_graph_from_dict(data['graph'])
    sources = {}
    for call, record in data['sources'].items():
        path = Path(record['ttir'])
        if not path.is_absolute(): path = args.input.parent / path
        sources[call] = KernelSource(path.resolve(), record.get('options', {}))
    limits = dict(data.get('limits', {}))
    for name in ('topologies', 'heuristic_rules'):
        if name in limits:
            limits[name] = tuple(limits[name])
    if args.compile_mode == 'cost-model':
        from triton.backends.hcu.layout_search.model_adapter import OperatorModelAdapter
        model = OperatorModelAdapter()
    else:
        model = None
    bundle = OperatorSearch(limits=SearchLimits(**limits), model=model, compile_mode=args.compile_mode).prepare(
        graph, sources, args.output, prefix_certificate=data.get('prefix_certificate'), finalize=not args.no_finalize)
    print(json.dumps({'status': bundle.choice.status, 'selected_plan': bundle.choice.plan_id,
        'artifacts': {call: str(artifact.directory) for call, artifact in bundle.artifacts.items()},
        'num_warps': {call: artifact.metadata['num_warps'] for call, artifact in bundle.artifacts.items()},
        'compile_mode': args.compile_mode,
        'candidate_artifacts': {plan: {call: str(artifact.directory) for call, artifact in mapping.items()}
                                for plan, mapping in bundle.candidate_artifacts.items()},
        'candidate_binaries': {plan: {call: str(path) for call, path in mapping.items()}
                               for plan, mapping in bundle.candidate_binaries.items()},
        'report': str(bundle.report_path), 'candidate_gpu_execution': False}))


if __name__ == '__main__':
    main()
