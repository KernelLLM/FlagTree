#!/usr/bin/env python3
"""Export finite pages of complete, model-free plans from a real AOT graph."""
import argparse
from itertools import islice
import json
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path, help='graph/sources JSON from the real exporter')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--wall-time', type=int, default=21600, help='total search budget in seconds')
    parser.add_argument('--pages', type=int, default=1)
    parser.add_argument('--page-size', type=int, default=512)
    parser.add_argument('--topologies', default='1,2,4,8,16')
    parser.add_argument('--heuristic-rules', default=None,
                        help='comma-separated wave,memory,record,collective,matrix,handoff,shared (empty for anchors only)')
    parser.add_argument('--lower', action='store_true')
    args = parser.parse_args()
    from triton.backends.hcu.layout_search import _require_enabled
    _require_enabled()
    if args.pages < 1: raise ValueError('pages must be positive')
    from triton.backends.hcu.layout_search import generate_layout_candidates, CandidateLimits, KernelSource
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    deadline = time.monotonic() + args.wall_time
    raw = json.loads(args.input.read_text())
    sources = {key: KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir')) for key, value in raw['sources'].items()}
    rules = (CandidateLimits().heuristic_rules if args.heuristic_rules is None else
             tuple(filter(None, args.heuristic_rules.split(','))))
    collection = generate_layout_candidates(operator_graph_from_dict(raw['graph']), sources, args.output,
        CandidateLimits(wall_time_seconds=args.wall_time, page_size=args.page_size,
                        topologies=tuple(map(int, args.topologies.split(','))),
                        heuristic_rules=rules), deadline=deadline)
    failed = 0
    pages = collection.pages(operators=True)
    try:
        for page in islice(pages, args.pages):
            for plan in page:
                result = collection.lower(plan) if args.lower else collection.materialize(plan)
                failed += result['status'] != 'accepted'
    finally: pages.close()
    print(json.dumps({'plans': collection.report['generated_operator_plans'], 'failed': failed,
                      'policy_complete': collection.report.get('policy_complete', False),
                      'enumeration_exhausted': collection.report['enumeration_exhausted'],
                      'discovery_complete': collection.report['discovery_complete'],
                      'rule_summary': collection.report.get('rule_summary'),
                      'model_called': False}))
    return bool(failed)


if __name__ == '__main__':
    raise SystemExit(main())
