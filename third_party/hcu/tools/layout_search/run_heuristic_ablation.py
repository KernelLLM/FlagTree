#!/usr/bin/env python3
"""Measure the marginal coverage of each mechanism under the current candidate policy."""

import argparse
import json
from pathlib import Path
import traceback


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--topologies', default='1,2,4,8,16')
    parser.add_argument('--wall-time', type=int, default=3600)
    args = parser.parse_args()
    from triton.backends.hcu.layout_search import CandidateLimits, KernelSource, generate_layout_candidates
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict

    raw = json.loads(args.input.read_text())
    graph = operator_graph_from_dict(raw['graph'])
    sources = {key: KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir'))
               for key, value in raw['sources'].items()}
    from triton.backends.hcu.layout_search.contracts import identity
    defaults = CandidateLimits().heuristic_rules
    levels = [('all', defaults), ('anchors', ())]
    levels.extend(('without-' + omitted, tuple(r for r in defaults if r != omitted)) for omitted in defaults)
    args.output_root.mkdir(parents=True, exist_ok=False)
    summary = {}
    signatures = {}
    for name, rules in levels:
        directory = args.output_root / name
        limits = CandidateLimits(heuristic_rules=rules, wall_time_seconds=args.wall_time,
                                 topologies=tuple(map(int, args.topologies.split(','))))
        try:
            with generate_layout_candidates(graph, sources, directory, limits) as collection:
                verified = {}
                for plan in collection.iter_operator_plans():
                    calls = []
                    for call, key in plan.assignments:
                        receipt = collection.variants[key].native_verification
                        if not receipt or not receipt.get('final_layout_verified'):
                            raise ValueError(f'No final TTGIR evidence for {key}')
                        calls.append((call, receipt['equivalence_sha256'], receipt['codegen_context']))
                    verified[plan.id] = identity((graph.id, calls))
                signatures[name] = verified
                (directory / 'verified-operators.json').write_text(json.dumps(verified, sort_keys=True))
                summary[name] = {key: collection.report[key] for key in
                                 ('status', 'generated_operator_plans', 'preverification_candidates',
                                  'native_accepted_candidates', 'native_verification_complete',
                                  'final_layout_verification_complete', 'rule_summary', 'policy_complete',
                                  'structure_admission', 'construction', 'operator_candidate_budget')}
                summary[name]['distinct_final_operators'] = len(set(verified.values()))
        except Exception:
            summary[name] = {'status': 'failed', 'error': traceback.format_exc()}
        (args.output_root / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    coverage = {}
    if summary['all']['status'] == 'complete':
        reference = signatures['all']
        full = set(reference.values())
        for name, plans in signatures.items():
            if name == 'all' or summary[name]['status'] != 'complete':
                continue
            available = set(plans.values())
            coverage[name] = dict(
                shared=len(full & available),
                lost=[p for p, key in reference.items() if key not in available],
                newly_visible=[p for p, key in plans.items() if key not in full])
    (args.output_root / 'coverage.json').write_text(json.dumps(coverage, indent=2))
    return int(any(record['status'] != 'complete' for record in summary.values()))


if __name__ == '__main__':
    raise SystemExit(main())
