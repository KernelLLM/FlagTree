#!/usr/bin/env python3
"""Evaluate supplied COMPLETE compiled plans under an explicit AOT graph.

No candidate GPU execution or measured winner is used. This does not claim to be
an automatic host-source extractor; graph origin is recorded explicitly.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    from triton.backends.hcu.layout_search.runtime import read_verified_variant
    from triton.backends.hcu.layout_search.model_adapter import OperatorModelAdapter
    data = json.loads(args.input.read_text())
    graph = operator_graph_from_dict(data['graph'])
    candidates = {name: {call: read_verified_variant(path) for call, path in mapping.items()}
                  for name, mapping in data['candidates'].items()}
    adapter = OperatorModelAdapter()
    request = adapter.export_request(graph, candidates, args.output / 'request',
                                     prefix_certificate=data.get('prefix_certificate'), origin='explicit_aot_graph')
    prediction = adapter.predict(request)
    (args.output / 'prediction.json').write_text(json.dumps(prediction, indent=2))
    print(json.dumps({key: prediction[key] for key in ('candidate_count','selected_candidate',
        'best_candidate_set','selection_layer','unjudged_layouts','calls','comparison_count')}))
    failed=any(row.get('execution_status') not in (None,'completed')
        for scores in prediction['candidate_scores'].values() for row in scores.values())
    raise SystemExit(1 if failed else 0)


if __name__ == '__main__': main()
