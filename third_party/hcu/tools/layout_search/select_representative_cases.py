#!/usr/bin/env python3
"""Select 3--5 real cases per scoped operator for offline coverage validation.

Selection uses input geometry, dtype/stride/branch diversity and existing graph
availability, never latency or candidate hits. The input manifest defines the
operator scope; this tool does not read production candidate rules.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path

_IDENTITY = {'id', 'name', 'seed', 'origin', 'label', 'workload_id'}


def features(descriptor):
    categorical, numeric = set(), {}
    def visit(value, path=''):
        if isinstance(value, dict):
            for key, child in sorted(value.items()):
                if key not in _IDENTITY:
                    visit(child, path + '.' + key)
        elif isinstance(value, (list, tuple)):
            categorical.add((path + '.rank', str(len(value))))
            for i, child in enumerate(value):
                visit(child, path + '[' + str(i) + ']')
        elif isinstance(value, bool) or isinstance(value, str) or value is None:
            categorical.add((path, str(value)))
        elif isinstance(value, (int, float)) and math.isfinite(value):
            numeric[path] = math.copysign(math.log2(1 + abs(value)), value)
    visit(descriptor)
    return categorical, numeric


def geometry(descriptor, numeric):
    # Explicit shapes/dimensions determine size. Strides, seeds and launch
    # counts must not make a tiny boundary case appear to be a large tensor.
    shape = descriptor.get('shape') if isinstance(descriptor, dict) else None
    if isinstance(shape, list):
        def dimensions(xs):
            for x in xs:
                if isinstance(x, list): yield from dimensions(x)
                elif isinstance(x, int) and not isinstance(x, bool) and x > 0: yield x
        return sum(math.log2(x) for x in dimensions(shape))
    dims = {'.M', '.N', '.K', '.B', '.T', '.D', '.tokens', '.heads', '.rows',
            '.seqlen', '.hidden', '.hidden_size', '.batch', '.n', '.m', '.k'}
    values = [value for key, value in numeric.items() if key in dims]
    return sum(values) if values else max(numeric.values(), default=0)


def select(rows, count):
    signatures = {}
    for row in rows:
        # Repeated observations of the same labeled exact input do not consume
        # several representative slots. Distinct semantic descriptors remain.
        descriptor = row.get('descriptor') or {}
        key = (row.get('workload_label'), json.dumps(descriptor, sort_keys=True))
        previous = signatures.get(key)
        if previous is None or (bool(row.get('input')), row['record_id']) > \
                (bool(previous.get('input')), previous['record_id']):
            signatures[key] = row
    rows = sorted(signatures.values(), key=lambda row: row['record_id'])
    traits = {row['record_id']: features(row.get('descriptor') or {}) for row in rows}
    sizes = {row['record_id']: geometry(row.get('descriptor') or {}, traits[row['record_id']][1]) for row in rows}
    if len(rows) <= count:
        return [(row, 'all available distinct cases') for row in rows]
    small = min(rows, key=lambda row: (sizes[row['record_id']], row['record_id']))
    large = max(rows, key=lambda row: (sizes[row['record_id']], row['record_id']))
    chosen = [(small, 'small input geometry')]
    if large['record_id'] != small['record_id']:
        chosen.append((large, 'large input geometry'))
    while len(chosen) < count:
        ids = {row['record_id'] for row, _ in chosen}
        categories = set().union(*(traits[key][0] for key in ids))
        def novelty(row):
            category, numeric = traits[row['record_id']]
            distances = [sum(abs(numeric.get(key, 0) - traits[other][1].get(key, 0))
                             for key in numeric.keys() | traits[other][1].keys()) for other in ids]
            return len(category - categories), min(distances), bool(row.get('input'))
        candidate = max((row for row in rows if row['record_id'] not in ids), key=novelty)
        chosen.append((candidate, 'dtype/stride/branch and geometry diversity'))
    return chosen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--per-operator', type=int, choices=(3, 4, 5), default=4)
    args = parser.parse_args()
    groups, blocked = defaultdict(list), defaultdict(list)
    with args.manifest.open() as source:
        for line in source:
            row = json.loads(line)
            key = row['corpus'] + '/' + row['scope']
            status = str(row.get('saved_status', '')).lower()
            unavailable = 'block' in status or 'failed' in status or \
                          row.get('source_identity_verified') is False
            (blocked if unavailable else groups)[key].append(row)
    args.output.mkdir(parents=True, exist_ok=False)
    scopes = []
    with (args.output / 'cases.jsonl').open('w') as output:
        for key in sorted(groups.keys() | blocked.keys()):
            picked = select(groups[key], args.per_operator)
            # Source/backend failures are still part of representative
            # analysis. When fewer than three usable cases exist, retain a
            # real, identity-verified blocked case instead of silently losing
            # the operator's large/split-path branch. This is not a successful
            # correctness/coverage reference.
            usable = len(picked)
            if usable < 3:
                picked.extend((row, 'historical failure; source analysis only')
                              for row, _ in select([r for r in blocked[key]
                                  if r.get('source_identity_verified') is True], 3 - usable))
            for row, reason in picked:
                output.write(json.dumps(dict(row, selection_reason=reason), sort_keys=True) + '\n')
            scopes.append({'scope': key, 'available_observations': len(groups[key]),
                           'selected': len(picked), 'fewer_than_three': len(picked) < 3,
                           'selected_usable': usable,
                           'unavailable_records': [{'record_id': row['record_id'],
                                                    'saved_status': row.get('saved_status')}
                                                   for row in blocked[key]],
                           'records': [row['record_id'] for row, _ in picked]})
    summary = {'schema': 'hcu-representative-cases.v1', 'per_operator': args.per_operator,
               'scopes': scopes, 'selected_cases': sum(scope['selected'] for scope in scopes),
               'coverage_verified': False, 'latency_used_for_selection': False}
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({'operators': len(scopes), 'selected_cases': summary['selected_cases'],
                      'operators_with_fewer_than_three': sum(scope['fewer_than_three'] for scope in scopes)}))


if __name__ == '__main__':
    main()
