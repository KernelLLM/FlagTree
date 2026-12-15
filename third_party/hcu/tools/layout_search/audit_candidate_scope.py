"""Prepare the external candidate-policy acceptance ledger (never a producer).

References are classified explicitly: accepted hand-tuned programs, baseline
regressions and unresolved provenance. This file is not imported by generation.
It preserves all 83 entries, including missing inputs and source/backend blocks.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(workspace, review, output):
    validation = workspace / 'compiler/validation'
    prior = validation / 'candidate-optimization-20261107'
    accuracy = validation / 'cost-model-accuracy-20261107'
    scopes = json.loads((review / 'OPERATOR-SCOPE.json').read_text())['operators']
    neutral = json.loads((accuracy / 'hard-neutral.json').read_text())
    hard = {'hard81-new/' + row['operator']: row for row in neutral['groups']}
    random = {'random-layout/' + row['operator']: row for row in json.loads((accuracy / 'random-cases.json').read_text())}
    suite = json.loads((prior / 'iteration14/suite.json').read_text())
    fixed = {row['scope']: row for row in suite}
    manifest = json.loads((prior / 'SUITE-MANIFEST.json').read_text())
    old = {row['scope']: row for row in manifest['cases'] if row['check_count']}
    references = []
    rows = []
    for scope in scopes:
        name = scope['scope']
        row = dict(scope=name, status='needs-input-capture', workloads=[], references=[],
                   validation_status='not-run', all_shapes_verified=False)
        if name in fixed:
            case = fixed[name]
            row.update(status='frozen-input', input=case['input'], case=case['case'],
                       input_provenance=case['input_provenance'])
            row['workloads'].append(case['case'])
            for ref, original in zip(case['references'], old[name]['historical_references']):
                path = Path(original['original'])
                data = path.read_bytes()
                if path.suffix == '.gz':
                    data = gzip.decompress(data)
                digest = hashlib.sha256(data).hexdigest()
                if digest != ref['sha256']:
                    raise ValueError('Frozen reference changed: ' + str(path))
                classification = ('baseline-regression' if 'gluon_baseline' in str(path) else
                                  'accepted-hand-tuned' if 'gluon_optimized' in str(path) else
                                  'needs-delivery-provenance')
                record = dict(scope=name, workload=case['case'], call=ref['call'],
                              original=str(path), sha256=digest, classification=classification,
                              binding='same-complete-operator-plan', source='v35-frozen-regression')
                references.append(record)
                row['references'].append(len(references) - 1)
        if name in hard:
            group = hard[name]
            row['accepted_source_record'] = dict(path=group['source_record'], sha256=group['source_record_sha256'])
            row['workloads'].append(group['input_case'])
            row['archived_baseline_pool'] = str(accuracy / 'evidence/hard-pools' / group['id'] / 'request.json')
            for candidate in group['candidates']:
                if candidate['id'] == 'gluon_baseline':
                    continue
                meta = candidate['metadata']
                stages = list(meta.get('kernels', {}).items()) or [('kernel', meta)]
                binding = []
                for index, (stage, kernel) in enumerate(stages):
                    prefix = workspace / 'hard81-new' / candidate['artifact_prefix']
                    prefix = prefix / stage if 'kernels' in meta else prefix
                    artifact = prefix.with_suffix('.ttgir')
                    archived = accuracy / 'evidence/hard-pools' / group['id'] / candidate['id'] / stage / 'kernel.ttgir'
                    actual = artifact if artifact.exists() else archived
                    expected = kernel['sha256']['ttgir']
                    exists = actual.exists()
                    verified = exists and sha(actual) == expected
                    binding.append(dict(call=index, stage=stage, original=str(artifact),
                        artifact=str(actual), sha256=expected, sha_verified=verified,
                        source=kernel['source'], source_sha256=kernel['source_sha256'],
                        grid=kernel['grid'], launch=kernel['launch']))
                record = dict(scope=name, workload=group['workload'], classification='accepted-hand-tuned',
                    program=candidate['id'], binding='same-complete-operator-plan', kernels=binding,
                    source='accepted-original-source-snapshot', input_case=group['input_case'])
                references.append(record)
                row['references'].append(len(references) - 1)
        elif name in random:
            row['archived_pool'] = random[name]
            # A pool of successful experiments is not a delivered target list.
            row['delivery_provenance_status'] = 'requires-explicit-final-program-binding'
        else:
            matches = [item for item in neutral['unavailable'] if name.endswith(item.get('operator', '__missing__'))]
            row['current_source_status'] = matches or 'requires-current-source-probe'
        rows.append(row)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'scope-workloads.json').write_text(json.dumps(rows, indent=2, ensure_ascii=False))
    (output / 'hand-tuned-references.json').write_text(json.dumps(references, indent=2, ensure_ascii=False))
    baseline = dict(policy='anchor-guided-interfaces.v35', native_sha256='3402d3766c4820608d4cb7eb5448002dba5ef454de1da3c94f27a2c00eb480f3',
        cases=19, operator_plans=1305, final_kernel_plans=1434, references=29,
        source_manifest=dict(path=str(prior / 'CURRENT-SOURCE-MANIFEST.json'), sha256=sha(prior / 'CURRENT-SOURCE-MANIFEST.json')),
        archived_inputs=dict(path=str(prior / 'iteration14/suite.json'), sha256=sha(prior / 'iteration14/suite.json')),
        baseline_results=dict(path=str(prior / 'FINAL-RESULTS.json'), sha256=sha(prior / 'FINAL-RESULTS.json')))
    (output / 'baseline-manifest.json').write_text(json.dumps(baseline, indent=2))
    return dict(scopes=len(rows), frozen_inputs=sum(row['status'] == 'frozen-input' for row in rows),
                references=len(references), unresolved_entries=sum(row['status'] != 'frozen-input' for row in rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--review', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.workspace, args.review, args.output)))
