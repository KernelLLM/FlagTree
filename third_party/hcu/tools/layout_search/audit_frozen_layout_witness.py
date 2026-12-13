"""Re-audit saved final TTGIR without generating or lowering candidates.

This separates comparison/provenance repairs from source-policy changes. The
request identifies an already accepted frozen candidate and a hashed reference;
the original experiment is read-only. At most two cases are handled per batch.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def audit(case, output):
    from triton._C.libtriton import ir, hcu
    from triton._C import libtriton
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from compare_layout_witness import signatures, compare
    base = Path(case['frozen_directory'])
    variants = json.loads((base / 'variants.json').read_text())
    witness = variants[case['plan_id']]
    if witness['status'] != 'accepted' or not witness['certificate']['passed']:
        raise ValueError('Frozen final witness was not accepted')
    final = Path(witness['artifact_directory']) / 'final.ttgir'
    manifest = json.loads((final.parent / 'manifest.json').read_text())
    if sha(final) != manifest['files']['final.ttgir']:
        raise ValueError('Frozen final TTGIR identity changed')
    reference = Path(case['reference']['path'])
    if sha(reference) != case['reference']['sha256']:
        raise ValueError('Reference identity changed')
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    ctx = ir.context(); ir.load_dialects(ctx); backend.load_dialects(ctx)
    def catalog(path, name):
        module = ir.parse_mlir_module(str(path), ctx); module.context = ctx
        if not module.verify(): raise ValueError('Saved final TTGIR is invalid')
        cat = json.loads(hcu.layout.analyze(module, 1))
        (output / (name + '.json')).write_text(json.dumps(cat, indent=2) + '\n')
        return signatures(cat)
    target = catalog(reference, 'target-catalog')
    actual = catalog(final, 'candidate-catalog')
    comparison = compare(target, actual)
    rooted_differences = []
    for signature, count in (target['rooted'] - actual['rooted']).items():
        physical, address, data = json.loads(signature)
        alternatives = [dict(address_roots=a, data_roots=d, count=n)
                        for key, n in actual['rooted'].items()
                        for p, a, d in (json.loads(key),) if p == physical]
        rooted_differences.append(dict(target['records'][physical], count=count,
                                       address_roots=address, data_roots=data,
                                       actual_roots_for_same_layout=alternatives))
    result = dict(comparison, scope=case['scope'], unit=case.get('unit', 0),
                  frozen_plan_id=case['plan_id'], final_ttgir=str(final),
                  final_ttgir_sha256=sha(final), reference_sha256=sha(reference),
                  native_sha256=sha(libtriton.__file__),
                  comparator_sha256=sha(Path(__file__).with_name('compare_layout_witness.py')),
                  compiler_passes_run=False, candidates_generated=False,
                  gpu_execution=False, model_called=False,
                  rooted_differences=rooted_differences)
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if not 1 <= len(cases) <= 2: raise ValueError('Choose one or two frozen cases')
    from emit_candidate_ttgir import NoModelImports
    sys.meta_path.insert(0, NoModelImports())
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for i, case in enumerate(cases):
        directory = args.output / str(i); directory.mkdir()
        try:
            result = audit(case, directory)
        except Exception as error:
            result = dict(scope=case['scope'], error=type(error).__name__ + ': ' + str(error))
        results.append(result)
    (args.output / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps([{k:row.get(k) for k in ('scope', 'unit', 'layout_match',
                       'pointer_roots_match', 'matched', 'wanted', 'error')} for row in results]))
    return any('error' in row for row in results)


if __name__ == '__main__':
    raise SystemExit(main())
