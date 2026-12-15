"""Serial, selected-case final-TTGIR layout validation; no GPU or model.

Each case carries an original source graph and archived reference paths. The
complete source-policy pool is frozen before references are read. One failed
case never prevents subsequent cases from running. Counts are kernel-domain
counts unless the input supplies a real bound operator graph.
"""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temporary.replace(path)


def worker(request):
    from emit_candidate_ttgir import NoModelImports
    sys.meta_path.insert(0, NoModelImports())
    from triton.backends.hcu.layout_search import CandidateLimits, KernelSource, generate_layout_candidates
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    from triton.backends.hcu.layout_search.compiler import file_sha256
    from triton._C.libtriton import ir, hcu
    from triton._C import libtriton
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from compare_layout_witness import signatures, compare

    case = request['case']; directory = Path(request['output'])
    directory.mkdir(parents=True, exist_ok=False)
    raw = case['input']; write(directory / 'input.json', raw)
    graph = operator_graph_from_dict(raw['graph'])
    sources = {key: KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir'))
               for key, value in raw['sources'].items()}
    if set(sources) != {'entry'}:
        raise ValueError('This diagnostic expects an explicitly identified single kernel region')
    status = {'scope': case['scope'], 'case': case['case'], 'status': 'discovering',
              'native_sha256': file_sha256(libtriton.__file__), 'gpu_execution': False,
              'model_called': False, 'complete_operator_certificate': False}
    write(directory / 'status.json', status)
    limits = CandidateLimits(wall_time_seconds=21600)
    with generate_layout_candidates(graph, sources, directory / 'candidates', limits) as collection:
        plans = list(collection.iter_kernel_plans('entry'))
        status.update(status='frozen', candidate_policy=collection.report['candidate_policy'],
                      raw_candidates=len(plans), discovery_complete=collection.report['discovery_complete'],
                      enumeration_exhausted=all(source.id in collection.exhausted for source in sources.values()))
        write(directory / 'status.json', status)
        # Reference access starts only after independent pool construction.
        backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
        ctx = ir.context(); ir.load_dialects(ctx); backend.load_dialects(ctx)
        def catalog(path):
            module = ir.parse_mlir_module(str(path), ctx); module.context = ctx
            return json.loads(hcu.layout.analyze(module, 1))
        targets = []
        for reference in case['references']:
            path = Path(reference['path'])
            if file_sha256(path) != reference['sha256']:
                raise ValueError('Archived reference identity changed')
            cat = catalog(path)
            write(directory / 'references' / (reference['sha256'] + '.json'), cat)
            targets.append((reference, signatures(cat)))
        results = {}; finals = {}; rejected = []; best = {}; hits = {r['sha256']: [] for r, _ in targets}
        # Diagnostic witness ordering does not alter the already-frozen
        # candidate pool. Native layout evidence estimates matching endpoints;
        # unknown mappings are not excluded, and only FINAL IR proves a hit.
        spaces = {space.baseline['module_fingerprint']: space
                  for values in collection.spaces.values() for space, _, _ in values}
        native_maps = {}
        for fingerprint, space in spaces.items():
            evidence = {}
            for op in space.catalog['operations']:
                for p in (*op['operands'], *op['results']):
                    if not p.get('tensor'):
                        continue
                    for q in (p, *p.get('candidates', ())):
                        if 'physical' in q:
                            evidence[(tuple(p['shape']), q['encoding'])] = q['physical']
            for q in space.catalog.get('experience_requests', ()):
                op, side, index, encoding = q['request']
                p = space.graph.port(op, side, index)
                if q.get('physical') is not None:
                    evidence[(tuple(p['shape']), encoding)] = q['physical']
            native_maps[fingerprint] = evidence
        def key(plan):
            v = collection.variants[plan.id]
            topology = v.options['num_warps']
            score = 0
            space = spaces.get(v.specification['module_fingerprint'])
            if request.get('witness_only', True) and space is not None and any(t['num_warps'] == topology for _, t in targets):
                evidence = native_maps[v.specification['module_fingerprint']]
                choices = {o['id']: o for o in v.specification['operations']}
                cat = dict(space.catalog, operations=[])
                for op in space.catalog['operations']:
                    out = dict(op)
                    for role in ('operands', 'results'):
                        out[role] = []
                        for i, p in enumerate(op[role]):
                            q = dict(p)
                            encoding = choices.get(op['id'], {}).get(role, [None] * len(op[role]))[i]
                            if p.get('tensor') and encoding:
                                q['encoding'] = encoding
                                mapping = evidence.get((tuple(p['shape']), encoding))
                                if mapping is not None:
                                    q['physical'] = mapping
                                elif encoding != p['encoding']:
                                    q.pop('physical', None)
                            out[role].append(q)
                    cat['operations'].append(out)
                try:
                    estimate = signatures(cat)
                    score = max(compare(t, estimate)['matched'] for _, t in targets if t['num_warps'] == topology)
                except (ValueError, KeyError):
                    pass
            topology_mismatch = not any(t['num_warps'] == topology for _, t in targets)
            preferred = case.get('preferred_structural_modes', ())
            structural_mismatch = bool(preferred) and v.structural_mode not in preferred
            return (topology_mismatch, structural_mismatch, -score, json.dumps(v.options, sort_keys=True),
                    v.original_pipeline, v.late_pipeline, v.structural_mode, plan.id)
        ordering = sorted(plans, key=key)
        status.update(verification_mode='final-witness' if request.get('witness_only', True) else 'complete-final-pool')
        for ordinal, plan in enumerate(ordering, 1):
            result = collection.lower_ttgir_for_model(plan)
            results[plan.id] = result
            if result['status'] != 'accepted':
                rejected.append(plan.id)
            else:
                path = Path(result['artifact_directory']) / 'final.ttgir'
                cat = catalog(path)
                identity = (cat['num_warps'], cat['module_fingerprint'])
                duplicate = identity in finals
                finals.setdefault(identity, plan.id)
                write(directory / 'final-catalogs' / (plan.id + '.json'), cat)
                actual = signatures(cat)
                for reference, target in targets:
                    comparison = compare(target, actual)
                    proof_path = path.parent / 'structural-proof.json'
                    proof = json.loads(proof_path.read_text()) if proof_path.exists() else {}
                    comparison.update(plan_id=plan.id, final_ttgir=str(path),
                                      final_ttgir_sha256=file_sha256(path), duplicate_final_ir=duplicate,
                                      structural_mode=collection.variants[plan.id].structural_mode,
                                      structural_groups=len(proof.get('groups', ())))
                    digest = reference['sha256']
                    score = comparison['matched'], comparison['pointer_roots_match']
                    old = best.get(digest)
                    if old is None or score > (old['matched'], old['pointer_roots_match']):
                        best[digest] = comparison
                    if comparison['layout_match']:
                        hits[digest].append(comparison)
            status.update(status='lowering', lowered=ordinal, final_ir_classes=len(finals),
                          rejected=len(rejected), layout_hit_references=sum(bool(x) for x in hits.values()))
            write(directory / 'status.json', status)
            write(directory / 'coverage.json', {'best': best, 'hits': hits})
            preferred = case.get('preferred_structural_modes', ())
            witnessed = all(any(not preferred or (h['structural_mode'] in preferred and h['structural_groups'])
                                for h in entries) for entries in hits.values())
            if request.get('witness_only', True) and witnessed:
                break
        status.update(final_enumeration_exhausted=len(results) == len(plans),
                      complete_final_pool_count=len(finals) if len(results) == len(plans) else None)
        write(directory / 'variants.json', results)
        write(directory / 'coverage.json', {'best': best, 'hits': hits})
        status.update(status='finished', rejected_plans=rejected,
                      all_reference_layouts_match=all(hits.values()),
                      all_reference_pointer_roots_match=all(any(h['pointer_roots_match'] for h in matches)
                                                           for matches in hits.values()))
    write(directory / 'status.json', status)
    print(json.dumps(status, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--full-final-pool', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker(json.loads(args.worker.read_text())); return
    cases = json.loads(args.cases.read_text())
    if not 1 <= len(cases) <= 2:
        raise ValueError('Each diagnostic batch must select one or two representative cases')
    args.output.mkdir(parents=True, exist_ok=False)
    summaries = []
    for ordinal, case in enumerate(cases):
        directory = args.output / str(ordinal)
        request = args.output / (str(ordinal) + '.request.json')
        write(request, {'case': case, 'output': str(directory), 'witness_only': not args.full_final_pool})
        with request.with_suffix('.log').open('w') as log:
            result = subprocess.run([sys.executable, '-B', '-u', __file__, '--worker', str(request)],
                                    stdout=log, stderr=subprocess.STDOUT)
        request.with_suffix('.exit').write_text(str(result.returncode) + '\n')
        status = directory / 'status.json'
        row = json.loads(status.read_text()) if status.exists() else {'scope': case['scope'], 'case': case['case']}
        row['worker_exit'] = result.returncode
        row['output'] = str(directory)
        summaries.append(row); write(args.output / 'summary.json', summaries)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return int(any(r['worker_exit'] or r.get('status') != 'finished' for r in summaries))


if __name__ == '__main__':
    sys.exit(main())
