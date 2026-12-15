"""Exhaust complete candidate pools, then compare archived physical layouts.

Each case runs in a fresh serial subprocess. Native verification covers every
generated kernel plan; reference access begins only after operator enumeration
and final-layout verification finish. No reference enters generation, no model
is imported, and no timing or GPU measurements are made.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import subprocess
import sys
import traceback


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def worker(case, output, heuristic_rules):
    from emit_candidate_ttgir import NoModelImports
    sys.meta_path.insert(0, NoModelImports())
    from triton._C import libtriton
    from triton.backends.hcu.layout_search import CandidateLimits, KernelSource, generate_layout_candidates
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    from triton.backends.hcu.layout_search.compiler import file_sha256
    from compare_layout_witness import compare, signatures
    from validate_operator_layout_repair import context, read_catalog

    output.mkdir(parents=True, exist_ok=False)
    graph = operator_graph_from_dict(case['input']['graph'])
    sources = {key: KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir'))
               for key, value in case['input']['sources'].items()}
    write(output / 'input.json', case['input'])
    status = dict(scope=case['scope'], case=case['case'], status='generating',
                  native_sha256=file_sha256(libtriton.__file__), model_called=False,
                  gpu_execution=False, input_provenance=case.get('input_provenance'))
    write(output / 'status.json', status)
    with generate_layout_candidates(graph, sources, output / 'candidates',
                                    CandidateLimits(heuristic_rules=heuristic_rules)) as collection:
        plans = list(collection.iter_operator_plans())
        report = collection.report
        status.update({key: report[key] for key in (
            'candidate_policy', 'discovery_complete', 'enumeration_exhausted', 'policy_complete',
            'preverification_candidates', 'native_accepted_candidates',
            'native_verification_complete', 'final_layout_verification_complete')})
        rules = report.get('rule_statistics', ())
        status.update(complete_operator_candidates=len(plans), kernel_candidates=len(collection.variants),
                      native_rejections=len(report['native_rejected_candidates']),
                      exact_equivalences=len(report['native_equivalent_candidates']),
                      large_pool=report.get('large_pool'),
                      operator_candidate_budget=report.get('operator_candidate_budget'),
                      construction=report.get('construction'),
                      reference_access_started=False)
        write(output / 'pool-freeze.json', status)
        if not all(status[key] for key in ('discovery_complete', 'policy_complete',
                                          'native_verification_complete', 'final_layout_verification_complete')):
            raise ValueError('Candidate pool is not completely enumerated and native verified')
        write(output / 'operator-plans.json', [asdict(plan) for plan in plans])

        # All reference reads are below the independent, complete pool freeze.
        ctx = context()
        targets = []
        for record in case['references']:
            if file_sha256(record['path']) != record['sha256']:
                raise ValueError('Historical reference SHA changed')
            target = signatures(read_catalog(record['path'], ctx))
            targets.append((record, target))
        signatures_by_plan = {}
        hits = []
        for record, target in targets:
            call = record['call']
            domain = {dict(plan.assignments)[call] for plan in plans}
            matched = {}
            best = None
            for ident in sorted(domain):
                variant = collection.variants[ident]
                if variant.options['num_warps'] != target['num_warps']:
                    continue
                certificate = variant.native_verification
                if ident not in signatures_by_plan:
                    path = Path(certificate['canonical_ttgir'])
                    if file_sha256(path) != certificate['canonical_sha256']:
                        raise ValueError('Native final IR changed after verification')
                    signatures_by_plan[ident] = signatures(read_catalog(path, ctx))
                actual = signatures_by_plan[ident]
                comparison = compare(target, actual)
                vacuous = (not target['physical'] and not actual['physical'] and
                           not target['unsupported'] and not actual['unsupported'] and
                           comparison['same_topology'] and variant.original_pipeline)
                comparison.update(plan_id=ident, layout_vacuous_original_call=vacuous,
                                  required_layout_contracts_satisfied=comparison['layout_match'] or vacuous)
                if best is None or (comparison['layout_match'], comparison['matched'], comparison['pointer_roots_match']) > \
                        (best['layout_match'], best['matched'], best['pointer_roots_match']):
                    best = comparison
                if comparison['required_layout_contracts_satisfied']:
                    matched[ident] = comparison
            hits.append(dict(reference=record, matches=matched, best=best))
            write(output / 'coverage.json', hits)
        # A complete operator witness must satisfy ALL calls simultaneously;
        # independent per-call hits alone do not prove operator coverage.
        programs = {}
        for row in hits:
            programs.setdefault(row['reference'].get('program', 'required'), []).append(row)
        complete_by_program = {}
        for program, required in programs.items():
            complete_by_program[program] = [plan.id for plan in plans if all(
                dict(plan.assignments)[row['reference']['call']] in row['matches'] for row in required)]
        complete = sorted({ident for values in complete_by_program.values() for ident in values})
        operator_covered = bool(programs) and all(complete_by_program.values())
        status.update(status='finished', reference_access_started=True,
                      reference_access_after_freeze=True, historical_references=len(hits),
                      covered_references=sum(bool(row['matches']) for row in hits),
                      layout_coverage_complete=all(row['matches'] for row in hits),
                      strict_roots_covered_references=sum(any(c['pointer_roots_match'] for c in row['matches'].values())
                                                          for row in hits),
                      complete_operator_layout_witnesses=complete,
                      complete_operator_layout_witnesses_by_program=complete_by_program,
                      complete_operator_layout_covered=operator_covered)
        write(output / 'status.json', status)
        print(json.dumps(status, ensure_ascii=False), flush=True)
        return 0 if status['layout_coverage_complete'] and operator_covered else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-index', type=int)
    from triton.backends.hcu.layout_search import CandidateLimits
    parser.add_argument('--heuristic-rules', default=','.join(CandidateLimits().heuristic_rules),
                        help='comma-separated wave,memory,record,collective,matrix,handoff,shared (empty for anchors only)')
    args = parser.parse_args()
    heuristic_rules = tuple(filter(None, args.heuristic_rules.split(',')))
    suite = json.loads(args.suite.read_text())
    if args.case_index is not None:
        try:
            return worker(suite[args.case_index], args.output, heuristic_rules)
        except Exception:
            traceback.print_exc()
            return 1
    args.output.mkdir(parents=True, exist_ok=False)
    results = []
    for index, case in enumerate(suite):
        output = args.output / str(index)
        command = [sys.executable, '-B', '-u', __file__,
            '--suite', str(args.suite), '--output', str(output), '--case-index', str(index)]
        command.extend(('--heuristic-rules', args.heuristic_rules))
        with (args.output / (str(index) + '.log')).open('w') as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
        (args.output / (str(index) + '.exit')).write_text(str(result.returncode) + '\n')
        status_path = output / 'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else dict(scope=case['scope'], case=case['case'])
        freeze = output / 'pool-freeze.json'
        if freeze.exists():
            status = dict(json.loads(freeze.read_text()), **status)
        status.update(worker_exit=result.returncode, output=str(output))
        results.append(status)
        write(args.output / 'summary.json', results)
        print(json.dumps(status, ensure_ascii=False), flush=True)
    return int(any(row['worker_exit'] for row in results))


if __name__ == '__main__':
    sys.exit(main())
