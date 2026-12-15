#!/usr/bin/env python3
"""Freeze a complete real operator pool and emit only final TTGIR.

Input is an exported graph/sources JSON, not a benchmark answer or a winner.
This tool neither reads manual references nor chooses/executes a candidate.
Exact-final-IR deduplication is conservative; physical reference comparison is
an independent offline step. All raw plans/rejections remain in the manifest.
"""
import argparse
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
import time


class NoModelImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(x in fullname for x in ('cost_model_ttgir', '.model_adapter', '.model_worker', '.persistent_model')):
            raise RuntimeError('TTGIR-only validation attempted to import a model: ' + fullname)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--topologies', default='1,2,4,8,16')
    args = parser.parse_args()
    os.environ['HIP_VISIBLE_DEVICES'] = ''; os.environ['ROCR_VISIBLE_DEVICES'] = ''
    sys.meta_path.insert(0, NoModelImports())
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_search import CandidateLimits, KernelSource, generate_layout_candidates
    from triton.backends.hcu.layout_search.candidates import write_record
    from triton.backends.hcu.layout_search.compiler import file_sha256
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    import triton
    from triton._C import libtriton

    raw = json.loads(args.input.read_text())
    graph = operator_graph_from_dict(raw['graph'])
    sources = {call: KernelSource(Path(item['ttir']), item['options'], item.get('source_stage', 'ttir'))
               for call, item in raw['sources'].items()}
    args.output.mkdir(parents=True, exist_ok=False)
    write_record(args.output / 'input.json', raw)
    begin = time.monotonic()
    records = {}; plans = []
    receipt = {'schema': 'hcu-candidate-ttgir-emission.v1', 'graph_id': graph.id,
        'triton': triton.__file__, 'native': libtriton.__file__, 'native_sha256': file_sha256(libtriton.__file__),
        'input_sha256': file_sha256(args.input), 'gpu_execution': False, 'model_called': False,
        'reference_labels_read': False, 'llvm_isa_hsaco_requested': False, 'status': 'generating'}
    write_record(args.output / 'status.json', receipt)
    limits = CandidateLimits(topologies=tuple(map(int, args.topologies.split(','))))
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
    with generate_layout_candidates(graph, sources, args.output / 'candidates', limits) as collection:
        # Exhaust and freeze the producer before doing any offline comparison.
        plans = list(collection.iter_operator_plans())
        receipt.update(status='lowering', raw_operator_plans=len(plans),
                       discovery_complete=collection.report['discovery_complete'],
                       policy_complete=collection.report.get('policy_complete', False),
                       enumeration_exhausted=collection.report['enumeration_exhausted'])
        write_record(args.output / 'status.json', receipt)
        ordered = tuple(dict.fromkeys(variant for plan in plans for _, variant in plan.assignments))
        for i, variant in enumerate(ordered):
            result = collection.lower_ttgir_for_model(collection.variants[variant].plan)
            record = {'variant_id': variant, **result}
            if result['status'] == 'accepted':
                root = Path(result['artifact_directory']); final = root / 'final.ttgir'
                if any((root / name).exists() for name in ('kernel.llir', 'kernel.amdgcn', 'kernel.hsaco')):
                    raise RuntimeError('Fresh TTGIR-only emission unexpectedly contains lower-stage artifacts')
                module = ir.parse_mlir_module(str(final), context); module.context = context
                if not module.verify(): raise RuntimeError('Final TTGIR failed verification')
                catalog = json.loads(hcu.layout.analyze(module, 1))
                write_record(args.output / 'final-catalogs' / (variant + '.json'), catalog)
                record.update(final_ttgir=str(final), final_ttgir_sha256=file_sha256(final),
                              final_module_fingerprint=catalog['module_fingerprint'],
                              num_warps=catalog['num_warps'])
            records[variant] = record
            write_record(args.output / 'variants.json', records)
            receipt.update(processed_kernel_variants=i+1, total_kernel_variants=len(ordered),
                           elapsed_seconds=time.monotonic()-begin)
            write_record(args.output / 'status.json', receipt)
        exact = {}; aliases = {}; rejected = []
        for plan in plans:
            if any(records[variant]['status'] != 'accepted' for _, variant in plan.assignments):
                rejected.append(plan.id); continue
            # Keep callsite multiplicity and ordering, not a set of kernel hits.
            signature = tuple((call, records[variant]['num_warps'], records[variant]['final_module_fingerprint'])
                              for call, variant in plan.assignments)
            if signature in exact: aliases[plan.id] = exact[signature]
            else: exact[signature] = plan.id
        receipt.update(status='complete' if receipt['discovery_complete'] and receipt['policy_complete'] else 'incomplete',
            accepted_operator_plans=len(plans)-len(rejected), exact_final_ir_operator_plans=len(exact),
            exact_final_ir_aliases=aliases, rejected_operator_plans=rejected,
            deduplication='exact final native module identity plus actual topology and ordered callsites',
            physical_reference_coverage='not_checked_by_this_tool', elapsed_seconds=time.monotonic()-begin)
        write_record(args.output / 'status.json', receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k not in {'exact_final_ir_aliases','rejected_operator_plans'}}))
    return receipt['status'] != 'complete'


if __name__ == '__main__': raise SystemExit(main())
