#!/usr/bin/env python3
"""Freeze the requested evidence scope without inventing complete call graphs.

Operator names occur only in this offline validation scope, never in production
candidate rules. Ledger observations are not an established strict denominator.
"""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

RANDOM_SCOPES = frozenset('''
attn/combine_topk_swa_indices
attn/compute_global_topk_indices_and_lens
attn/top_k_per_row_decode
attn/top_k_per_row_prefill
linear_attn/chunk_gdn2
linear_attn/mean_pooling
linear_attn/parallel_attn_bwd_preprocess
linear_attn/rwkv_ka_fusion
linear_attn/rwkv_mm_sparsity
mhc/qwen4_hc_inject_combine
mhc/hc_head_fused_kernel
mhc/hc_split_sinkhorn
mhc/mhc_bwd
mhc/mhc_post
cache_misc/reshape_and_cache
cache_misc/reshape_and_cache_flash
cache_misc/concat_and_cache_mla
cache_misc/cp_gather_indexer_k_quant_cache
cache_misc/dequantize_and_gather_k_cache
cache_misc/indexer_k_quant_and_cache
cache_misc/pack_seq_triton
'''.split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ledger', type=Path, required=True)
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--graphs', type=Path, help='explicit record_id to complete graph input map')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    graphs = json.loads(args.graphs.read_text()) if args.graphs else {}
    counts = Counter()
    scopes = Counter()
    sources = {}
    seen = set()
    ledger_hash = hashlib.sha256()
    with args.ledger.open('rb') as stream, (args.output / 'observations.jsonl').open('w') as output:
        for line in stream:
            ledger_hash.update(line)
            row = json.loads(line)
            corpus, scope = row['corpus'], row['scope']
            if corpus != 'hard81-new' and not (corpus == 'random-layout' and scope in RANDOM_SCOPES):
                continue
            record_id = row['record_id']
            if record_id in seen: raise ValueError('Duplicate ledger record: ' + record_id)
            seen.add(record_id)
            path = args.workspace / corpus / row['source']
            if path not in sources:
                sources[path] = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            source_match = sources[path] == row['source_sha256']
            graph = graphs.get(record_id)
            status = 'ready' if graph and source_match else (
                'source_identity_mismatch' if not source_match else 'complete_operator_graph_missing')
            ir = [dict(version=v.get('version'), launch=v.get('launch'), grid=v.get('grid'),
                       references=[x for x in v.get('ir', ()) if x.get('stage') == 'ttir'])
                  for v in row.get('saved_versions', ())]
            entry = dict(record_id=record_id, corpus=corpus, scope=scope,
                source=row['source'], pointer=row.get('pointer'),
                source_sha256=row['source_sha256'], source_identity_verified=source_match,
                workload_label=row.get('workload_label'), descriptor=row.get('descriptor'),
                saved_status=row.get('saved_status'), input=graph, status=status,
                saved_ttir=ir, strict_reference_set=row.get('strict_reference_set'),
                outstanding=row.get('outstanding'), operator_hit=None,
                complete_candidate_count=None)
            output.write(json.dumps(entry, sort_keys=True) + '\n')
            counts[status] += 1
            scopes[corpus + '/' + scope] += 1
    unknown = set(graphs) - seen
    if unknown: raise ValueError('Graph mapping contains out-of-scope records: ' + repr(sorted(unknown)))
    missing_random = RANDOM_SCOPES - {s.removeprefix('random-layout/') for s in scopes if s.startswith('random-layout/')}
    summary = dict(schema='hcu-experience-validation-manifest.v1', ledger_sha256=ledger_hash.hexdigest(),
        observations=len(seen), scopes=dict(sorted(scopes.items())), statuses=dict(counts),
        missing_random_scopes=sorted(missing_random), strict_denominator_established=False,
        candidate_tests_run=False, gpu_execution=False, model_called=False)
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps({k: v for k, v in summary.items() if k != 'scopes'}))


if __name__ == '__main__':
    main()
