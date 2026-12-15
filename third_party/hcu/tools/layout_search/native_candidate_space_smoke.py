#!/usr/bin/env python3
"""Real-input JIT and native checks for the new geometry, provenance and constrained anchor candidates."""
import argparse
import json
from pathlib import Path
import torch
import triton
import triton.language as tl


@triton.jit
def matrix_kernel(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m = tl.arange(0, M)
    n = tl.arange(0, N)
    k = tl.arange(0, K)
    left = tl.load(a + m[:, None] * K + k[None, :])
    right = tl.load(b + k[:, None] * N + n[None, :])
    value = tl.dot(left, right)
    tl.store(c + m[:, None] * N + n[None, :], value)



@triton.jit
def matrix_reduction_kernel(a, b, c, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    m, n, k = tl.arange(0, M), tl.arange(0, N), tl.arange(0, K)
    left = tl.load(a + m[:, None] * K + k[None, :])
    right = tl.load(b + k[:, None] * N + n[None, :])
    value = tl.sum(tl.dot(left, right), axis=0)
    tl.store(c + n, value)


@triton.jit
def chained_reduction_kernel(a, b, c, d):
    m, n, k = tl.arange(0, 64), tl.arange(0, 16), tl.arange(0, 16)
    left = tl.load(a + m[:, None] * 16 + k[None, :])
    right = tl.load(b + k[:, None] * 64 + m[None, :])
    first = tl.dot(left, right).to(tl.float16)
    tail = tl.load(c + m[:, None] * 16 + n[None, :])
    result = tl.sum(tl.dot(first, tail), axis=0)
    tl.store(d + n, result)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=False)
    from triton.backends.hcu.layout_search.frontend import export_jit_specialization
    from triton.backends.hcu.layout_search.compiler import KernelCompiler
    from triton.backends.hcu.layout_search.native import baseline_materialization
    results = []
    for m, n, expected in ((128, 32, [4, 1]), (128, 128, [2, 2]),
                           (16, 128, [1, 4]), (128, 16, [4, 1]),
                           (16, 32, [2, 2]), (32, 16, [4, 1]), (32, 64, [2, 2])):
        directory = args.output / ('m%d-n%d' % (m, n))
        values = {'a': torch.zeros((m, 16), device='cuda', dtype=torch.float16),
                  'b': torch.zeros((16, n), device='cuda', dtype=torch.float16),
                  'c': torch.zeros((m, n), device='cuda', dtype=torch.float32), 'M': m, 'N': n, 'K': 16}
        exported = export_jit_specialization(matrix_kernel, values, (1,), directory / 'frontend',
            callsite='matmul', options={'num_warps': 4, 'matrix_instr_nonkdim': 16, 'num_stages': 1})
        compiler = KernelCompiler(exported.source.ttir, exported.source.options,
                                  candidate_cap=0, candidate_mode=True)
        catalog = compiler.catalog
        dot = next(op for op in catalog['operations'] if op['name'] == 'tt.dot')
        geometry = dot['results'][0]['matrix_geometry']
        assert geometry['warps_per_cta'] == expected, (m, n, geometry, expected)
        if (m, n) == (16, 32):
            legacy = KernelCompiler(exported.source.ttir, exported.source.options, candidate_cap=1)
            legacy_dot = next(op for op in legacy.catalog['operations'] if op['name'] == 'tt.dot')
            assert legacy_dot['results'][0]['matrix_geometry']['warps_per_cta'] == [4, 1]
            assert geometry['warps_per_cta'] != [4, 1], 'Candidate policy failed to improve useful warp coverage'
        observed = set()
        for seed in dot['results'][0]['candidates']:
            relation = json.loads(compiler.infer(dot['id'], 'result', 0, seed['encoding']))
            spec = baseline_materialization(catalog)
            replacements = {op['id']: op for op in relation['configurations']}
            spec['operations'] = [replacements.get(op['id'], op) for op in spec['operations']]
            spec['block_arguments'].update(relation.get('block_arguments', {}))
            module = compiler.hcu.layout.materialize(compiler.planning, json.dumps(spec)); module.context = compiler.context
            assert module.verify()
            derived = json.loads(compiler.hcu.layout.analyze(module, 1))
            changed = next(op for op in derived['operations'] if op['name'] == 'tt.dot')
            observed.add(tuple(changed['results'][0]['matrix_geometry']['warps_per_cta']))
        assert observed == ({(2, 2), (1, 4)} if (m, n) == (32, 64) else {tuple(expected)}), (m, n, observed)
        if (m, n) == (32, 64):
            assert {seed['family'] for seed in dot['results'][0]['candidates']} == {'baseline', 'mma-original-heuristic-tie'}
        assert not catalog['domain_truncated']
        assert not any(seed['family'] == 'other-anchor' for op in catalog['operations']
                       for port in op['operands'] + op['results'] for seed in port.get('candidates', ()))
        loads = [op for op in catalog['operations'] if op['semantic_roles'].get('load-value')]
        roots = {tuple(op['results'][0]['source_roots']) for op in loads}
        assert roots == {(0,), (1,)}, roots
        results.append({'shape': [m, n], 'warps_per_cta': geometry['warps_per_cta'],
                        'source_mma_geometries': sorted(observed), 'abi_load_roots': sorted(roots), 'passed': True})
    # The mutable late snapshot preserves the original full-pipeline heuristic and
    # source lineage across the normal pipeline, and can edit real LDS reads.
    late = KernelCompiler(exported.source.ttir, exported.source.options,
                          candidate_cap=0, candidate_mode=True, late_pipeline=True)
    late_dots = [op for op in late.catalog['operations'] if op['name'] == 'tt.dot']
    assert late_dots and all(op['lineage_ids'] for op in late_dots)
    assert late_dots[0]['results'][0]['matrix_geometry']['warps_per_cta'] == [1, 4]
    from triton.backends.hcu.layout_search.propagation import InferenceMemo, close_layout_candidates
    from triton.backends.hcu.layout_search.candidate_space import LocalCandidateSpace
    memo = InferenceMemo(late.infer); closure = close_layout_candidates(late.catalog, memo, domain_cap=None)
    late_plans = list(LocalCandidateSpace(late.catalog, closure, memo, late_pipeline=True).iter_specifications())
    assert late_plans
    for specification, _ in late_plans:
        assert late.materialize(specification).verify()
    results.append({'case': 'post-pipeline-source-anchors', 'proposals': len(late_plans),
                    'original_heuristic': [1, 4], 'source_lineage_preserved': True, 'passed': True})
    # A single dot followed by axis-0 reduction is not a chain-dot. It keeps
    # the square native heuristic plus one reduction-survivor alternative.
    values = {'a': torch.zeros((64, 16), device='cuda', dtype=torch.float16),
              'b': torch.zeros((16, 64), device='cuda', dtype=torch.float16),
              'c': torch.zeros((64,), device='cuda', dtype=torch.float32), 'M': 64, 'N': 64, 'K': 16}
    exported = export_jit_specialization(matrix_reduction_kernel, values, (1,), args.output / 'matrix-reduction',
        callsite='reduced-matmul', options={'num_warps': 4, 'matrix_instr_nonkdim': 16, 'num_stages': 1})
    reduced = KernelCompiler(exported.source.ttir, exported.source.options, candidate_cap=0, candidate_mode=True)
    dot = next(op for op in reduced.catalog['operations'] if op['name'] == 'tt.dot')
    assert dot['results'][0]['matrix_geometry']['warps_per_cta'] == [2, 2]
    seeds = dot['results'][0]['candidates']
    assert len(seeds) == 2, seeds
    assert {seed['family'] for seed in seeds} == {'baseline', 'reduction-mma-survivor'}
    results.append({'case': 'single-dot-reduction', 'balanced': [2, 2],
                    'source_candidates': len(seeds), 'passed': True})
    values = {'a': torch.zeros((64, 16), device='cuda', dtype=torch.float16),
              'b': torch.zeros((16, 64), device='cuda', dtype=torch.float16),
              'c': torch.zeros((64, 16), device='cuda', dtype=torch.float16),
              'd': torch.zeros((16,), device='cuda', dtype=torch.float32)}
    exported = export_jit_specialization(chained_reduction_kernel, values, (1,), args.output / 'chain-reduction',
        callsite='chain', options={'num_warps': 4, 'matrix_instr_nonkdim': 16, 'num_stages': 1})
    chained = KernelCompiler(exported.source.ttir, exported.source.options, candidate_cap=0, candidate_mode=True)
    dots = [op for op in chained.catalog['operations'] if op['name'] == 'tt.dot']
    assert len(dots) == 2
    assert all(len(op['results'][0]['candidates']) == 1 for op in dots)
    assert all(op['results'][0]['matrix_geometry']['warps_per_cta'] == [4, 1] for op in dots)
    results.append({'case': 'real-chain-dot', 'independent_mma_factors': False, 'passed': True})
    from triton.backends.hcu.layout_search.propagation import LayoutClosure
    from triton.backends.hcu.layout_search.candidate_space import LocalCandidateSpace
    text = """#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx936"} {
  tt.func public @while_fields(%x: tensor<256xf32, #b>) {
    %false = arith.constant false
    %r:2 = scf.while (%v = %x) : (tensor<256xf32, #b>) -> (tensor<256xf32, #b>, tensor<256xf32, #b>) {
      scf.condition(%false) %v, %v : tensor<256xf32, #b>, tensor<256xf32, #b>
    } do {
    ^bb0(%a: tensor<256xf32, #b>, %c: tensor<256xf32, #b>):
      scf.yield %a : tensor<256xf32, #b>
    }
    tt.return
  }
}
"""
    path = args.output / 'while.ttgir'; path.write_text(text)
    module = compiler.ir.parse_mlir_module(str(path), compiler.context); module.context = compiler.context
    assert module.verify()
    catalog = json.loads(compiler.hcu.layout.analyze(module, 0))
    loop = next(op for op in catalog['operations'] if op['name'] == 'scf.while')
    before = '#ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
    after = '#ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
    relations = [json.loads(compiler.hcu.layout.infer(module, loop['id'], side, index, encoding))
                 for side, index, encoding in (('before_arg', 0, before), ('after_arg', 1, after))]
    domains = {}
    for relation in relations:
        for config in relation['configurations']:
            for role, side in (('operands','operand'),('results','result')):
                for index, encoding in enumerate(config[role]):
                    if encoding is not None: domains.setdefault((config['id'],side,index),{})[encoding] = 'native-test'
    closure = LayoutClosure(domains, tuple(relations), False, 2, 0)
    space = LocalCandidateSpace(catalog, closure)
    assert len(catalog['layout_links']) == 3, catalog['layout_links']
    # The explicit inference/materialization API still supports independent
    # while channels. The candidate generator must not enumerate their product.
    assert len(list(space.iter_specifications())) == 1
    from triton.backends.hcu.layout_search.propagation import merge_linked_configuration
    specification = baseline_materialization(catalog)
    original = {op['id']: op for op in baseline_materialization(catalog)['operations']}
    assignments = {op['id']: op for op in specification['operations']}
    arguments = dict(specification['block_arguments'])
    for relation in relations:
        for proposed in relation['configurations']:
            merged = merge_linked_configuration(assignments[proposed['id']], proposed, original[proposed['id']])
            assert merged is not None
            assignments[proposed['id']] = merged
        for name, encoding in relation.get('block_arguments', {}).items():
            if encoding != arguments[name]: specification['block_arguments'][name] = encoding
    specification['operations'] = [assignments[op['id']] for op in specification['operations']]
    assert space.valid_links(specification)
    private = compiler.hcu.layout.materialize(module, json.dumps(specification)); private.context = compiler.context
    assert private.verify()
    final = json.loads(compiler.hcu.layout.analyze(private, 1))
    result = next(op for op in final['operations'] if op['name'] == 'scf.while')
    assert result['operands'][0]['encoding'] == before
    assert result['results'][1]['encoding'] == after
    results.append({'case':'while-independent-channels','before_arity':1,'after_arity':2,
                    'explicit_link_groups':3,'passed':True})
    from triton.backends.hcu.layout_search.native import memory_anchor_materialization
    index_text = """#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-warps" = 4 : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx936"} {
  tt.func public @indices(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #b>
    %a = tt.splat %in : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %b = tt.splat %out : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %p = tt.addptr %a, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    %q = tt.addptr %b, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    %x = tt.load %p : tensor<256x!tt.ptr<f32>, #b>
    %y = arith.mulf %x, %x : tensor<256xf32, #b>
    tt.store %q, %y : tensor<256x!tt.ptr<f32>, #b>
    tt.return
  }
}
"""
    path = args.output / 'indices.ttgir'; path.write_text(index_text)
    module = compiler.ir.parse_mlir_module(str(path), compiler.context); module.context = compiler.context
    catalog = json.loads(compiler.hcu.layout.analyze(module, 0))
    store = next(op for op in catalog['operations'] if op['name'] == 'tt.store')
    spec = memory_anchor_materialization(catalog, store['id'], after)
    private = compiler.hcu.layout.materialize(module, json.dumps(spec)); private.context = compiler.context
    assert private.verify()
    final = json.loads(compiler.hcu.layout.analyze(private, 1))
    names = [op['name'] for op in final['operations']]
    assert names.count('tt.make_range') == 2, names
    assert names.count('tt.load') == 1 and names.count('arith.mulf') == 1, names
    for op in final['operations']:
        if op['name'] == 'ttg.convert_layout':
            assert op['results'][0]['element_type'] == 'f32', op
    results.append({'case':'pure-index-rematerialization','integer_pointer_layout_moves':0,
                    'loads_not_duplicated':True,'float_arithmetic_not_duplicated':True,'passed':True})
    # Late TTGIR uses HCU buffers rather than tt.load/store. Their real value
    # decisions require exactly the same origin/certificate discipline; a
    # missing marker must not be excused by a global layout multiset match.
    from triton.backends.hcu.layout_search.audit import capture_expectations, audit_lowered_anchors
    buffer_text = index_text.replace(
        '%x = tt.load %p : tensor<256x!tt.ptr<f32>, #b>',
        '%x = hcug.buffer_load %in[%r] : tensor<256xf32, #b>').replace(
        'tt.store %q, %y : tensor<256x!tt.ptr<f32>, #b>',
        'hcug.buffer_store %y, %out[%r] : tensor<256xf32, #b>')
    path = args.output / 'buffer-origins.ttgir'; path.write_text(buffer_text)
    source = compiler.ir.parse_mlir_module(str(path), compiler.context); source.context = compiler.context
    catalog = json.loads(compiler.hcu.layout.analyze(source, 0))
    for name in ('hcug.buffer_load', 'hcug.buffer_store'):
        anchor = next(op for op in catalog['operations'] if op['name'] == name)
        spec = memory_anchor_materialization(catalog, anchor['id'], after)
        private = compiler.hcu.layout.materialize(source, json.dumps(spec)); private.context = compiler.context
        private = compiler.hcu.layout.cse_preserving_origins(private); private.context = compiler.context
        traced = json.loads(compiler.hcu.layout.analyze(private, 1))
        actual = [op for op in traced['operations'] if anchor['id'] in op['origin_ids'] and op['name'] == name]
        assert len(actual) == 1, (name, anchor['id'], actual)
        expected = capture_expectations(catalog, spec, traced)
        assert anchor['id'] in expected and audit_lowered_anchors(expected, traced).passed
        results.append({'case': name + '-decision-origin', 'exact_site_origin': True, 'passed': True})
    # Standard SSA CSE proves aliases. Fused origins must survive a real read
    # merge, but an intervening write must keep the reads distinct.
    old = "    %x = tt.load %p : tensor<256x!tt.ptr<f32>, #b>"
    reads = (old + ' loc("hcu.layout.origin.cse-a")\n' +
             "    %z = tt.load %p : tensor<256x!tt.ptr<f32>, #b> loc(\"hcu.layout.origin.cse-b\")")
    duplicated = index_text.replace(old, reads).replace('arith.mulf %x, %x', 'arith.mulf %x, %z')
    for barrier in (False, True):
        text = duplicated
        if barrier:
            text = text.replace('    %z = tt.load', '    tt.store %p, %x : tensor<256x!tt.ptr<f32>, #b>\n    %z = tt.load')
        path = args.output / ('cse-write-barrier.ttgir' if barrier else 'cse-read-alias.ttgir')
        path.write_text(text)
        source = compiler.ir.parse_mlir_module(str(path), compiler.context); source.context = compiler.context
        private = compiler.hcu.layout.cse_preserving_origins(source); private.context = compiler.context
        assert private.verify()
        assert '__hcu_layout_provenance_probe' not in private.str()
        traced = json.loads(compiler.hcu.layout.analyze(private, 1))
        reads = [op for op in traced['operations'] if op['name'] == 'tt.load']
        assert len(reads) == (2 if barrier else 1), reads
        if not barrier: assert {'cse-a', 'cse-b'} <= set(reads[0]['origin_ids'])
        results.append({'case': 'cse-write-barrier' if barrier else 'cse-proven-read-alias',
                        'read_count': len(reads), 'no_unproven_origin_fallback': True, 'passed': True})
    (args.output / 'results.json').write_text(json.dumps(results, indent=2))
    print(json.dumps({'passed': len(results), 'gpu_execution': False, 'model_called': False}))


if __name__ == '__main__': main()
