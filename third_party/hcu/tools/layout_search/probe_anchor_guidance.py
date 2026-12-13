#!/usr/bin/env python3
"""Native construction/inference/materialization checks, without GPU or model.

These synthetic probes check exact ordered mappings and integration. They are
not a substitute for per-workload final-TTGIR coverage of the real operators.
"""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from triton._C.libtriton import ir, hcu
    from triton.backends.hcu.layout_search.propagation import InferenceMemo, close_layout_candidates, derive_complete_plan
    context = ir.context()
    ir.load_dialects(context)
    hcu.load_dialects(context)
    args.output.mkdir(parents=True, exist_ok=False)
    records = []
    cases = [
        ('adjacent', 64, 1, 1, [2, 1, 4, 8, 16, 32], None),
        ('gray_zero', 32, 1, 1, [31, 15, 7, 0, 3, 1], None),
        ('seam_cycle', 2048, 4, 8, [4, 8, 16, 32, 128, 256], [2, 1]),
    ]
    for name, size, grain, waves, lane, registers in cases:
        payload = '%normalized' if name == 'adjacent' else '%x'
        reduction = f'''    %sum = "tt.reduce"(%x) <{{axis = 0 : i32}}> ({{
      ^bb0(%left: f32, %right: f32):
        %add = arith.addf %left, %right : f32
        tt.reduce.return %add : f32
    }}) : (tensor<{size}xf32, #l>) -> f32
    %s = tt.splat %sum : f32 -> tensor<{size}xf32, #l>
    %normalized = arith.addf %x, %s : tensor<{size}xf32, #l>
''' if name == 'adjacent' else ''
        text = f'''#l = #ttg.blocked<{{sizePerThread = [{grain}], threadsPerWarp = [64], warpsPerCTA = [{waves}], order = [0]}}>
module attributes {{"ttg.num-warps" = {waves} : i32, "ttg.num-ctas" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, "ttg.target" = "hip:gfx936"}} {{
  tt.func public @copy(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {{
    %r = tt.make_range {{start = 0 : i32, end = {size} : i32}} : tensor<{size}xi32, #l>
    %p = tt.splat %in : !tt.ptr<f32> -> tensor<{size}x!tt.ptr<f32>, #l>
    %a = tt.addptr %p, %r : tensor<{size}x!tt.ptr<f32>, #l>, tensor<{size}xi32, #l>
    %x = tt.load %a : tensor<{size}x!tt.ptr<f32>, #l>
{reduction}    tt.store %a, {payload} : tensor<{size}x!tt.ptr<f32>, #l>
    %b = tt.splat %out : !tt.ptr<f32> -> tensor<{size}x!tt.ptr<f32>, #l>
    %q = tt.addptr %b, %r : tensor<{size}x!tt.ptr<f32>, #l>, tensor<{size}xi32, #l>
    tt.store %q, {payload} : tensor<{size}x!tt.ptr<f32>, #l>
    tt.return
  }}
}}
'''
        source = args.output / (name + '.ttgir')
        source.write_text(text)
        module = ir.parse_mlir_module(str(source), context)
        module.context = context
        assert module.verify(), name
        catalog = json.loads(hcu.layout.analyze(module, 0))
        op = next(x for x in catalog['operations'] if x['name'] == 'tt.load')
        natural = op['results'][0]['encoding']
        proposals = json.loads(hcu.layout.guidance_session(module)(op['id'], 'result', 0, natural))
        matching = [x for x in proposals
                    if x['physical']['lane'] == [[n] for n in lane]
                    and (registers is None or x['physical']['register'] == [[n] for n in registers])]
        assert matching, (name, 'target ordered mapping absent', proposals)
        memo = InferenceMemo(hcu.layout.inference_session(module))
        seed = (op['id'], 'result', 0, matching[0]['encoding'])
        closure = close_layout_candidates(catalog, memo, domain_cap=None,
            additional_requests=[(seed, matching[0]['family'])])
        assert seed[3] in closure.port_domains[seed[:3]], name
        derived = derive_complete_plan(catalog, memo, seed)
        materialized = hcu.layout.materialize(module, json.dumps(derived.specification))
        materialized.context = context
        assert materialized.verify(), name
        (args.output / (name + '-materialized.ttgir')).write_text(materialized.str())
        records.append({'case': name, 'family': matching[0]['family'],
                        'local_target_present': True, 'native_inference_accepted': True,
                        'materialized_verified': True, 'final_operator_coverage': False,
                        'proposals': len(proposals)})
        if name == 'seam_cycle':
            # A long contiguous copy is not a pointwise fanout. The same
            # geometry must not unconditionally trigger every bit family.
            control = args.output / 'long-copy-control.ttgir'
            control.write_text(text.replace(
                f'    tt.store %q, %x : tensor<{size}x!tt.ptr<f32>, #l>\n', ''))
            plain = ir.parse_mlir_module(str(control), context)
            plain.context = context
            plain_catalog = json.loads(hcu.layout.analyze(plain, 0))
            load = next(x for x in plain_catalog['operations'] if x['name'] == 'tt.load')
            suggestions = json.loads(hcu.layout.guidance_session(plain)(
                load['id'], 'result', 0, load['results'][0]['encoding']))
            assert not any(x['family'].startswith('ordered-') for x in suggestions)
            assert not any(x['family'].startswith('ordered-')
                           for x in load['results'][0].get('candidates', ()))
            records.append({'case': 'long-copy-control', 'ordered_requests': 0,
                            'final_operator_coverage': False})
    # Two additions from the kept-axis reduction and terminal-projection
    # evidence. These check native construction/materialization, not GPU
    # correctness or a real operator coverage denominator.
    extra = [
        ('kept-axis-reduction', '''#p = #ttg.blocked<{sizePerThread=[1,4], threadsPerWarp=[8,8], warpsPerCTA=[2,1], order=[1,0]}>
module attributes {"ttg.num-warps"=2:i32,"ttg.num-ctas"=1:i32,"ttg.threads-per-warp"=64:i32,"ttg.target"="hip:gfx936"} {
tt.func public @kept() {
 %x = arith.constant dense<1.0> : tensor<32x32xf32, #p>
 %s = "tt.reduce"(%x) <{axis=0:i32}> ({
 ^bb0(%a:f32,%b:f32):
  %c = arith.addf %a,%b : f32
  tt.reduce.return %c : f32
 }) : (tensor<32x32xf32,#p>) -> tensor<32xf32,#ttg.slice<{dim=0,parent=#p}>>
 tt.return
}}
''', 'tt.reduce', 'operand', 0,
         [[0, 4], [0, 8], [1, 0], [2, 0], [4, 0], [8, 0]], [[0, 16]]),
        ('terminal-projection', '''#p = #ttg.blocked<{sizePerThread=[1,1],threadsPerWarp=[8,8],warpsPerCTA=[1,4],order=[0,1]}>
#s = #ttg.slice<{dim=0,parent=#p}>
module attributes {"ttg.num-warps"=4:i32,"ttg.num-ctas"=1:i32,"ttg.threads-per-warp"=64:i32,"ttg.target"="hip:gfx936"} {
tt.func public @terminal(%out:!tt.ptr<f32>) {
 %r = tt.make_range {start=0:i32,end=32:i32} : tensor<32xi32,#s>
 %p = tt.splat %out : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>,#s>
 %a = tt.addptr %p,%r : tensor<32x!tt.ptr<f32>,#s>,tensor<32xi32,#s>
 %x = arith.sitofp %r : tensor<32xi32,#s> to tensor<32xf32,#s>
 tt.store %a,%x : tensor<32x!tt.ptr<f32>,#s>
 tt.return
}}
''', 'tt.store', 'operand', 1, [[1], [2], [4], [0], [0], [0]], [[8], [16]]),
    ]
    for name, text, operation, side, index, lanes, warps in extra:
        source = args.output / (name + '.ttgir'); source.write_text(text)
        module = ir.parse_mlir_module(str(source), context); module.context = context
        assert module.verify(), name
        catalog = json.loads(hcu.layout.analyze(module, 0))
        op = next(op for op in catalog['operations'] if op['name'] == operation)
        port = op['operands' if side == 'operand' else 'results'][index]
        proposals = list(port.get('candidates', ()))
        proposals += json.loads(hcu.layout.guidance_session(module)(op['id'], side, index, port['encoding']))
        matching = [p for p in proposals if p['physical']['lane'] == lanes and p['physical']['warp'] == warps]
        assert matching, (name, 'directional target absent', proposals)
        memo = InferenceMemo(hcu.layout.inference_session(module))
        target = (op['id'], side, index, matching[0]['encoding'])
        close_layout_candidates(catalog, memo, domain_cap=None, additional_requests=[(target, matching[0]['family'])])
        derived = derive_complete_plan(catalog, memo, target)
        result = hcu.layout.materialize(module, json.dumps(derived.specification)); result.context = context
        assert result.verify(), name
        (args.output / (name + '-materialized.ttgir')).write_text(result.str())
        records.append({'case': name, 'family': matching[0]['family'], 'native_inference_accepted': True,
                        'materialized_verified': True, 'final_operator_coverage': False})
    (args.output / 'results.json').write_text(json.dumps(records, indent=2) + '\n')
    print(json.dumps(records))


if __name__ == '__main__':
    main()
