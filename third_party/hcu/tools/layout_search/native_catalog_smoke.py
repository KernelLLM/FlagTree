#!/usr/bin/env python3
"""Strict CPU-only test of the actual HCU MLIR layout-catalog binding."""
import argparse
import json
from pathlib import Path
import tempfile
import resource
import subprocess
import sys


def main():
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case', choices=('memory', 'scalar-reduction', 'structured-loop', 'coupled-mma', 'narrow-before-convert', 'byte-before-bitcast', 'reorder-view', 'linked-loop-fields'))
    args = parser.parse_args()
    if args.case is None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        tests = []
        for name in ('memory', 'scalar-reduction', 'structured-loop', 'coupled-mma', 'narrow-before-convert', 'byte-before-bitcast', 'reorder-view', 'linked-loop-fields'):
            output = args.output.with_name(args.output.stem + '.' + name + '.json')
            log = output.with_suffix('.log')
            with log.open('wb') as stream:
                try:
                    status = subprocess.run([sys.executable, '-B', __file__, '--case', name,
                                             '--output', str(output)], stdout=stream,
                                            stderr=subprocess.STDOUT, timeout=300).returncode
                except subprocess.TimeoutExpired:
                    status = 124
            print(json.dumps({'case': name, 'exit_code': status, 'log': str(log)}), flush=True)
            if status == 0:
                tests.extend(json.loads(output.read_text())['tests'])
            else:
                tests.append({'case': name, 'passed': False, 'exit_code': status, 'log': str(log)})
                print(log.read_text()[-1600:], flush=True)
        args.output.write_text(json.dumps({'schema': 'hcu-native-catalog-smoke.v1',
                                          'gpu_execution': False, 'tests': tests}, indent=2))
        raise SystemExit(0 if all(x['passed'] for x in tests) else 1)
    from triton._C.libtriton import ir, hcu
    from triton.backends.hcu.layout_search.native import (
        baseline_materialization, memory_anchor_materialization,
        scalar_reduction_materialization)
    if not hasattr(hcu, 'layout'):
        raise RuntimeError('The loaded native extension does not contain HCU layout planning')
    context = ir.context(); ir.load_dialects(context); hcu.load_dialects(context)
    prefix = '''#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx936"} {
'''
    memory = prefix + '''tt.func public @memory(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #b>
    %a = tt.splat %in : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %p = tt.addptr %a, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    %x = tt.load %p : tensor<256x!tt.ptr<f32>, #b>
    %b = tt.splat %out : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %q = tt.addptr %b, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    tt.store %q, %x : tensor<256x!tt.ptr<f32>, #b>
    tt.return
  }
}
'''
    reduction = prefix + '''tt.func public @reduction(%out: !tt.ptr<f32>) {
    %x = arith.constant dense<1.0> : tensor<256xf32, #b>
    %s = "tt.reduce"(%x) <{axis = 0 : i32}> ({
    ^bb0(%a: f32, %b0: f32):
      %v = arith.addf %a, %b0 : f32
      tt.reduce.return %v : f32
    }) : (tensor<256xf32, #b>) -> f32
    tt.store %out, %s : !tt.ptr<f32>
    tt.return
  }
}
'''
    reports = []
    with tempfile.TemporaryDirectory() as directory:
        for name, text in (('memory', memory), ('scalar-reduction', reduction)):
            if name != args.case: continue
            print(json.dumps({'checking': name}), flush=True)
            path = Path(directory) / (name + '.ttgir'); path.write_text(text)
            module = ir.parse_mlir_module(str(path), context); module.context = context
            assert module.verify(), name
            before = module.str()
            catalog = json.loads(hcu.layout.analyze(module, 64))
            assert module.str() == before, 'The catalog mutated the original IR'
            assert catalog['status'] == 'structural_catalog'
            assert catalog['requires_constraint_solving']
            ops = catalog['operations']
            if name == 'memory':
                stores = [op for op in ops if op['name'] == 'tt.store']
                assert len(stores) == 1 and not stores[0]['results']
                port = stores[0]['operands'][0]
                assert len(port['candidates']) > 1
                assert any(c['family'].startswith('blocked-') for c in port['candidates'])
                assert all(len(c['physical']['lane']) == 6 for c in port['candidates'])
                assert all(len(c['physical']['warp']) == 2 for c in port['candidates'])
            else:
                reduce = next(op for op in ops if op['name'] == 'tt.reduce')
                assert reduce['kind'] == 'reduction-input'
                assert not reduce['results'][0]['tensor']
                assert len(reduce['operands'][0]['candidates']) > 1
            baseline = hcu.layout.materialize(module, json.dumps(baseline_materialization(catalog)))
            baseline.context = context
            assert baseline.verify(), 'Baseline materialization failed'
            if name == 'memory':
                anchor = next(op for op in ops if op['name'] == 'tt.load')
                port = anchor['results'][0]
                encoding = next(c['encoding'] for c in port['candidates'] if c['encoding'] != port['encoding'])
                spec = memory_anchor_materialization(catalog, anchor['id'], encoding)
            else:
                anchor = next(op for op in ops if op['name'] == 'tt.reduce')
                port = anchor['operands'][0]
                encoding = next(c['encoding'] for c in port['candidates'] if c['encoding'] != port['encoding'])
                spec = scalar_reduction_materialization(catalog, anchor['id'], encoding)
            side = 'result' if name == 'memory' else 'operand'
            inferred = json.loads(hcu.layout.infer(module, anchor['id'], side, 0, encoding))
            by_id = {entry['id']: entry for entry in spec['operations']}
            for entry in inferred['configurations']:
                by_id[entry['id']] = entry
            spec['operations'] = list(by_id.values())
            spec['block_arguments'].update(inferred['block_arguments'])
            changed = hcu.layout.materialize(module, json.dumps(spec)); changed.context = context
            assert changed.verify(), 'Changed layout failed verification'
            assert module.str() == before, 'Materialization mutated its source'
            changed_catalog = json.loads(hcu.layout.analyze(changed, 64))
            changed_anchor = next(op for op in changed_catalog['operations'] if op['name'] == anchor['name'])
            selected_port = changed_anchor['results'][0] if name == 'memory' else changed_anchor['operands'][0]
            assert selected_port['encoding'] == encoding
            broken = baseline_materialization(catalog); broken['operations'].pop()
            try:
                hcu.layout.materialize(module, json.dumps(broken))
            except ValueError:
                pass
            else:
                raise AssertionError('Incomplete plan was accepted')
            foreign = baseline_materialization(catalog)
            foreign['module_fingerprint'] = '0' * 64
            try:
                hcu.layout.materialize(module, json.dumps(foreign))
            except ValueError:
                pass
            else:
                raise AssertionError('A foreign planning snapshot was accepted')
            reports.append({'case': name, 'passed': True, 'catalog': catalog,
                            'materialized_variant_verified': True})
    # Structured loop linkage is an atomic local configuration, not an
    # independently retagged iterarg/result/yield.
    loop_text = prefix + '''tt.func public @loop(%out: !tt.ptr<f32>) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 2 : index
    %step = arith.constant 1 : index
    %x = arith.constant dense<1.0> : tensor<256xf32, #b>
    %acc = scf.for %i = %lo to %hi step %step iter_args(%v = %x) -> (tensor<256xf32, #b>) {
      %next = arith.addf %v, %x : tensor<256xf32, #b>
      scf.yield %next : tensor<256xf32, #b>
    }
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #b>
    %p = tt.splat %out : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %q = tt.addptr %p, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    tt.store %q, %acc : tensor<256x!tt.ptr<f32>, #b>
    tt.return
  }
}
'''
    mma_text = '''#mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false, mmacLayout = 1}>
module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx936"} {
  tt.func public @matrix(%a: tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>>, %b0: tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>>, %c: tensor<64x64xf32, #mma>) {
    %result = tt.dot %a, %b0, %c : tensor<64x128xf16, #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>> * tensor<128x64xf16, #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 4}>> -> tensor<64x64xf32, #mma>
    tt.return
  }
}
'''
    with tempfile.TemporaryDirectory() as directory:
        for name, text, op_name in (('structured-loop', loop_text, 'scf.for'),
                                    ('coupled-mma', mma_text, 'tt.dot')):
            if name != args.case: continue
            print(json.dumps({'checking': name}), flush=True)
            path = Path(directory) / (name + '.ttgir'); path.write_text(text)
            module = ir.parse_mlir_module(str(path), context); module.context = context
            assert module.verify(), name
            catalog = json.loads(hcu.layout.analyze(module, 64))
            anchor = next(op for op in catalog['operations'] if op['name'] == op_name)
            if name == 'structured-loop':
                store = next(op for op in catalog['operations'] if op['name'] == 'tt.store')
                source = store['operands'][0]
                encoding = next(c['encoding'] for c in source['candidates'] if c['encoding'] != source['encoding'])
            else:
                source = anchor['results'][0]
                encoding = next(c['encoding'] for c in source['candidates']
                                if c['family'] == 'mma-warp-factorization' and c.get('encoding_kind') == 'mma'
                                and c['encoding'] != source['encoding'])
            inferred = json.loads(hcu.layout.infer(module, anchor['id'], 'result', 0, encoding))
            spec = baseline_materialization(catalog)
            mapping = {entry['id']: entry for entry in spec['operations']}
            for entry in inferred['configurations']: mapping[entry['id']] = entry
            spec['operations'] = list(mapping.values()); spec['block_arguments'].update(inferred['block_arguments'])
            changed = hcu.layout.materialize(module, json.dumps(spec)); changed.context = context
            assert changed.verify(), name
            if name == 'structured-loop':
                assert inferred['block_arguments']
                assert len(inferred['configurations']) == 2
            else:
                assert len(inferred['configurations'][0]['operands']) == 3
            reports.append({'case': name, 'passed': True, 'inferred_configuration': inferred,
                            'materialized_variant_verified': True})
    if args.case == 'linked-loop-fields':
        from triton.backends.hcu.layout_search.propagation import InferenceMemo, derive_complete_plan
        text = prefix + '''tt.func public @two_states(%out0: !tt.ptr<f32>, %out1: !tt.ptr<f32>) {
    %lo = arith.constant 0 : index
    %hi = arith.constant 2 : index
    %step = arith.constant 1 : index
    %x = arith.constant dense<1.0> : tensor<256xf32, #b>
    %y = arith.constant dense<2.0> : tensor<256xf32, #b>
    %acc:2 = scf.for %i = %lo to %hi step %step iter_args(%a = %x, %b0 = %y) -> (tensor<256xf32, #b>, tensor<256xf32, #b>) {
      %nexta = arith.addf %a, %x : tensor<256xf32, #b>
      %nextb = arith.addf %b0, %y : tensor<256xf32, #b>
      scf.yield %nexta, %nextb : tensor<256xf32, #b>, tensor<256xf32, #b>
    }
    %r = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #b>
    %p0 = tt.splat %out0 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %p1 = tt.splat %out1 : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
    %q0 = tt.addptr %p0, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    %q1 = tt.addptr %p1, %r : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
    tt.store %q0, %acc#0 : tensor<256x!tt.ptr<f32>, #b>
    tt.store %q1, %acc#1 : tensor<256x!tt.ptr<f32>, #b>
    tt.return
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'two-states.ttgir'; path.write_text(text)
            module = ir.parse_mlir_module(str(path), context); module.context = context
            assert module.verify()
            catalog = json.loads(hcu.layout.analyze(module, 16))
            adds = [op for op in catalog['operations'] if op['name'] == 'arith.addf']
            layouts = ['#ttg.blocked<{sizePerThread = [%d], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>' % width for width in (4, 8)]
            infer = InferenceMemo(lambda operation, side, index, encoding:
                hcu.layout.infer(module, operation, side, index, encoding))
            derived = derive_complete_plan(catalog, infer, (adds[0]['id'], 'result', 0, layouts[0]),
                additional_roots=((adds[1]['id'], 'result', 0, layouts[1]),))
            private = hcu.layout.materialize(module, json.dumps(derived.specification)); private.context = context
            assert private.verify()
            actual = json.loads(hcu.layout.analyze(private, 1))
            loop = next(op for op in actual['operations'] if op['name'] == 'scf.for')
            assert [port['encoding'] for port in loop['results']] == layouts, loop['results']
            reports.append({'case': 'linked-loop-fields', 'passed': True, 'independent_iterargs_merged': True})
    if args.case == 'reorder-view':
        from triton.backends.hcu.layout_search.propagation import InferenceMemo, derive_complete_plan
        # A full-reduce reorder view with different original ownership must
        # admit the producer's existing layout without a real layout convert.
        text = memory.replace('    %b = tt.splat',
            '    %view = tt.reshape %x allow_reorder : tensor<256xf32, #b> -> tensor<256xf32, #b>\n    %b = tt.splat')
        text = text.replace('tt.store %q, %x', 'tt.store %q, %view')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reorder.ttgir'; path.write_text(text)
            module = ir.parse_mlir_module(str(path), context); module.context = context
            assert module.verify()
            original = module.str()
            catalog = json.loads(hcu.layout.analyze(module, 64))
            view = next(op for op in catalog['operations'] if op['name'] == 'tt.reshape')
            requested = '#ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
            infer = InferenceMemo(lambda operation, side, index, encoding:
                hcu.layout.infer(module, operation, side, index, encoding))
            derived = derive_complete_plan(catalog, infer, (view['id'], 'result', 0, requested))
            private = hcu.layout.materialize(module, json.dumps(derived.specification)); private.context = context
            assert private.verify() and module.str() == original
            result = json.loads(hcu.layout.analyze(private, 1))
            assert not any(op['name'] == 'ttg.convert_layout' for op in result['operations'])
            reports.append({'case': 'reorder-view', 'passed': True, 'new_layout_moves': 0,
                            'original_module_unchanged': True})
    if args.case in ('narrow-before-convert', 'byte-before-bitcast'):
        other = '#other = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>\n'
        if args.case == 'narrow-before-convert':
            source_type, target_type, expected_bits = 'f32', 'f16', 16
            body = '''    %moved = ttg.convert_layout %x : tensor<256xf32, #b> -> tensor<256xf32, #other>
    %value = arith.truncf %moved : tensor<256xf32, #other> to tensor<256xf16, #other>
'''
        else:
            source_type, target_type, expected_bits = 'i8', 'f8E4M3FN', 8
            body = '''    %floating = tt.bitcast %x : tensor<256xi8, #b> -> tensor<256xf8E4M3FN, #b>
    %value = ttg.convert_layout %floating : tensor<256xf8E4M3FN, #b> -> tensor<256xf8E4M3FN, #other>
'''
        text = other + prefix + f'  tt.func public @width(%x: tensor<256x{source_type}, #b>, %out: !tt.ptr<{target_type}>) {{\n' + body
        text += f'''    %r = tt.make_range {{start = 0 : i32, end = 256 : i32}} : tensor<256xi32, #other>
    %p = tt.splat %out : !tt.ptr<{target_type}> -> tensor<256x!tt.ptr<{target_type}>, #other>
    %q = tt.addptr %p, %r : tensor<256x!tt.ptr<{target_type}>, #other>, tensor<256xi32, #other>
    tt.store %q, %value : tensor<256x!tt.ptr<{target_type}>, #other>
    tt.return
  }}
}}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'width.ttgir'; path.write_text(text)
            module = ir.parse_mlir_module(str(path), context); module.context = context
            assert module.verify()
            original = module.str()
            prepared = hcu.layout.prepare(module); prepared.context = context
            assert prepared.verify() and module.str() == original
            catalog = json.loads(hcu.layout.analyze(prepared, 1))
            conversions = [op for op in catalog['operations'] if op['name'] == 'ttg.convert_layout']
            assert conversions, 'The nontrivial source/destination ownership unexpectedly vanished'
            assert all(op['results'][0]['element_bits'] == expected_bits for op in conversions)
            if args.case == 'byte-before-bitcast':
                assert all(op['results'][0]['element_type'] == 'i8' for op in conversions)
            reports.append({'case': args.case, 'passed': True, 'conversion_bits': expected_bits,
                            'original_module_unchanged': True})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({'schema': 'hcu-native-catalog-smoke.v1',
                                      'gpu_execution': False, 'tests': reports}, indent=2))
    print(json.dumps({'passed': len(reports), 'gpu_execution': False, 'output': str(args.output)}))


if __name__ == '__main__': main()
