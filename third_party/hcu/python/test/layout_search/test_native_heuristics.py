"""Run selected H rules through the real Native candidate collection."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


ROWS = '''
module {
  tt.func public @sum_rows(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %rows = tt.make_range {start = 0 : i32, end = 4 : i32} : tensor<4xi32>
    %cols = tt.make_range {start = 0 : i32, end = 128 : i32} : tensor<128xi32>
    %stride = arith.constant dense<128> : tensor<4xi32>
    %r = arith.muli %rows, %stride : tensor<4xi32>
    %r1 = tt.expand_dims %r {axis = 1 : i32} : tensor<4xi32> -> tensor<4x1xi32>
    %c1 = tt.expand_dims %cols {axis = 0 : i32} : tensor<128xi32> -> tensor<1x128xi32>
    %r2 = tt.broadcast %r1 : tensor<4x1xi32> -> tensor<4x128xi32>
    %c2 = tt.broadcast %c1 : tensor<1x128xi32> -> tensor<4x128xi32>
    %offsets = arith.addi %r2, %c2 : tensor<4x128xi32>
    %p = tt.splat %src : !tt.ptr<f32> -> tensor<4x128x!tt.ptr<f32>>
    %ptr = tt.addptr %p, %offsets : tensor<4x128x!tt.ptr<f32>>, tensor<4x128xi32>
    %x = tt.load %ptr : tensor<4x128x!tt.ptr<f32>>
    %sum = "tt.reduce"(%x) <{axis = 1 : i32}> ({
    ^bb0(%a: f32, %b: f32):
      %s = arith.addf %a, %b : f32
      tt.reduce.return %s : f32
    }) : (tensor<4x128xf32>) -> tensor<4xf32>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<4x!tt.ptr<f32>>
    %out = tt.addptr %d, %rows : tensor<4x!tt.ptr<f32>>, tensor<4xi32>
    tt.store %out, %sum : tensor<4x!tt.ptr<f32>>
    tt.return
  }
}
'''


COPY = """
module {
  tt.func public @copy(%src: !tt.ptr<f32> {tt.divisibility = 16 : i32}, %dst: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %c = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>
    %stride = arith.constant dense<256> : tensor<32xi32>
    %r0 = arith.muli %r, %stride : tensor<32xi32>
    %r1 = tt.expand_dims %r0 {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %c1 = tt.expand_dims %c {axis = 0 : i32} : tensor<256xi32> -> tensor<1x256xi32>
    %r2 = tt.broadcast %r1 : tensor<32x1xi32> -> tensor<32x256xi32>
    %c2 = tt.broadcast %c1 : tensor<1x256xi32> -> tensor<32x256xi32>
    %off = arith.addi %r2, %c2 : tensor<32x256xi32>
    %s = tt.splat %src : !tt.ptr<f32> -> tensor<32x256x!tt.ptr<f32>>
    %d = tt.splat %dst : !tt.ptr<f32> -> tensor<32x256x!tt.ptr<f32>>
    %sp = tt.addptr %s, %off : tensor<32x256x!tt.ptr<f32>>, tensor<32x256xi32>
    %dp = tt.addptr %d, %off : tensor<32x256x!tt.ptr<f32>>, tensor<32x256xi32>
    %v = tt.load %sp : tensor<32x256x!tt.ptr<f32>>
    tt.store %dp, %v : tensor<32x256x!tt.ptr<f32>>
    tt.return
  }
}
"""
MATMUL = """
module {
  tt.func public @mm(%a: !tt.ptr<f16>, %b: !tt.ptr<f16>, %c: !tt.ptr<f32>) {
    %k = tt.make_range {start = 0 : i32, end = 2048 : i32} : tensor<2048xi32>
    %o = tt.make_range {start = 0 : i32, end = 16384 : i32} : tensor<16384xi32>
    %ap = tt.splat %a : !tt.ptr<f16> -> tensor<2048x!tt.ptr<f16>>
    %bp = tt.splat %b : !tt.ptr<f16> -> tensor<2048x!tt.ptr<f16>>
    %cp = tt.splat %c : !tt.ptr<f32> -> tensor<16384x!tt.ptr<f32>>
    %aa = tt.addptr %ap, %k : tensor<2048x!tt.ptr<f16>>, tensor<2048xi32>
    %bb = tt.addptr %bp, %k : tensor<2048x!tt.ptr<f16>>, tensor<2048xi32>
    %cc = tt.addptr %cp, %o : tensor<16384x!tt.ptr<f32>>, tensor<16384xi32>
    %av = tt.load %aa : tensor<2048x!tt.ptr<f16>>
    %bv = tt.load %bb : tensor<2048x!tt.ptr<f16>>
    %lhs = tt.reshape %av : tensor<2048xf16> -> tensor<128x16xf16>
    %rhs = tt.reshape %bv : tensor<2048xf16> -> tensor<16x128xf16>
    %acc = arith.constant dense<0.0> : tensor<128x128xf32>
    %dot = tt.dot %lhs, %rhs, %acc : tensor<128x16xf16> * tensor<16x128xf16> -> tensor<128x128xf32>
    %flat = tt.reshape %dot : tensor<128x128xf32> -> tensor<16384xf32>
    tt.store %cc, %flat : tensor<16384x!tt.ptr<f32>>
    tt.return
  }
}
"""

GATHER = COPY.replace(
    '@copy(%src:', '@gather(%indices: !tt.ptr<i32>, %src:').replace(
    '    %r0 = arith.muli %r, %stride : tensor<32xi32>',
    '''    %index_base = tt.splat %indices : !tt.ptr<i32> -> tensor<32x!tt.ptr<i32>>
    %index_ptr = tt.addptr %index_base, %r : tensor<32x!tt.ptr<i32>>, tensor<32xi32>
    %index = tt.load %index_ptr : tensor<32x!tt.ptr<i32>>
    %r0 = arith.muli %index, %stride : tensor<32xi32>''')

NARROW = COPY.replace('@copy', '@narrow').replace(
    '%dst: !tt.ptr<f32>', '%dst: !tt.ptr<bf16>').replace(
    'tt.splat %dst : !tt.ptr<f32> -> tensor<32x256x!tt.ptr<f32>>',
    'tt.splat %dst : !tt.ptr<bf16> -> tensor<32x256x!tt.ptr<bf16>>').replace(
    '    %dp = tt.addptr %d, %off : tensor<32x256x!tt.ptr<f32>>, tensor<32x256xi32>',
    '''    %outstride = arith.constant dense<32> : tensor<256xi32>
    %oc0 = arith.muli %c, %outstride : tensor<256xi32>
    %oc1 = tt.expand_dims %oc0 {axis = 0 : i32} : tensor<256xi32> -> tensor<1x256xi32>
    %oc2 = tt.broadcast %oc1 : tensor<1x256xi32> -> tensor<32x256xi32>
    %or1 = tt.expand_dims %r {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
    %or2 = tt.broadcast %or1 : tensor<32x1xi32> -> tensor<32x256xi32>
    %op = arith.addi %oc2, %or2 : tensor<32x256xi32>
    %dp = tt.addptr %d, %op : tensor<32x256x!tt.ptr<bf16>>, tensor<32x256xi32>''').replace(
    '    tt.store %dp, %v : tensor<32x256x!tt.ptr<f32>>',
    '''    %b = arith.truncf %v : tensor<32x256xf32> to tensor<32x256xbf16>
    tt.store %dp, %b : tensor<32x256x!tt.ptr<bf16>>''')


@unittest.skipUnless(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') == '1', 'Native compiler test is opt-in')
class NativeHeuristicTests(unittest.TestCase):
    def test_wave_balance_and_final_matrix_contract(self):
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        from triton.backends.hcu.layout_search.native import baseline_materialization

        narrow = MATMUL.replace('16384', '2048').replace('128x128xf32', '128x16xf32')
        narrow = narrow.replace('16x128xf16', '16x16xf16')
        narrow = narrow.replace('    %bp =', '    %j = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32>\n    %bp =')
        lines = narrow.splitlines()
        for index, line in enumerate(lines):
            if line.strip().startswith(('%bp =', '%bb =', '%bv =', '%rhs =')):
                lines[index] = line.replace('2048', '256').replace('%k', '%j')
        narrow = '\n'.join(lines)
        for ir, waves, expected in ((narrow, 4, [4, 1]), (MATMUL, 4, [2, 2]), (MATMUL, 2, [2, 1])):
            with self.subTest(partition=expected), TemporaryDirectory() as path:
                source = Path(path) / 'mm.ttir'
                source.write_text(ir)
                compiler = KernelCompiler(source, dict(num_warps=waves, matrix_instr_nonkdim=16))
                dot, = (op for op in compiler.catalog['operations'] if op['name'] == 'tt.dot')
                result_port = dot['results'][0]
                splits = [result_port['matrix_geometry']['warps_per_cta']]
                splits.extend(item['geometry']['warps_per_cta'] for item in result_port['candidates']
                              if item['family'] == 'mma-load-balanced')
                self.assertIn(expected, splits)
                self.assertTrue(all(port.get('instruction_operand') for port in dot['operands'][:2]))
                result = compiler.prepare_selected_ir(baseline_materialization(compiler.catalog))
                self.assertTrue(result['certificate']['passed'])
                self.assertNotIn('hcu.layout.frozen', result['final_ir'])

    def test_rules_use_the_common_verified_path(self):
        from triton.backends.hcu.layout_search.candidates import CandidateCollection, CandidateLimits
        from triton.backends.hcu.layout_search.compiler import file_sha256
        from triton.backends.hcu.layout_search.contracts import ArgumentBinding, KernelCall, OperatorGraph
        from triton.backends.hcu.layout_search.sources import KernelSource

        for name, ttir, wanted in (('copy', COPY, {'wave', 'memory', 'handoff'}),
                                   ('gather', GATHER, {'record'}),
                                   ('narrow', NARROW, {'handoff'}),
                                   ('rows', ROWS, {'collective'}),
                                   ('matmul', MATMUL, {'matrix'})):
            with self.subTest(kernel=name), TemporaryDirectory() as path:
                root = Path(path)
                source = root / (name + '.ttir')
                source.write_text(ttir)
                arity = 3 if name in ('matmul', 'gather') else 2
                arguments = tuple(ArgumentBinding(i, null_pointer=True) for i in range(arity))
                call = KernelCall('k0', file_sha256(source), (), (1, 1, 1), 'fixed', arguments=arguments)
                graph = OperatorGraph('fixture:' + name, (call,), (), ('k0',), ())
                kernel = KernelSource(source, dict(num_warps=4, num_stages=1, matrix_instr_nonkdim=16))
                limits = CandidateLimits(topologies=(4, 2), wall_time_seconds=420)
                with CandidateCollection(graph, {call.id: kernel}, root / 'candidates', limits) as collection:
                    plans = list(collection.iter_operator_plans())
                    self.assertEqual(collection.report['status'], 'complete')
                    self.assertEqual(collection.operator_rule_attribution(plans[0].id)['primary_rule']['id'], 'original')
                    self.assertTrue(collection.report['final_layout_verification_complete'])
                    counts = collection.report['rule_summary']['all_counts']
                    self.assertEqual(counts['unknown'], 0)
                    self.assertTrue(all(counts[rule] for rule in wanted), counts)
