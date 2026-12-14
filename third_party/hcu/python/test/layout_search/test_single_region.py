"""Single-region contracts. Native cases need only the CPU HCU build."""
import copy
import importlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from _support import load_package, PACKAGE_NAME

load_package()
records = importlib.import_module(PACKAGE_NAME + '.candidate_records')
domains = importlib.import_module(PACKAGE_NAME + '.domains')
serde = importlib.import_module(PACKAGE_NAME + '.serde')
fields = importlib.import_module(PACKAGE_NAME + '.matrix_frontiers')
prop = importlib.import_module(PACKAGE_NAME + '.propagation')


class SingleRegionTests(unittest.TestCase):
    def test_supply_identity_survives_sparse_and_archived_plans(self):
        compiler = SimpleNamespace(catalog={'module_fingerprint': 'module'}, source_identity='source',
                                   options=SimpleNamespace(num_warps=4), compilation_identity='cc')
        base = dict(schema='test', module_fingerprint='module', num_warps=4, block_arguments={},
                    operations=[dict(id='op1', operands=['#a'], results=['#b'])])
        seen = {domains._typed_plan(compiler, base).id}
        for mode, encoding in [('factory', '#swizzle'), ('shared-no-phase@supply0', '#plain')]:
            spec = dict(base, dot_supply=dict(mode=mode, descriptors={'supply0': encoding}))
            plan = domains._typed_plan(compiler, spec)
            self.assertNotIn(plan.id, seen)
            seen.add(plan.id)
            delta = json.loads(json.dumps(records.verification_delta(base, spec)))
            self.assertEqual(records.expand_verification_delta(base, {}, delta), spec)
            encoded = json.loads(json.dumps(records.pack_candidate_record(plan, spec)))
            decoded = records.unpack_candidate_record(encoded)
            self.assertEqual(serde.kernel_plan_from_dict(decoded['plan']), plan)
            self.assertEqual(decoded['specification'], spec)
            self.assertEqual(domains._typed_plan(compiler, decoded['specification']).id, plan.id)

    def test_only_the_tied_field_receives_the_dot(self):
        def tensor(v):
            return dict(tensor=True, value_id=v, encoding='#B', shape=[32, 32])
        dot = dict(id='dot', name='tt.dot', kind='coupled-compute', operands=[],
                   results=[dict(tensor('d'), matrix_geometry={'rank': 2}, encoding='#M')],
                   semantic_roles={'mma-result': [dict(side='result', index=0)]})
        loop = dict(id='loop', name='scf.for', kind='boundary', operands=[], results=[tensor('x'), tensor('y')])
        graph = prop.GraphIndex(dict(operations=[dot, loop], control_dataflow=[('d', 'y')]))
        pins = [('loop', 'result', i, '#M') for i in range(2)]
        memo = SimpleNamespace(cache=dict.fromkeys(pins))
        self.assertEqual(list(fields.matrix_fields(graph, ['matrix'], memo)), [('dot', pins[1], 'scf.for')])
        self.assertFalse(list(fields.matrix_fields(graph, ['memory'], memo)))
        memo.cache.clear()
        self.assertFalse(list(fields.matrix_fields(graph, ['matrix'], memo)))


_MATRIX = """
module {
  tt.func public @dot(%a: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                      %b: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                      %out: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
    %r = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
    %i = tt.reshape %r : tensor<1024xi32> -> tensor<32x32xi32>
    %pa = tt.splat %a : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %pb = tt.splat %b : !tt.ptr<f16> -> tensor<32x32x!tt.ptr<f16>>
    %aa = tt.addptr %pa, %i : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %bb = tt.addptr %pb, %i : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
    %a0 = tt.load %aa : tensor<32x32x!tt.ptr<f16>>
    %b0 = tt.load %bb : tensor<32x32x!tt.ptr<f16>>
    %acc = arith.constant dense<0.0> : tensor<32x32xf32>
    %d = tt.dot %a0, %b0, %acc : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
    %v = "tt.reduce"(%d) <{axis = 1 : i32}> ({
    ^bb0(%x: f32, %y: f32):
      %s = arith.addf %x, %y : f32
      tt.reduce.return %s : f32
    }) : (tensor<32x32xf32>) -> tensor<32xf32>
    %j = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
    %p = tt.splat %out : !tt.ptr<f32> -> tensor<32x!tt.ptr<f32>>
    %q = tt.addptr %p, %j : tensor<32x!tt.ptr<f32>>, tensor<32xi32>
    tt.store %q, %v : tensor<32x!tt.ptr<f32>>
    tt.return
  }
}
"""


@unittest.skipUnless(os.getenv('HCU_LAYOUT_NATIVE_TESTS') == '1', 'requires matching HCU compiler')
class NativeSingleRegionTests(unittest.TestCase):
    def test_projection_and_sealed_supply(self):
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        from triton.backends.hcu.layout_search.candidate_discovery import discover_closure
        from triton.backends.hcu.layout_search.candidate_space import LocalCandidateSpace
        from triton.backends.hcu.layout_search.dot_supply import plan_supplies

        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'dot.ttir'
            path.write_text(_MATRIX)
            cc = KernelCompiler(path, {'num_warps': 4}, candidate_mode=True, candidate_cap=0)
            catalog = copy.deepcopy(cc.catalog)
            catalog['candidate_stage'] = dict(source='test', snapshot='early', topology=4, representation='identity')
            closure, memo, _ = discover_closure(catalog, cc.infer, 200000, guide=cc.guide)
            self.assertFalse(closure.truncated)
            space = LocalCandidateSpace(catalog, closure, memo)
            dot, = [op for op in catalog['operations'] if op['name'] == 'tt.dot']
            reduce, = [op for op in catalog['operations'] if op['name'] == 'tt.reduce']
            parent = dot['results'][0]['encoding']
            key = (reduce['id'], 'operand', 0, parent)
            self.assertIn((dot['id'], key, 'tt.reduce'), catalog['matrix_fields'])
            self.assertTrue(memo.cache[key]['survivor_physical'])
            self.assertTrue(any(p.reason == 'matrix-survivor-projection' for p in space.heuristic_proposals))
            self.assertTrue(any('matrix-field' in family for _, family in space.iter_specifications()))
            routes = plan_supplies(cc, space.baseline)
            self.assertTrue(any(r['mode'] == 'factory' for r in routes))
            route = next(r for r in routes if r['mode'].startswith('shared-no-phase'))
            spec = dict(space.baseline, dot_supply=route)
            prepared = cc.prepare_selected_ir(spec)
            self.assertEqual(prepared['certificate']['shared_allocations'], route['descriptors'])
            self.assertTrue(prepared['certificate']['passed'])
            # The exact file consumed by continuation must have the original
            # two-dimensional MFMA geometry after text round trip.
            final = path.with_suffix('.ttgir')
            final.write_text(prepared['final_ir'])
            module = cc.ir.parse_mlir_module(str(final), cc.context)
            module.context = cc.context
            facts = json.loads(cc.hcu.layout.facts(module))
            actual, = [op for op in facts['operations'] if op['name'] == 'tt.dot']
            self.assertEqual(actual['results'][0]['matrix_geometry']['tiles_per_warp'], [1, 1])
            self.assertIn('amdgpu_kernel', cc.backend.make_llir(module, prepared['metadata'], cc.options,
                                                                _layout_candidate=True))
            bad = copy.deepcopy(spec)
            bad['dot_supply']['descriptors']['supply0'] = '#unrelated'
            with self.assertRaises(ValueError):
                cc.materialize(bad)
