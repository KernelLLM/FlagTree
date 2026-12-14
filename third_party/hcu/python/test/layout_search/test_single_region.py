"""Single-region contracts. Native cases need only the CPU HCU build."""
import copy
import importlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from _support import load_package, PACKAGE_NAME

load_package()
records = importlib.import_module(PACKAGE_NAME + '.candidate_records')
domains = importlib.import_module(PACKAGE_NAME + '.domains')
serde = importlib.import_module(PACKAGE_NAME + '.serde')
fields = importlib.import_module(PACKAGE_NAME + '.matrix_frontiers')
prop = importlib.import_module(PACKAGE_NAME + '.propagation')
supply = importlib.import_module(PACKAGE_NAME + '.dot_supply')


class SingleRegionTests(unittest.TestCase):
    def test_supply_proofs_are_local_to_their_edge(self):
        groups = {'supply1': {'dot_origins': ['op3']},
                  'supply2': {'dot_origins': ['op6']},
                  'supply3': {'dot_origins': ['op6']}}
        choices = supply._supply_sets(groups, 4)
        self.assertEqual(set(choices), {('supply1',), ('supply2',), ('supply3',),
                                       ('supply2', 'supply3'), tuple(groups)})
        # One invalid/ambiguous edge cannot suppress the other proof.
        api = SimpleNamespace(project_dot_supplies=lambda module: 2)
        cc = SimpleNamespace(materialize=lambda spec: object(), catalog={'operations': []},
                             hcu=SimpleNamespace(layout=api))
        a = dict(origins=['supply0'], old_encoding='#A')
        b = dict(origins=['supply1'], old_encoding='#B')
        for rows in ([b], [a, a, b]):
            with patch.object(supply, '_refine', side_effect=lambda c, m, mode:
                              (None, rows if mode == 'shared-interface-potential' else [])):
                self.assertEqual(supply.plan_supplies(cc, {}),
                                 [dict(mode='factory', descriptors={'supply1': '#B'})])

    def test_supply_identity_survives_sparse_and_archived_plans(self):
        compiler = SimpleNamespace(catalog={'module_fingerprint': 'module'}, source_identity='source',
                                   options=SimpleNamespace(num_warps=4), compilation_identity='cc')
        base = dict(schema='test', module_fingerprint='module', num_warps=4, block_arguments={},
                    operations=[dict(id='op1', operands=['#a'], results=['#b'])])
        seen = {domains._typed_plan(compiler, base).id}
        for mode, descriptors in [('factory', {'supply0': '#swizzle'}),
                                  ('factory', {'supply1': '#swizzle'}),
                                  ('factory', {'supply0': '#swizzle', 'supply1': '#swizzle'}),
                                  ('shared-no-phase@supply0', {'supply0': '#plain'})]:
            spec = dict(base, dot_supply=dict(mode=mode, descriptors=descriptors))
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
    def test_buffer_atomic_replacement_keeps_both_anchors(self):
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        from triton.backends.hcu.layout_search.native import baseline_materialization

        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
                'AMDGCN_USE_BUFFER_OPS': '1', 'AMDGCN_USE_BUFFER_ATOMICS': '1'}):
            path = Path(root) / 'atomic.ttir'
            path.write_text('''
            module {
              tt.func public @add(%x: !tt.ptr<i32> {tt.pointer_range = 32 : i32}) {
                %i = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
                %p = tt.splat %x : !tt.ptr<i32> -> tensor<512x!tt.ptr<i32>>
                %q = tt.addptr %p, %i : tensor<512x!tt.ptr<i32>>, tensor<512xi32>
                %old = tt.atomic_rmw add, relaxed, gpu, %q, %i : (tensor<512x!tt.ptr<i32>>, tensor<512xi32>) -> tensor<512xi32>
                tt.return
              }
            }''')
            cc = KernelCompiler(path, candidate_mode=True, candidate_cap=0)
            prepared = cc.prepare_selected_ir(baseline_materialization(cc.catalog))
            self.assertIn('hcug.buffer_atomic_rmw', prepared['final_ir'])
            self.assertEqual({d['role'] for d in prepared['certificate']['decisions']
                              if d['kind'] == 'hcug.buffer_atomic_rmw'}, {'atomic-value', 'atomic-result'})

    def test_staged_load_feeds_dot_without_a_second_lds_tile(self):
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        from triton.backends.hcu.layout_search.native import baseline_materialization

        # Separate row/column address expressions preserve the contiguous
        # dimension of each operand. Flattening via reshape can cause the
        # scheduler to filter both small-vector loads out of the pipeline.
        text = """
        module {
          tt.func public @loop(%x: !tt.ptr<f16> {tt.divisibility = 16 : i32},
                               %y: !tt.ptr<f32> {tt.divisibility = 16 : i32}) {
            %d = arith.constant dense<0.0> : tensor<32x32xf32>
            %n = arith.constant dense<32> : tensor<1x32xi32>
            %m = arith.constant dense<32> : tensor<32x1xi32>
            %i = tt.make_range {start = 0 : i32, end = 32 : i32} : tensor<32xi32>
            %row = tt.expand_dims %i {axis = 1 : i32} : tensor<32xi32> -> tensor<32x1xi32>
            %ra = arith.muli %row, %m : tensor<32x1xi32>
            %a = tt.splat %x : !tt.ptr<f16> -> tensor<32x1x!tt.ptr<f16>>
            %ap = tt.addptr %a, %ra : tensor<32x1x!tt.ptr<f16>>, tensor<32x1xi32>
            %col = tt.expand_dims %i {axis = 0 : i32} : tensor<32xi32> -> tensor<1x32xi32>
            %at = tt.broadcast %ap : tensor<32x1x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
            %cs = tt.broadcast %col : tensor<1x32xi32> -> tensor<32x32xi32>
            %aa = tt.addptr %at, %cs : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
            %zero = arith.constant 0 : i32
            %one = arith.constant 1 : i32
            %end = arith.constant 8 : i32
            %size = arith.constant 1024 : i32
            %out = scf.for %iv = %zero to %end step %one iter_args(%c = %d) -> (tensor<32x32xf32>) : i32 {
              %off = arith.muli %iv, %size : i32
              %s = tt.splat %off : i32 -> tensor<32x32xi32>
              %pa = tt.addptr %aa, %s : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
              %a0 = tt.load %pa : tensor<32x32x!tt.ptr<f16>>
              %rb = arith.muli %col, %n : tensor<1x32xi32>
              %b = tt.splat %x : !tt.ptr<f16> -> tensor<1x32x!tt.ptr<f16>>
              %bp = tt.addptr %b, %rb : tensor<1x32x!tt.ptr<f16>>, tensor<1x32xi32>
              %bt = tt.broadcast %bp : tensor<1x32x!tt.ptr<f16>> -> tensor<32x32x!tt.ptr<f16>>
              %rs = tt.broadcast %row : tensor<32x1xi32> -> tensor<32x32xi32>
              %bb = tt.addptr %bt, %rs : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
              %pb = tt.addptr %bb, %s : tensor<32x32x!tt.ptr<f16>>, tensor<32x32xi32>
              %b0 = tt.load %pb : tensor<32x32x!tt.ptr<f16>>
              %r = tt.dot %a0, %b0, %c : tensor<32x32xf16> * tensor<32x32xf16> -> tensor<32x32xf32>
              scf.yield %r : tensor<32x32xf32>
            }
            %yp = tt.splat %y : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>>
            %yr = tt.addptr %yp, %ra : tensor<32x1x!tt.ptr<f32>>, tensor<32x1xi32>
            %yt = tt.broadcast %yr : tensor<32x1x!tt.ptr<f32>> -> tensor<32x32x!tt.ptr<f32>>
            %q = tt.addptr %yt, %cs : tensor<32x32x!tt.ptr<f32>>, tensor<32x32xi32>
            tt.store %q, %out : tensor<32x32x!tt.ptr<f32>>
            tt.return
          }
        }
        """
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {
                'AMDGCN_USE_BUFFER_OPS': '0', 'TRITON_HIP_USE_ASYNC_COPY': '0'}):
            path = Path(root) / 'loop.ttir'
            path.write_text(text)
            cc = KernelCompiler(path, {'num_stages': 3, 'num_warps': 4}, candidate_mode=True, candidate_cap=0)
            base = baseline_materialization(cc.catalog)
            routes = [r for r in supply.plan_supplies(cc, base) if r['mode'] == 'factory']
            self.assertEqual(len(routes), 3)
            for spec in [base, *(dict(base, dot_supply=r) for r in routes)]:
                with self.subTest(route=spec.get('dot_supply')):
                    prepared = cc.prepare_selected_ir(spec)
                    text = prepared['final_ir']
                    self.assertTrue(prepared['certificate']['passed'])
                    self.assertNotIn('hcu.layout.pipeline_read', text)
                    self.assertIn('ttg.memdesc_index', text)
                    self.assertEqual(text.count('ttg.local_alloc '), 2)
                    reads = [line for line in text.splitlines() if 'ttg.local_load ' in line]
                    self.assertTrue(reads and all('#ttg.dot_op' in line for line in reads))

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
            factories = [r for r in routes if r['mode'] == 'factory']
            self.assertEqual({tuple(sorted(r['descriptors'])) for r in factories},
                             {('supply0',), ('supply1',), ('supply0', 'supply1')})
            for r in factories:
                with self.subTest(route=r):
                    selected = dict(space.baseline, dot_supply=r)
                    m = cc.materialize(selected)
                    self.assertEqual(m.str().count('ttg.local_alloc '), len(r['descriptors']))
                    verified = cc.prepare_selected_ir(selected)
                    self.assertEqual(verified['certificate']['shared_allocations'], r['descriptors'])
            bad_edge = dict(mode='factory', descriptors={'supply2': '#invalid'})
            with self.assertRaises(ValueError):
                cc.materialize(dict(space.baseline, dot_supply=bad_edge))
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
