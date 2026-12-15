"""Exercise the cached native path against independently verified legacy IR."""
import copy
import importlib
import json
import os
from pathlib import Path
import tempfile
import unittest

from _support import PACKAGE_NAME, load_package

load_package()
native = importlib.import_module(PACKAGE_NAME + '.native')
records = importlib.import_module(PACKAGE_NAME + '.candidate_records')


@unittest.skipUnless(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') == '1',
                     'requires the selected private native build')
class MaterializationSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from triton._C.libtriton import ir, hcu
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        cls.ir, cls.hcu = ir, hcu
        cls.context = ir.context()
        ir.load_dialects(cls.context)
        HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(cls.context)

    def fixture(self):
        text = '''
        #a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func public @kernel(%input: !tt.ptr<f32>, %output: !tt.ptr<f32>) {
            %range = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #a>
            %inputs = tt.splat %input : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #a>
            %p = tt.addptr %inputs, %range : tensor<64x!tt.ptr<f32>, #a>, tensor<64xi32, #a>
            %value = tt.load %p : tensor<64x!tt.ptr<f32>, #a>
            %outputs = tt.splat %output : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #a>
            %q = tt.addptr %outputs, %range : tensor<64x!tt.ptr<f32>, #a>, tensor<64xi32, #a>
            tt.store %q, %value : tensor<64x!tt.ptr<f32>, #a>
            tt.return
          }
        }'''
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'source.ttgir'
            path.write_text(text)
            module = self.ir.parse_mlir_module(str(path), self.context)
        module.context = self.context
        self.assertTrue(module.verify())
        catalog = json.loads(self.hcu.layout.analyze(module, 0))
        return module, catalog, native.baseline_materialization(catalog)

    def test_repeated_indexed_and_legacy_requests_produce_exact_same_verified_ir(self):
        module, catalog, baseline = self.fixture()
        before = module.str()
        session = self.hcu.layout.materialization_session(module)
        encoder = records.MaterializationEncoder()
        changed = copy.deepcopy(baseline)
        load = next(op for op in catalog['operations'] if op['name'] == 'tt.load')
        encoding = '#ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
        config = next(op for op in changed['operations'] if op['id'] == load['id'])
        config['operands'] = [encoding if e is not None else None for e in config['operands']]
        config['results'] = [encoding if e is not None else None for e in config['results']]
        for spec in (baseline, changed, baseline, changed):
            legacy = self.hcu.layout.materialize(module, json.dumps(spec))
            legacy.context = self.context
            expected = self.hcu.layout.cse_preserving_origins(legacy)
            expected.context = self.context
            for request in (spec, encoder.encode(spec)):
                actual = session(json.dumps(request))
                actual.context = self.context
                self.assertTrue(actual.verify())
                self.assertEqual(actual.str(), expected.str())
        self.assertEqual(module.str(), before)

    def test_delta_and_batch_share_a_frozen_native_snapshot(self):
        module, catalog, baseline = self.fixture()
        api = self.hcu.layout.planning_session(module)
        infer, batch, materialize = api.infer, api.infer_many, api.materialize
        legacy = self.hcu.layout.materialization_session(module)
        encoder = records.MaterializationEncoder(baseline, session=api)
        delta = encoder.encode(baseline)
        self.assertEqual(delta['operations'], [])
        self.assertEqual(materialize(json.dumps(delta)).str(), legacy(json.dumps(baseline)).str())
        load = next(op for op in catalog['operations'] if op['name'] == 'tt.load')
        target = load['results'][0]['encoding'].replace('sizePerThread = [1]', 'sizePerThread = [2]')
        request = (load['id'], 'result', 0, target)
        expected = infer(*request)
        target_id, = api.intern([target])
        good, bad = batch([(*request[:3], target_id), ('op9999', 'result', 0, target_id)])
        self.assertEqual(good, (expected, None))
        self.assertIsNone(bad[0])
        self.assertTrue(bad[1])
        changed = native.memory_anchor_materialization(catalog, load['id'], target)
        delta = encoder.encode(changed)
        self.assertEqual(len(delta['operations']), 1)
        self.assertEqual(materialize(json.dumps(delta)).str(), legacy(json.dumps(changed)).str())
        for field, value in [('num_warps', 2), ('module_fingerprint', 'stale')]:
            with self.assertRaises(ValueError):
                materialize(json.dumps(dict(delta, **{field: value})))

    def test_cached_session_keeps_fingerprint_topology_and_complete_port_guards(self):
        module, _, baseline = self.fixture()
        session = self.hcu.layout.materialization_session(module)
        session(json.dumps(baseline))  # Populate the syntax/topology caches.
        variants = []
        for field, value in (('module_fingerprint', 'foreign'), ('num_warps', 8)):
            spec = copy.deepcopy(baseline)
            spec[field] = value
            variants.append(spec)
        incomplete = copy.deepcopy(baseline)
        incomplete['operations'].pop()
        variants.append(incomplete)
        wrong = copy.deepcopy(baseline)
        wrong['operations'][0]['results'][0] = '#ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [2], order = [0]}>'
        variants.append(wrong)
        for spec in variants:
            with self.assertRaises(ValueError):
                session(json.dumps(spec))
        encoder = records.MaterializationEncoder()
        for index in (-1, 10**6, True, '1'):
            spec = copy.deepcopy(encoder.encode(baseline))
            spec['operations'][0][2][0] = index
            with self.assertRaises(ValueError):
                session(json.dumps(spec))
        self.assertTrue(session(json.dumps(baseline)).verify())

    def parse(self, text):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'input.ttgir'
            path.write_text(text)
            module = self.ir.parse_mlir_module(str(path), self.context)
        module.context = self.context
        self.assertTrue(module.verify())
        return module

    def normalized(self, module):
        before = module.str()
        result, raw = self.hcu.layout.canonicalize_physical_encodings(module)
        result.context = self.context
        self.assertTrue(result.verify())
        self.assertEqual(module.str(), before)
        return result, json.loads(raw)

    def test_suffix_cse_fuses_actual_read_origins_only(self):
        for write in (False, True):
            with self.subTest(intervening_write=write):
                barrier = 'tt.store %p, %a : tensor<256x!tt.ptr<f32>, #b>' if write else ''
                m = self.parse('''
                #b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
                module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                       "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
                  tt.func public @read(%x: !tt.ptr<f32>) {
                    %i = tt.make_range {start = 0 : i32, end = 256 : i32} : tensor<256xi32, #b>
                    %base = tt.splat %x : !tt.ptr<f32> -> tensor<256x!tt.ptr<f32>, #b>
                    %p = tt.addptr %base, %i : tensor<256x!tt.ptr<f32>, #b>, tensor<256xi32, #b>
                    %a = tt.load %p : tensor<256x!tt.ptr<f32>, #b> loc("hcu.layout.origin.op1")
                    WRITE
                    %b = tt.load %p : tensor<256x!tt.ptr<f32>, #b> loc("hcu.layout.origin.op2")
                    %sum = arith.addf %a, %b : tensor<256xf32, #b>
                    tt.store %p, %sum : tensor<256x!tt.ptr<f32>, #b>
                    tt.return
                  }
                }'''.replace("WRITE", barrier))
                pm = self.ir.pass_manager(self.context)
                self.hcu.layout.add_cse_with_origins(pm)
                pm.run(m, 'candidate-cse')
                facts = json.loads(self.hcu.layout.facts(m))
                reads = [set(op['origin_ids']) for op in facts['operations'] if op['name'] == 'tt.load']
                self.assertEqual(reads, [{'op1'}, {'op2'}] if write else [{'op1', 'op2'}])
                self.assertNotIn('__hcu_layout_provenance_probe', m.str())

    def test_scheduling_keeps_frozen_load_and_can_sink_hoisted_conversion(self):
        # Apply just the scheduling passes. The left read is either
        # fragment-ready or needs a real adaptation. The right fragment
        # is loop-invariant, so Hoist can move it out and Reorder can
        # shorten its lifetime again once the single use is known.
        src = '''
        #b = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [2, 2], order = [1, 0]}>
        #mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [2, 2], instrShape = [16, 16, 4], isTransposed = true}>
        #a = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 1}>
        #rhs = #ttg.dot_op<{opIdx = 1, parent = #mma, kWidth = 1}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                       "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func public @schedule(%x: !tt.ptr<f32>) {
            %ptr = tt.splat %x : !tt.ptr<f32> -> tensor<32x32x!tt.ptr<f32>, SOURCE>
            %zero = arith.constant 0 : i32
            %one = arith.constant 1 : i32
            %end = arith.constant 8 : i32
            %init = arith.constant dense<0.0> : tensor<32x32xf32, #mma>
            %r = arith.constant dense<1.0> : tensor<32x32xf32, #b>
            %out = scf.for %iv = %zero to %end step %one iter_args(%acc = %init) -> (tensor<32x32xf32, #mma>) : i32 {
              %v = tt.load %ptr {hcu.layout.frozen} : tensor<32x32x!tt.ptr<f32>, SOURCE>
              %t = tt.trans %v {order = array<i32: 0, 1>} : tensor<32x32xf32, SOURCE> -> tensor<32x32xf32, SOURCE>
              %l = ttg.convert_layout %t : tensor<32x32xf32, SOURCE> -> tensor<32x32xf32, #a>
              %right = ttg.convert_layout %r HOIST : tensor<32x32xf32, #b> -> tensor<32x32xf32, #rhs>
              %d = tt.dot %l, %right, %acc : tensor<32x32xf32, #a> * tensor<32x32xf32, #rhs> -> tensor<32x32xf32, #mma>
              scf.yield %d : tensor<32x32xf32, #mma>
            }
            tt.return
          }
        }'''
        passes = self.hcu.passes.ttgpuir
        for encoding in ('#a', '#b'):
            with self.subTest(encoding=encoding):
                m = self.parse(src.replace('SOURCE', encoding).replace('HOIST', '{hcu.layout.frozen}'))
                before = json.loads(self.hcu.layout.facts(m))
                pm = self.ir.pass_manager(self.context)
                passes.add_hoist_layout_conversions(pm)
                pm.run(m, 'layout-hoist')
                self.assertEqual(m.str().split('scf.for')[0].count('ttg.convert_layout'), 1)
                self.assertNotIn('hcu.layout.hoisted', m.str())
                pm = self.ir.pass_manager(self.context)
                passes.add_schedule_loops(pm, 3)
                passes.add_reorder_instructions(pm)
                pm.run(m, 'layout-scheduling')
                after = json.loads(self.hcu.layout.facts(m))
                def load_layout(facts):
                    read, = [op for op in facts['operations'] if op['name'] == 'tt.load']
                    return read['results'][0]['encoding']
                self.assertEqual(load_layout(before), load_layout(after))
                text = m.str()
                self.assertEqual('hcug.bypass_lds_load' in text, encoding == '#a')
                self.assertNotIn('ttg.convert_layout', text.split('scf.for')[0])
                self.assertEqual(text.split('scf.for')[1].count('ttg.convert_layout'), 2)
                self.assertNotIn('hcu.layout.hoisted', text)

        plain = self.parse(src.replace('SOURCE', '#b').replace('HOIST', '').replace('{hcu.layout.frozen}', ''))
        pm = self.ir.pass_manager(self.context)
        passes.add_hoist_layout_conversions(pm)
        passes.add_reorder_instructions(pm)
        pm.run(plain, 'ordinary-reorder')
        self.assertNotIn('ttg.convert_layout', plain.str().split('scf.for')[0])

    def test_prepacked_dot_has_a_verified_bypass_and_the_original_read(self):
        from triton.backends.hcu.layout_search.candidate_discovery import discover_closure
        from triton.backends.hcu.layout_search.candidate_space import LocalCandidateSpace
        from triton.backends.hcu.layout_search.compiler import KernelCompiler

        source = '''
        module {
          tt.func public @packed(%x: !tt.ptr<f16> {tt.divisibility = 8 : i32}, %y: !tt.ptr<f32>) {
            %zero = arith.constant 0 : i32
            %one = arith.constant 1 : i32
            %eight = arith.constant 8 : i32
            %stride = arith.constant 1024 : i32
            %limit = arith.constant dense<1016> : tensor<1024xi32>
            %other = arith.constant dense<0.0> : tensor<1024xf16>
            %init = arith.constant dense<0.0> : tensor<32x16xf32>
            %idx = tt.make_range {start = 0 : i32, end = 1024 : i32} : tensor<1024xi32>
            %mask = arith.cmpi slt, %idx, %limit : tensor<1024xi32>
            %out = scf.for %iv = %zero to %eight step %one iter_args(%acc = %init) -> (tensor<32x16xf32>) : i32 {
              %offset = arith.muli %iv, %stride : i32
              %ptr = tt.addptr %x, %offset : !tt.ptr<f16>, i32
              %base = tt.splat %ptr : !tt.ptr<f16> -> tensor<1024x!tt.ptr<f16>>
              %p = tt.addptr %base, %idx : tensor<1024x!tt.ptr<f16>>, tensor<1024xi32>
              %v = tt.load %p, %mask, %other : tensor<1024x!tt.ptr<f16>>
              %view = tt.reshape %v : tensor<1024xf16> -> tensor<2x2x4x16x4xf16>
              %tr = tt.trans %view {order = array<i32: 0, 3, 1, 2, 4>} : tensor<2x2x4x16x4xf16> -> tensor<2x16x2x4x4xf16>
              %a = tt.reshape %tr : tensor<2x16x2x4x4xf16> -> tensor<32x32xf16>
              %b = arith.constant dense<1.0> : tensor<32x16xf16>
              %dot = tt.dot %a, %b, %acc : tensor<32x32xf16> * tensor<32x16xf16> -> tensor<32x16xf32>
              scf.yield %dot : tensor<32x16xf32>
            }
            %outidx = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32>
            %flat = tt.reshape %out : tensor<32x16xf32> -> tensor<512xf32>
            %base_y = tt.splat %y : !tt.ptr<f32> -> tensor<512x!tt.ptr<f32>>
            %py = tt.addptr %base_y, %outidx : tensor<512x!tt.ptr<f32>>, tensor<512xi32>
            tt.store %py, %flat : tensor<512x!tt.ptr<f32>>
            tt.return
          }
        }
        '''

        def discover(text):
            with tempfile.TemporaryDirectory() as root:
                path = Path(root) / 'packed.ttir'
                path.write_text(text)
                compiler = KernelCompiler(path, dict(num_warps=2, num_stages=3, matrix_instr_nonkdim=16),
                                          candidate_mode=True, heuristic_facts=True)
            catalog = copy.deepcopy(compiler.catalog)
            catalog['candidate_stage'] = dict(source=compiler.source_identity, snapshot='early', topology=2,
                                              representation='identity')
            closure, memo, _ = discover_closure(catalog, compiler.infer, 200000, rules=('matrix',))
            space = LocalCandidateSpace(catalog, closure, memo)
            dot, = [op for op in catalog['operations'] if op['name'] == 'tt.dot']
            return compiler, space, dot

        compiler, space, _ = discover(source)
        bypass, = [p for p in space.heuristic_proposals if p.reason == 'matrix-lds-bypass']
        read, _, _, target = bypass.roots[0]
        self.assertEqual(space.graph.operations[read]['name'], 'tt.load')
        self.assertNotEqual(space.graph.port(read, 'result', 0)['encoding'], target)

        # Scheduling an unfrozen copy must infer the same read independently.
        ordinary = self.hcu.layout.clone(compiler.planning)
        ordinary.context = compiler.context
        pm = self.ir.pass_manager(compiler.context)
        self.hcu.passes.ttgpuir.add_schedule_loops(pm, 3)
        pm.run(ordinary, 'ordinary-lds-bypass')
        facts = json.loads(self.hcu.layout.facts(ordinary))
        ordinary_read, = [op for op in facts['operations'] if op['name'] == 'tt.load']
        self.assertEqual(ordinary_read['results'][0]['encoding'], target)
        self.assertIn('hcug.bypass_lds_load', ordinary.str())

        plan = space._derive(bypass)
        load = next(op for op in plan['operations'] if op['id'] == read)
        self.assertEqual(load['operands'], [target] * 3)
        self.assertEqual(load['results'], [target])
        self.assertIn(plan, (s for s, _ in space.iter_specifications()))
        before = compiler.prepare_selected_ir(space.baseline)
        after = compiler.prepare_selected_ir(plan)
        self.assertTrue(after['certificate']['passed'])
        self.assertIn('ttg.local_load ', before['final_ir'])
        self.assertNotIn('ttg.local_load ', after['final_ir'])
        self.assertNotIn('ttg.local_alloc ', after['final_ir'])

        # Four contiguous elements per thread still match. Moving a lane
        # bit above a register bit breaks the original wave's 256-wide run.
        scattered = source.replace('0, 3, 1, 2, 4', '0, 3, 2, 1, 4').replace('2x16x2x4x4', '2x16x4x2x4')
        _, _, dot = discover(scattered)
        self.assertNotIn('lds_bypass', dot['operands'][0])

        # On a square tile the official split replicates A between waves.
        # Preserve that baseline and also offer the balanced tie-break.
        square = source.replace('32x16xf', '32x32xf').replace('512', '1024')
        _, space, dot = discover(square)
        self.assertEqual(dot['results'][0]['matrix_geometry']['warps_per_cta'], [1, 2])
        self.assertNotIn('lds_bypass', dot['operands'][0])
        balanced, = [p for p in space.heuristic_proposals if p.reason == 'matrix-balanced-parent']
        self.assertIn('warpsPerCTA = [2, 1]', balanced.roots[0][3])

    def test_blocked_and_linear_representations_share_exact_full_physical_ir(self):
        module, catalog, _ = self.fixture()
        encoding = next(p['encoding'] for op in catalog['operations']
                        for p in op['results'] if p.get('tensor'))
        linear = '#ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16], [32]], warp = [[0], [0]], block = []}>'
        alternate = self.parse(module.str().replace(encoding, linear))
        left, proof = self.normalized(module)
        right, _ = self.normalized(alternate)
        self.assertEqual(left.str(), right.str())
        self.assertTrue(proof['ordered_resource_maps_preserved'])
        self.assertFalse(proof['resource_slots_deleted_or_sorted'])
        before = self.hcu.layout.analyze(module, 1)
        after = self.hcu.layout.analyze(left, 1)
        def physical(raw):
            return [(p['shape'], p['element_type'], p['physical'])
                    for op in json.loads(raw)['operations']
                    for p in (*op['operands'], *op['results']) if p.get('tensor')]
        self.assertEqual(physical(before), physical(after))

    def test_lane_bit_permutation_and_zero_slots_are_not_canonicalized_away(self):
        module, catalog, _ = self.fixture()
        encoding = next(p['encoding'] for op in catalog['operations']
                        for p in op['results'] if p.get('tensor'))
        different = '#ttg.linear<{register = [], lane = [[2], [1], [4], [8], [16], [32]], warp = [[0], [0]], block = []}>'
        alternate = self.parse(module.str().replace(encoding, different))
        left, _ = self.normalized(module)
        right, _ = self.normalized(alternate)
        self.assertNotEqual(left.str(), right.str())
        self.assertIn('warp = [[0], [0]]', right.str())

    def test_native_semantic_print_excludes_only_debug_locations_and_name_prefixes(self):
        module, _, _ = self.fixture()
        other = self.hcu.layout.clone(module)
        other.context = self.context
        argument = other.get_function('kernel').args(0)
        location = argument.get_loc()
        location.set_name('different-debug-source-name')
        argument.set_loc(location)
        self.assertNotEqual(module.str(), other.str())
        self.assertEqual(module.str_nodebug(), other.str_nodebug())
        changed = self.parse(module.str().replace(
            'module attributes {', 'module attributes {"ttg.contract_marker" = 7 : i32,', 1))
        self.assertNotEqual(module.str_nodebug(), changed.str_nodebug())
        self.assertIn('contract_marker', changed.str_nodebug())


if __name__ == '__main__':
    unittest.main()
