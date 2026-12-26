"""Lowering capability regressions; all fixtures compile without a GPU context."""
import json
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') == '1',
                     'requires the matching HCU native build')
class BackendCapabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from triton._C.libtriton import ir, hcu
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        cls.ir, cls.hcu = ir, hcu
        cls.backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
        cls.options = cls.backend.parse_options(dict(num_warps=4))
        cls.context = ir.context()
        ir.load_dialects(cls.context)
        cls.backend.load_dialects(cls.context)

    def parse(self, text):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/'source.ttgir'
            path.write_text(text)
            module = self.ir.parse_mlir_module(str(path), self.context)
        module.context = self.context
        self.assertTrue(module.verify())
        return module

    def test_private_lds_models_reader_and_writer_independently(self):
        # A 256-byte row repeats the bank period. The reader's K fragment
        # and the writer's contiguous lanes exercise different service groups.
        source = self.parse('''
        #b = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
        #mma = #ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, 16], isTransposed = false, mmacLayout = 1}>
        #dot = #ttg.dot_op<{opIdx = 0, parent = #mma, kWidth = 4}>
        #s = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 4, order = [1, 0]}>
        #mem = #ttg.shared_memory
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func public @probe(%src: tensor<64x128xf16, #b>) {
            %a = ttg.local_alloc %src : (tensor<64x128xf16, #b>) -> !ttg.memdesc<64x128xf16, #s, #mem>
            %v = ttg.local_load %a : !ttg.memdesc<64x128xf16, #s, #mem> -> tensor<64x128xf16, #dot>
            tt.return
          }
        }''')
        modified, raw = self.hcu.layout.pack_static_fields(source, 'shared-padded')
        self.assertTrue(modified.verify())
        group, = json.loads(raw)['groups']
        self.assertEqual((group['old_bytes'], group['new_bytes']), (16384, 16888))
        read, write = group['bank_conflicts']
        self.assertEqual(read['before']['service_groups_by_degree'], {'4': 128})
        self.assertEqual(read['after']['service_groups_by_degree'], {'1': 128})
        self.assertEqual(write['before'], write['after'])

    def scan(self, *, reverse=False, size_per_thread=1):
        return self.parse('''
        #a = #ttg.blocked<{sizePerThread = [SPT], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
          "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func public @kernel(%source: !tt.ptr<i32>, %target: !tt.ptr<i32>) {
            %range = tt.make_range {start = 0 : i32, end = 512 : i32} : tensor<512xi32, #a>
            %sources = tt.splat %source : !tt.ptr<i32> -> tensor<512x!tt.ptr<i32>, #a>
            %p = tt.addptr %sources, %range : tensor<512x!tt.ptr<i32>, #a>, tensor<512xi32, #a>
            %value = tt.load %p : tensor<512x!tt.ptr<i32>, #a>
            %sum = "tt.scan"(%value) <{axis = 0 : i32, reverse = REVERSE}> ({
            ^bb0(%lhs: i32, %rhs: i32):
              %add = arith.addi %lhs, %rhs : i32
              tt.scan.return %add : i32
            }) : (tensor<512xi32, #a>) -> tensor<512xi32, #a>
            %targets = tt.splat %target : !tt.ptr<i32> -> tensor<512x!tt.ptr<i32>, #a>
            %q = tt.addptr %targets, %range : tensor<512x!tt.ptr<i32>, #a>, tensor<512xi32, #a>
            tt.store %q, %sum : tensor<512x!tt.ptr<i32>, #a>
            tt.return
          }
        }'''.replace('SPT', str(size_per_thread)).replace('REVERSE', str(reverse).lower()))

    def catalog(self, module):
        return json.loads(self.hcu.layout.analyze(module, 0))

    def baseline(self, module):
        from triton.backends.hcu.layout_search.native import baseline_materialization
        return baseline_materialization(self.catalog(module))

    def normalize(self, module):
        result, raw = self.hcu.layout.canonicalize_physical_encodings(module)
        result.context = self.context
        self.assertTrue(result.verify())
        self.hcu.layout.check_capabilities(result)
        return result, json.loads(raw)

    def lower(self, module):
        from triton.backends.hcu.layout_search.pipeline import make_verified_llir

        metadata = dict(self.options.__dict__)
        clone = self.hcu.layout.clone(module)
        clone.context = self.context
        llir = make_verified_llir(clone, metadata, self.options)
        assembly = self.backend.make_amdgcn(llir, metadata, self.options)
        self.assertIn('.amdgpu', assembly)
        return assembly

    def test_normalization_keeps_scan_interface_and_linear_neighbors_lowerable(self):
        for reverse, spt in [(False, 1), (True, 2)]:
            with self.subTest(reverse=reverse, size_per_thread=spt):
                module = self.scan(reverse=reverse, size_per_thread=spt)
                before = module.str()
                result, proof = self.normalize(module)
                scan = next(op for op in self.catalog(result)['operations'] if op['name'] == 'tt.scan')
                self.assertTrue(all('blocked' in p['encoding'] for p in scan['operands']+scan['results']))
                load = next(op for op in self.catalog(result)['operations'] if op['name'] == 'tt.load')
                self.assertIn('linear', load['results'][0]['encoding'])
                self.assertEqual(proof['backend_interface_conversions'], 2)
                self.assertTrue(proof['ordered_resource_maps_preserved'])
                self.assertEqual(module.str(), before)
                self.lower(result)

    def test_scan_inference_accepts_different_blocked_geometry_and_rejects_linear(self):
        module = self.scan()
        scan = next(op for op in self.catalog(module)['operations'] if op['name'] == 'tt.scan')
        encoding = '#ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
        relation = json.loads(self.hcu.layout.infer(module, scan['id'], 'operand', 0, encoding))
        self.assertEqual(relation['configurations'][0]['operands'], [encoding])
        linear = '#ttg.linear<{register = [[256]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[64], [128]], block = []}>'
        for side in ['operand', 'result']:
            with self.assertRaisesRegex(ValueError, 'scan requires Blocked'):
                self.hcu.layout.infer(module, scan['id'], side, 0, linear)
        plan = self.baseline(module)
        row = next(op for op in plan['operations'] if op['id'] == scan['id'])
        row['operands'] = row['results'] = [linear]
        for materialize in [lambda p: self.hcu.layout.materialize(module, p),
                            self.hcu.layout.materialization_session(module)]:
            with self.assertRaisesRegex(ValueError, 'scan requires Blocked'):
                materialize(json.dumps(plan))

    def test_materialization_inserts_conversions_for_different_producer_and_scan(self):
        module = self.scan()
        catalog = self.catalog(module)
        scan = next(op for op in catalog['operations'] if op['name'] == 'tt.scan')
        encoding = '#ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
        plan = self.baseline(module)
        relation = json.loads(self.hcu.layout.infer(module, scan['id'], 'result', 0, encoding))
        update = {op['id']: op for op in relation['configurations']}
        plan['operations'] = [update.get(op['id'], op) for op in plan['operations']]
        materialized = self.hcu.layout.materialization_session(module)(json.dumps(plan))
        materialized.context = self.context
        self.assertTrue(materialized.verify())
        names = [op['name'] for op in self.catalog(materialized)['operations']]
        self.assertGreaterEqual(names.count('ttg.convert_layout'), 2)
        result, _ = self.normalize(materialized)
        self.lower(result)

    def test_linear_scan_fails_capability_validation_while_mlir_verifies(self):
        module = self.scan()
        blocked = next(op for op in self.catalog(module)['operations'] if op['name'] == 'tt.scan')['results'][0]['encoding']
        linear = '#ttg.linear<{register = [[256]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[64], [128]], block = []}>'
        invalid = self.parse(module.str().replace(blocked, linear))
        with self.assertRaisesRegex(ValueError, 'scan requires Blocked'):
            self.hcu.layout.check_capabilities(invalid)
        with self.assertRaisesRegex(ValueError, 'scan requires Blocked'):
            self.hcu.layout.canonicalize_physical_encodings(invalid)

    def test_dead_linear_scan_and_dead_regions_are_not_rejected(self):
        import re
        module = self.scan()
        blocked = next(op for op in self.catalog(module)['operations'] if op['name'] == 'tt.scan')['results'][0]['encoding']
        linear = '#ttg.linear<{register = [[256]], lane = [[1], [2], [4], [8], [16], [32]], warp = [[64], [128]], block = []}>'
        text = re.sub(r'\s*tt.store[^\n]+', '', module.str().replace(blocked, linear))
        nested = re.sub(r'(%\w+) = ("tt.scan"\((%\w+)\).*?-> (tensor<512xi32, [^>]+>))',
            lambda m: f'''%audit_condition = arith.constant true
              %audit_unused = scf.if %audit_condition -> ({m[4]}) {{
                {m[1]} = {m[2]}
                scf.yield {m[1]} : {m[4]}
              }} else {{
                scf.yield {m[3]} : {m[4]}
              }}''', text, flags=re.S)
        for fixture in [text, nested]:
            candidate = self.parse(fixture)
            self.hcu.layout.check_capabilities(candidate)
            self.lower(candidate)

    def test_linear_pointwise_is_not_rejected_by_scan_rule(self):
        module = self.scan()
        text = module.str()
        # Replace only the scan with an ordinary elementwise producer.
        # A fixture without scan still passes normalization and native lowering.
        import re
        text = re.sub(r'"tt.scan"\((%\w+)\).*?-> (tensor<512xi32, [^>]+>)',
                      r'arith.addi \1, \1 : \2', text, flags=re.S)
        self.assertNotIn('tt.scan', text)
        result, _ = self.normalize(self.parse(text))
        self.assertIn('#ttg.linear', result.str())
        self.lower(result)

    def test_linear_gather_and_histogram_use_existing_lowerings(self):
        import re
        for operation in ['gather', 'histogram']:
            with self.subTest(operation=operation):
                text = self.scan().str()
                def replace(match):
                    value, tensor = match.groups()
                    if operation == 'histogram':
                        return f'tt.histogram {value} : {tensor} -> {tensor}'
                    return (f'tt.gather {value}[{value}] {{axis = 0 : i32}} : '
                            f'({tensor}, {tensor}) -> {tensor}')
                text = re.sub(r'"tt.scan"\((%\w+)\).*?-> (tensor<512xi32, [^>]+>)',
                              replace, text, flags=re.S)
                result, _ = self.normalize(self.parse(text))
                op = next(op for op in self.catalog(result)['operations']
                          if op['name'] == 'tt.'+operation)
                self.assertIn('linear', op['results'][0]['encoding'])
                self.lower(result)

    def test_non_splat_constant_packing_is_decided_after_folding(self):
        def fixture(width, folded=False, dead=False):
            value = '%c'
            operation = ''
            if folded:
                operation = '%v = arith.cmpi eq, %c, %c : tensor<4xi32, #a>\n' + \
                    '%i = arith.extui %v : tensor<4xi1, #a> to tensor<4xi32, #a>'
                value = '%i'
            store = '' if dead else f'''
                %range = tt.make_range {{start = 0 : i32, end = 4 : i32}} : tensor<4xi32, #a>
                %ptr = tt.splat %target : !tt.ptr<i32> -> tensor<4x!tt.ptr<i32>, #a>
                %q = tt.addptr %ptr, %range : tensor<4x!tt.ptr<i32>, #a>, tensor<4xi32, #a>
                tt.store %q, {value} : tensor<4x!tt.ptr<i32>, #a>
            '''
            return self.parse(f'''
            #a = #ttg.blocked<{{sizePerThread = [{width}], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}}>
            module attributes {{"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
              "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32}} {{
              tt.func public @constant(%target: !tt.ptr<i32>) {{
                %c = arith.constant dense<[1, 2, 3, 4]> : tensor<4xi32, #a>
                {operation}
                {store}
                tt.return
              }}
            }}''')
        for module in [fixture(4), fixture(1, folded=True), fixture(1, dead=True)]:
            self.hcu.layout.check_capabilities(module)
            self.lower(module)
        # A live array really does fail main's array-constant lowering. Its
        # local packing rule must not reject the foldable/dead cases above.
        live = fixture(1)
        self.hcu.layout.check_capabilities(live)
        with self.assertRaisesRegex(RuntimeError, 'PassManager::run failed'):
            self.lower(live)
        constant = next(op for op in self.catalog(live)['operations'] if op['name'] == 'arith.constant')
        encoding = '#ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>'
        self.hcu.layout.infer(live, constant['id'], 'result', 0, encoding)

    def test_cross_cta_reduce_is_rejected_before_codegen(self):
        text = '''
        #a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0], CGALayout = [[1]]}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
          "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 2 : i32} {
          tt.func private @reduce(%x: tensor<512xi32, #a>) -> i32 {
            %r = "tt.reduce"(%x) <{axis = 0 : i32}> ({
            ^bb0(%a: i32, %b: i32):
              %v = arith.addi %a, %b : i32
              tt.reduce.return %v : i32
            }) : (tensor<512xi32, #a>) -> i32
            tt.return %r : i32
          }
        }'''
        module = self.parse(text)
        with self.assertRaisesRegex(ValueError, 'cross-CTA reduction'):
            self.hcu.layout.check_capabilities(module)

    def test_fma_dot_keeps_nominal_instruction_interface(self):
        module = self.parse('''
        #a = #ttg.blocked<{sizePerThread = [1, 1], threadsPerWarp = [8, 8], warpsPerCTA = [4, 1], order = [1, 0]}>
        #lhs = #ttg.dot_op<{opIdx = 0, parent = #a}>
        #rhs = #ttg.dot_op<{opIdx = 1, parent = #a}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
          "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func public @dot(%out: !tt.ptr<f32>) {
            %a = arith.constant dense<1.0> : tensor<16x16xf32, #lhs>
            %b = arith.constant dense<2.0> : tensor<16x16xf32, #rhs>
            %c = arith.constant dense<0.0> : tensor<16x16xf32, #a>
            %r = tt.dot %a, %b, %c : tensor<16x16xf32, #lhs> * tensor<16x16xf32, #rhs> -> tensor<16x16xf32, #a>
            %ptr = tt.splat %out : !tt.ptr<f32> -> tensor<16x16x!tt.ptr<f32>, #a>
            tt.store %ptr, %r : tensor<16x16x!tt.ptr<f32>, #a>
            tt.return
          }
        }''')
        result, proof = self.normalize(module)
        self.assertTrue(proof['changed'])
        dot = next(op for op in self.catalog(result)['operations'] if op['name'] == 'tt.dot')
        self.assertIn('blocked', dot['results'][0]['encoding'])
        store = next(op for op in self.catalog(result)['operations'] if op['name'] == 'tt.store')
        self.assertIn('linear', store['operands'][1]['encoding'])
        self.lower(result)

    def test_llvm_layout_cast_round_trip_requires_exact_physical_mapping(self):
        def fixture(left, right, tensor, abi):
            return self.parse(f'''
            #a = {left}
            #b = {right}
            module {{
              llvm.func @bridge(%value: {abi}) -> {abi} {{
                %a = builtin.unrealized_conversion_cast %value : {abi} to tensor<{tensor}, #a>
                %b = builtin.unrealized_conversion_cast %a : tensor<{tensor}, #a> to tensor<{tensor}, #b>
                %out = builtin.unrealized_conversion_cast %b : tensor<{tensor}, #b> to {abi}
                llvm.return %out : {abi}
              }}
            }}''')
        mma = '#ttg.amd_mfma<{version = 3, warpsPerCTA = [4, 1], instrShape = [16, 16, K], isTransposed = false, mmacLayout = 1}>'
        module = fixture(mma.replace('K', '8'), mma.replace('K', '16'),
                         '16x16xf32', '!llvm.struct<(f32, f32, f32, f32)>')
        self.assertEqual(self.hcu.layout.reconcile_casts(module), 1)
        self.assertTrue(module.verify())
        self.assertNotIn('unrealized_conversion_cast', module.str())
        linear = '#ttg.linear<{register = [], lane = [[1], [2], [4], [8], [16], [32]], warp = [[0], [0]], block = []}>'
        module = fixture(linear, linear.replace('[[1], [2]', '[[2], [1]'),
                         '64xi32', '!llvm.struct<(i32)>')
        before = module.str()
        self.assertEqual(self.hcu.layout.reconcile_casts(module), 0)
        self.assertEqual(module.str(), before)


if __name__ == '__main__':
    unittest.main()
