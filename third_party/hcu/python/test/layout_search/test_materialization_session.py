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
