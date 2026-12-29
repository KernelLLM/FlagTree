"""A real Native continuation must reuse its checked TTGIR, without a GPU."""
import errno
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


@unittest.skipUnless(os.environ.get('HCU_LAYOUT_NATIVE_TESTS')=='1','requires matching Native build')
class VerifiedContinuationTests(unittest.TestCase):
    def test_official_allocation_preflight_keeps_the_scored_module(self):
        import test_native_backend_capabilities as fixtures
        from triton.backends.hcu.layout_search.compiler import check_lds_capacity, LDSCapacityError
        from triton.backends.hcu.layout_search.pipeline import candidate_shared_bytes

        fixtures.BackendCapabilityTests.setUpClass()
        fixture = fixtures.BackendCapabilityTests()
        module = fixture.parse('''
        #b = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [4, 16], warpsPerCTA = [4, 1], order = [1, 0]}>
        #s = #ttg.swizzled_shared<{vec = 4, perPhase = 1, maxPhase = 4, order = [1, 0]}>
        #sm = #ttg.shared_memory
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func public @probe(%x: tensor<128x512xf16, #b>, %out: tensor<128x512x!tt.ptr<f16>, #b>) {
            %a = ttg.local_alloc %x : (tensor<128x512xf16, #b>) -> !ttg.memdesc<128x512xf16, #s, #sm>
            %v = ttg.local_load %a : !ttg.memdesc<128x512xf16, #s, #sm> -> tensor<128x512xf16, #b>
            tt.store %out, %v : tensor<128x512x!tt.ptr<f16>, #b>
            tt.return
          }
        }''')
        before = module.str()
        size = candidate_shared_bytes(module, fixture.options)
        self.assertEqual(module.str(), before)
        self.assertGreaterEqual(size, 128 * 512 * 2)
        with self.assertRaises(LDSCapacityError):
            check_lds_capacity({'shared': size})

    def test_assert_locations_survive_the_final_semantic_key(self):
        import json
        import test_native_backend_capabilities as fixtures
        from triton.backends.hcu.layout_search.audit import PRIMARY_ROLES
        from triton.backends.hcu.layout_search.compiler import KernelCompiler

        fixtures.BackendCapabilityTests.setUpClass()
        fixture = fixtures.BackendCapabilityTests()
        for assertion in ('tt.assert %flag, "bad input" : i1', 'cf.assert %flag, "bad input"'):
            keys = []
            locationless = []
            for line in (12, 27):
                module = fixture.parse(f'''
                  module attributes {{"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                                      "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32}} {{
                    tt.func public @kernel(%flag: i1) {{
                      {assertion} loc("kernel.py":{line}:3)
                      tt.return
                    }}
                  }}
                ''')
                facts = json.loads(fixture.hcu.layout.anchor_facts(module, PRIMARY_ROLES, ()))
                self.assertEqual(facts['operations'], [])
                self.assertTrue(facts['has_location_sensitive_op'])
                compiler = KernelCompiler.__new__(KernelCompiler)
                compiler.is_baseline = True
                compiler.catalog = {'operations': []}
                compiler.hcu = fixture.hcu
                compiler.materialize = lambda *_: module
                prepared = compiler.prepare_selected_ir({'operations': []}, metadata={})
                self.assertEqual(prepared['semantic_ir'], prepared['final_ir'])
                keys.append(prepared['semantic_ir'])
                locationless.append(module.str_nodebug())
            self.assertEqual(*locationless)
            self.assertNotEqual(*keys)

    def test_owned_preparation_and_cse_match_clone_entry_points(self):
        import test_native_backend_capabilities as fixtures
        fixtures.BackendCapabilityTests.setUpClass()
        fixture = fixtures.BackendCapabilityTests()
        for spt in (1, 2, 4):
            source = fixture.scan(size_per_thread=spt)
            before = source.str()
            expected = fixture.hcu.layout.prepare(source)
            owned = fixture.hcu.layout.clone(source)
            fixture.hcu.layout.prepare_in_place(owned)
            self.assertEqual(owned.str(), expected.str())
            cleaned = fixture.hcu.layout.cse_preserving_origins(owned)
            fixture.hcu.layout.cse_in_place(owned)
            self.assertEqual(owned.str(), cleaned.str())
            self.assertEqual(source.str(), before)
            self.assertTrue(owned.verify())

    def test_verified_scan_continues_to_isa_without_repeating_suffix(self):
        import test_native_backend_capabilities as fixtures
        from triton.backends.hcu.layout_search.compiler import KernelCompiler
        from triton.backends.hcu.layout_search.native import baseline_materialization
        from triton.backends.hcu.layout_search.domains import _typed_plan
        from triton.backends.hcu.layout_search.candidate_records import pack_candidate_record
        from triton.backends.hcu.layout_search.verified_candidates import verify_materializations
        fixtures.BackendCapabilityTests.setUpClass()
        module = fixtures.BackendCapabilityTests().scan()
        # Use the same scan before TTGIR encoding so continuation exercises
        # the real planning and scheduling passes.
        body = module.str().split("tt.func public", 1)[1]
        import re
        source_text = "module {\n  tt.func public" + re.sub(r", #\w+(?=>)", "", body)
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            source = root / 'source.ttir'
            source.write_text(source_text)
            compiler = KernelCompiler(source, {'num_warps': 4})
            specification=baseline_materialization(compiler.catalog)
            plan=_typed_plan(compiler,specification)
            receipt=verify_materializations(compiler,[{'plan_id':plan.id,
                'record':pack_candidate_record(plan,specification)}],root/'verified',publish=True)[0]
            self.assertEqual(receipt['status'],'accepted',str(receipt))
            from triton.backends.hcu.layout_search.compiler import continue_variant_isa, ContinuationSession
            from triton.backends.hcu.layout_search.runtime import read_verified_variant
            artifact=read_verified_variant(receipt['artifact_directory'],stage='ttgir')
            original=(artifact.directory/'final.ttgir').read_bytes()
            import hashlib
            selection = {'plan_id': plan.id, 'calls': [{
                'call': 'k0', 'variant': artifact.id, 'sha256': hashlib.sha256(original).hexdigest()}]}
            session = ContinuationSession()
            with patch.object(KernelCompiler,'__init__',side_effect=AssertionError('planning reconstructed')), \
                 patch.object(KernelCompiler,'prepare_selected_ir',side_effect=AssertionError('duplicate suffix')):
                finished=continue_variant_isa(artifact.directory,root/'artifacts', session=session, selection=selection)
                contexts = tuple(session.contexts.values())
                with patch('os.link', side_effect=OSError(errno.EXDEV, 'separate scratch filesystem')):
                    repeated = continue_variant_isa(artifact.directory, root / 'repeated', session=session,
                                                    selection=selection)
                for name in ('final.ttgir', 'kernel-abi.json', 'continuation.json'):
                    self.assertEqual((repeated.directory / name).read_bytes(), (artifact.directory / name).read_bytes())
                    self.assertFalse((repeated.directory / name).samefile(artifact.directory / name))
                self.assertEqual(len(session.contexts), 1)
                self.assertIs(next(iter(session.contexts.values()))[2], contexts[0][2])
                self.assertEqual((repeated.directory/'kernel.amdgcn').read_bytes(),
                                 (finished.directory/'kernel.amdgcn').read_bytes())
            self.assertEqual(finished.stage,'isa')
            self.assertEqual(artifact.certificate['shared_bytes'], finished.metadata['shared'])
            self.assertNotEqual(finished.directory,artifact.directory)
            self.assertEqual((artifact.directory/'final.ttgir').read_bytes(),original)
            self.assertEqual(read_verified_variant(artifact.directory,stage='ttgir').stage,'ttgir')
            self.assertTrue((finished.directory/'kernel.amdgcn').stat().st_size)
            (artifact.directory/'final.ttgir').write_bytes(original+b'\n// changed')
            from triton.backends.hcu.layout_search.contracts import ContractError
            with self.assertRaisesRegex(ContractError,'changed'):
                continue_variant_isa(artifact.directory, root/'other', selection=selection)

    def test_facts_keep_actual_physical_mapping_without_discovery(self):
        import json
        import test_native_backend_capabilities as fixtures
        fixtures.BackendCapabilityTests.setUpClass()
        fixture=fixtures.BackendCapabilityTests()
        for spt in (1,2,4):
            module=fixture.scan(size_per_thread=spt)
            discovery=json.loads(fixture.hcu.layout.analyze(module,0))
            facts=json.loads(fixture.hcu.layout.facts(module))
            self.assertEqual(facts['arguments'],discovery['arguments'])
            from triton.backends.hcu.layout_search.audit import PRIMARY_ROLES
            projected=json.loads(fixture.hcu.layout.facts(module,PRIMARY_ROLES))
            expected=[op for op in facts['operations'] if set(op['semantic_roles']) & set(PRIMARY_ROLES)]
            self.assertEqual(projected['arguments'],facts['arguments'])
            self.assertEqual(projected['operations'],expected)
            for actual,expected in zip(facts['operations'],discovery['operations']):
                self.assertEqual(actual['origin_ids'],expected['origin_ids'])
                self.assertEqual(actual['semantic_roles'],expected['semantic_roles'])
                for role in ('operands','results'):
                    for port,original in zip(actual[role],expected[role]):
                        for key in ('shape','element_type','physical','instruction_operand'):
                            self.assertEqual(port.get(key),original.get(key))
                        self.assertLessEqual(len(port.get('candidates',[])),1)

if __name__=='__main__':unittest.main()
