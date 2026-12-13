"""Native semantic guards for private structured-state canonicalization."""
import json
import os
from pathlib import Path
import tempfile
import unittest


@unittest.skipUnless(os.environ.get('HCU_LAYOUT_NATIVE_TESTS') == '1',
                     'requires the explicitly selected private native build')
class ObservableLayoutStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from triton._C.libtriton import ir, hcu
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        cls.ir, cls.hcu = ir, hcu
        cls.context = ir.context()
        ir.load_dialects(cls.context)
        HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(cls.context)

    def canonicalize(self, body):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.ttir'
            path.write_text(body)
            module = self.ir.parse_mlir_module(str(path), self.context)
            module.context = self.context
            self.assertTrue(module.verify())
            original = module.str()
            result, proof = self.hcu.layout.canonicalize_observable_state(module)
            result.context = self.context
            self.assertTrue(result.verify())
            self.assertEqual(module.str(), original, 'the source module must remain immutable')
            return result.str(), json.loads(proof), original

    def test_dead_for_state_cycle_and_its_pure_update_are_removed(self):
        result, proof, _ = self.canonicalize('''module {
          tt.func public @kernel(%out: !tt.ptr<f32>) {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c4 = arith.constant 4 : index
            %f0 = arith.constant 0.0 : f32
            %f1 = arith.constant 1.0 : f32
            %v:2 = scf.for %i = %c0 to %c4 step %c1
                iter_args(%live = %f0, %dead = %f0) -> (f32, f32) {
              %a = arith.addf %live, %f1 : f32
              %b = arith.addf %dead, %f1 : f32
              scf.yield %a, %b : f32, f32
            }
            tt.store %out, %v#0 : !tt.ptr<f32>
            tt.return
          }
        }''')
        self.assertEqual(result.count('arith.addf'), 1)
        self.assertTrue(any(g['channel'] == 'for.iter_args' and
                            g['retained_fields'] == [0] for g in proof['groups']))
        self.assertTrue(proof['memory_effects_preserved'])

    def test_while_before_and_after_arities_are_independent(self):
        result, proof, _ = self.canonicalize('''module {
          tt.func public @kernel(%out: !tt.ptr<i32>, %n: i32) {
            %c0 = arith.constant 0 : i32
            %c1 = arith.constant 1 : i32
            %f0 = arith.constant 0.0 : f32
            %v = scf.while (%i = %c0, %dead = %f0) : (i32, f32) -> i32 {
                %test = arith.cmpi slt, %i, %n : i32
                scf.condition(%test) %i : i32
            } do {
              ^bb0(%i1: i32):
                %next = arith.addi %i1, %c1 : i32
                scf.yield %next, %f0 : i32, f32
            }
            tt.store %out, %v : !tt.ptr<i32>
            tt.return
          }
        }''')
        self.assertTrue(any(g['channel'] == 'while.before' and
                            g['original_fields'] == 2 and g['retained_fields'] == [0]
                            for g in proof['groups']))
        self.assertFalse(any(g['channel'] == 'while.after' for g in proof['groups']))
        self.assertEqual(result.count('arith.cmpi'), 1)

    def test_condition_dependency_keeps_its_recurrent_field(self):
        result, proof, _ = self.canonicalize('''module {
          tt.func public @kernel(%out: !tt.ptr<i32>, %n: i32) {
            %c0 = arith.constant 0 : i32
            %c1 = arith.constant 1 : i32
            %true = arith.constant true
            %v:2 = scf.while (%i = %c0, %flag = %true) : (i32, i1) -> (i32, i1) {
                scf.condition(%flag) %i, %flag : i32, i1
            } do {
              ^bb0(%i1: i32, %unused: i1):
                %next = arith.addi %i1, %c1 : i32
                %keep_going = arith.cmpi slt, %next, %n : i32
                scf.yield %next, %keep_going : i32, i1
            }
            tt.store %out, %v#0 : !tt.ptr<i32>
            tt.return
          }
        }''')
        self.assertFalse(any(g['channel'] == 'while.before' for g in proof['groups']))
        self.assertTrue(any(g['channel'] == 'while.after' and
                            g['retained_fields'] == [0] for g in proof['groups']))
        self.assertIn('scf.condition', result)
        self.assertEqual(result.count('arith.cmpi'), 1)

    def test_unused_memory_read_is_preserved(self):
        result, proof, _ = self.canonicalize('''module {
          tt.func public @kernel(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
            %f1 = arith.constant 1.0 : f32
            %unused = tt.load %in : !tt.ptr<f32>
            %dead = arith.addf %unused, %f1 : f32
            tt.store %out, %f1 : !tt.ptr<f32>
            tt.return
          }
        }''')
        self.assertEqual(result.count('tt.load'), 1)
        self.assertEqual(result.count('tt.store'), 1)
        self.assertNotIn('arith.addf', result)
        self.assertTrue(proof['changed'])

    def test_implicit_region_capture_keeps_the_outer_loop_field(self):
        result, proof, _ = self.canonicalize('''module {
          tt.func public @kernel(%out: !tt.ptr<f32>) {
            %c0 = arith.constant 0 : index
            %c1 = arith.constant 1 : index
            %c4 = arith.constant 4 : index
            %f0 = arith.constant 0.0 : f32
            %f1 = arith.constant 1.0 : f32
            %v = scf.for %i = %c0 to %c4 step %c1
                iter_args(%live = %f0) -> f32 {
              %r = scf.execute_region -> f32 {
                %a = arith.addf %live, %f1 : f32
                scf.yield %a : f32
              }
              scf.yield %r : f32
            }
            tt.store %out, %v : !tt.ptr<f32>
            tt.return
          }
        }''')
        self.assertFalse(any(g['channel'] == 'for.iter_args' for g in proof['groups']))
        self.assertIn('scf.execute_region', result)
        self.assertEqual(result.count('arith.addf'), 1)

    def test_cfg_input_is_retained_without_guessing_branch_fields(self):
        result, proof, original = self.canonicalize('''module {
          tt.func public @kernel(%out: !tt.ptr<f32>, %condition: i1) {
            %f0 = arith.constant 0.0 : f32
            %f1 = arith.constant 1.0 : f32
            cf.cond_br %condition, ^bb1, ^bb2
          ^bb1:
            tt.store %out, %f0 : !tt.ptr<f32>
            cf.br ^bb3
          ^bb2:
            tt.store %out, %f1 : !tt.ptr<f32>
            cf.br ^bb3
          ^bb3:
            tt.return
          }
        }''')
        self.assertFalse(proof['supported'])
        self.assertEqual(result, original)

    def cse(self, text):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'source.ttgir'
            path.write_text(text)
            module = self.ir.parse_mlir_module(str(path), self.context)
            module.context = self.context
            self.assertTrue(module.verify())
            before = module.str()
            result = self.hcu.layout.cse_preserving_origins(module)
            result.context = self.context
            self.assertTrue(result.verify())
            self.assertEqual(module.str(), before)
            return result.str()

    def test_exact_type_identity_conversion_is_erased(self):
        result = self.cse('''
        #a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func @identity(%input: tensor<64xf32, #a>) -> tensor<64xf32, #a> {
            %value = ttg.convert_layout %input : tensor<64xf32, #a> -> tensor<64xf32, #a>
            tt.return %value : tensor<64xf32, #a>
          }
        }''')
        self.assertNotIn('ttg.convert_layout', result)

    def test_nontrivial_conversion_route_remains_distinct(self):
        result = self.cse('''
        #a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        #b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        #c = #ttg.blocked<{sizePerThread = [4], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func @route(%input: tensor<64xf32, #a>) -> tensor<64xf32, #c> {
            %middle = ttg.convert_layout %input : tensor<64xf32, #a> -> tensor<64xf32, #b>
            %value = ttg.convert_layout %middle : tensor<64xf32, #b> -> tensor<64xf32, #c>
            tt.return %value : tensor<64xf32, #c>
          }
        }''')
        self.assertEqual(result.count('ttg.convert_layout'), 2)

    def test_register_only_conversion_composition_keeps_the_ordered_endpoint(self):
        result = self.cse('''
        #a = #ttg.blocked<{sizePerThread = [8], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        #b = #ttg.linear<{register = [[2], [1], [4]], lane = [[8], [16], [32], [64], [128], [256]], warp = [[512], [1024]], block = []}>
        #c = #ttg.linear<{register = [[4], [2], [1]], lane = [[8], [16], [32], [64], [128], [256]], warp = [[512], [1024]], block = []}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func @local_route(%input: tensor<2048xf32, #a>) -> tensor<2048xf32, #c> {
            %middle = ttg.convert_layout %input : tensor<2048xf32, #a> -> tensor<2048xf32, #b>
            %value = ttg.convert_layout %middle : tensor<2048xf32, #b> -> tensor<2048xf32, #c>
            tt.return %value : tensor<2048xf32, #c>
          }
        }''')
        self.assertEqual(result.count('ttg.convert_layout'), 1)
        self.assertIn('register = [[4], [2], [1]]', result)

    def test_exact_round_trip_has_no_remaining_communication(self):
        result = self.cse('''
        #a = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        #b = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [64], warpsPerCTA = [4], order = [0]}>
        module attributes {"ttg.target" = "hip:gfx936", "ttg.num-warps" = 4 : i32,
                           "ttg.threads-per-warp" = 64 : i32, "ttg.num-ctas" = 1 : i32} {
          tt.func @round_trip(%input: tensor<64xf32, #a>) -> tensor<64xf32, #a> {
            %middle = ttg.convert_layout %input : tensor<64xf32, #a> -> tensor<64xf32, #b>
            %value = ttg.convert_layout %middle : tensor<64xf32, #b> -> tensor<64xf32, #a>
            tt.return %value : tensor<64xf32, #a>
          }
        }''')
        self.assertNotIn('ttg.convert_layout', result)


if __name__ == '__main__':
    unittest.main()
