"""Offline harness contracts, with no GPU/compiler import or original-project writes."""
import importlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
h = importlib.import_module(PACKAGE_NAME + '.host')
path = Path(__file__).resolve().parents[3] / 'tools/layout_search/validate_clamp_operator.py'
spec = importlib.util.spec_from_file_location('_clamp_offline_acceptance', path)
v = importlib.util.module_from_spec(spec); spec.loader.exec_module(v)


class ClampAcceptanceContracts(unittest.TestCase):
    def case(self, phase='forward', limit=3, boundary=False):
        arguments = {}
        names = ['in0_ptr', 'in1_ptr', 'in2_ptr', 'out0_ptr']
        if phase == 'backward': names += ['in3_ptr', 'out1_ptr']
        limit_name = 'in2_ptr' if phase == 'forward' else 'in3_ptr'
        for index, name in enumerate(names):
            stride = [0, 0, 0] if name == limit_name else [133, 7, 1]
            arguments[name] = {'dtype': 'torch.float16', 'shape': [2, 19, 7], 'stride': stride,
                              'storage_offset': 0, 'aliases_input_storage': []}
            for axis, value in enumerate(stride): arguments[name.removesuffix('_ptr') + '_stride' + str(axis)] = value
        arguments.update(s0=2, s1=19, s2=7, tile_size0=2, tile_size1=32, tile_size2=8,
                         num_tasks=266, tiles_per_cta=1, one_tile_per_cta=True)
        return {'id': phase + str(limit) + str(boundary), 'phase': phase, 'dtype': 'float16',
                'shape': [2, 19, 7], 'limit': limit, 'boundary': boundary,
                'capture': {'arguments': arguments, 'grid': [1, 1, 1], 'options': {'num_warps': 4}}}

    def groups(self, rows, *, guards=False):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root); (path / 'cases.json').write_text(json.dumps({'cases': rows}))
            with patch.dict(sys.modules, {'triton.backends.hcu.layout_search.contracts': c,
                                        'triton.backends.hcu.layout_search.host': h}):
                return v.cases_and_groups(path, guards)

    def test_tensor_payload_case_variants_share_only_identical_metadata_specialization(self):
        groups = self.groups([self.case(limit=limit, boundary=boundary)
                              for limit in (3, 7) for boundary in (False, True)])
        self.assertEqual(list(groups), ['forward-float16'])
        self.assertEqual(len(groups['forward-float16']['rows']), 4)

    def test_guard_shapes_recompute_grid_tasks_strides_without_retiling(self):
        groups = self.groups([self.case(), self.case('backward')], guards=True)
        self.assertEqual(len(groups), 8)
        for group in groups.values():
            row = group['rows'][0]; args = row['capture']['arguments']
            self.assertEqual((args['tile_size0'], args['tile_size1'], args['tile_size2']), (2, 32, 8))
            if row['acceptance_scope'] != 'held_out': continue
            self.assertEqual(args['num_tasks'], args['s0'] * args['s1'] * args['s2'])
            self.assertEqual(row['capture']['grid'][0],
                -(-args['s0'] // 2) * -(-args['s1'] // 32) * -(-args['s2'] // 8))
            limit = 'in2_ptr' if row['phase'] == 'forward' else 'in3_ptr'
            self.assertEqual(args[limit]['stride'], [0, 0, 0])
            self.assertEqual(tuple(args['in0_ptr']['stride']), group['specs']['arguments']['in0_ptr'].strides)
            self.assertEqual(args['in0_stride2'], args['in0_ptr']['stride'][2])

    def test_different_launch_metadata_cannot_hide_inside_a_shared_group(self):
        first = self.case(); second = self.case(limit=7)
        second['capture']['grid'] = [2, 1, 1]
        with self.assertRaisesRegex(ValueError, 'Unsafe specialization grouping'):
            self.groups([first, second])

    def test_storage_offset_reduces_proven_alignment_not_payload_guessed_alignment(self):
        row = self.case(); row['capture']['arguments']['in0_ptr']['storage_offset'] = 1
        groups = self.groups([row])
        self.assertEqual(groups['forward-float16']['specs']['arguments']['in0_ptr'].alignment, 2)


if __name__ == '__main__': unittest.main()
