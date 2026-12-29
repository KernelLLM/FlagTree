"""Ownership policy tests; physical equivalence is tested separately."""
import importlib
import unittest
from _support import PACKAGE_NAME, load_package

load_package()
space_mod = importlib.import_module(PACKAGE_NAME + '.candidate_space')
prop = importlib.import_module(PACKAGE_NAME + '.propagation')
physical = importlib.import_module(PACKAGE_NAME + '.physical_layout')


class InterfaceSourceTests(unittest.TestCase):
    def space(self, *, bits=16, grain=4, index=False, cast=False, packing=False):
        family = 'memory-register-group-' + str(grain)
        port = dict(tensor=True, value_id='v', shape=[256], element_bits=bits,
                    index_source=index, encoding='#base', candidates=[dict(
                        family=family, encoding='#other', geometry={'size_per_thread': [grain]})])
        op = dict(id='load', name='tt.load', kind='soft-memory', operands=[], results=[port])
        ops = [op]
        if cast:
            ops.append(dict(id='cast', name='arith.extf', kind='transfer', operands=[port],
                            results=[dict(port, value_id='wide', element_bits=32)]))
        obj = object.__new__(space_mod.LocalCandidateSpace)
        obj.graph = prop.GraphIndex({'operations': ops})
        obj.catalog = obj.graph.catalog
        obj.packing = {'load': {}} if packing else {}
        return obj, op, port, family

    def test_metadata_is_an_interface_even_for_natural_encoding(self):
        obj, op, port, family = self.space(index=True)
        self.assertFalse(obj._independent_source(op, port, 'natural-anchor'))
        self.assertFalse(obj._independent_source(op, port, family))

    def test_transport_endpoints_depend_on_element_width(self):
        for bits, grain, allowed in [(16, 1, True), (16, 8, True), (16, 4, True),
                                     (8, 16, True), (32, 4, True), (64, 2, True), (16, 3, False)]:
            obj, op, port, family = self.space(bits=bits, grain=grain)
            self.assertEqual(obj._independent_source(op, port, family), allowed)

    def test_geometry_is_selected_by_encoding_within_a_multi_layout_family(self):
        obj, op, port, _ = self.space(bits=8, grain=16)
        family = 'memory-record-subgroup-4'
        port['candidates'] = [dict(family=family, encoding='#scalar', geometry={'size_per_thread': [1, 1]}),
                              dict(family=family, encoding='#intermediate', geometry={'size_per_thread': [1, 2]})]
        for _ in range(2):
            self.assertTrue(obj._independent_source(op, port, family, '#scalar'))
            self.assertFalse(obj._independent_source(op, port, family, '#intermediate'))
            port['candidates'].reverse()

    def test_adjacent_compute_grain_survives(self):
        obj, op, port, family = self.space(grain=4, cast=True)
        self.assertTrue(obj._independent_source(op, port, family))

    def test_packing_has_its_own_field_contract(self):
        obj, op, port, family = self.space(grain=4, index=True, packing=True)
        self.assertTrue(obj._independent_source(op, port, family))

    def test_resource_boundaries_remain_sources_without_arbitrary_lane_permutations(self):
        obj, op, port, _ = self.space()
        self.assertTrue(obj._independent_source(op, port, 'resource-register-warp-replica-exchange'))
        self.assertFalse(obj._independent_source(op, port, 'ordered-lane-adjacent-0'))

    def test_lane_sensitive_consumer_supplies_an_ordered_source(self):
        obj, op, port, _ = self.space()
        obj.catalog['operations'].append(dict(id='gather', name='tt.gather', kind='constrained-collective',
            operands=[port], results=[dict(port, value_id='gathered')]))
        obj.graph = prop.GraphIndex(obj.catalog)
        self.assertTrue(obj._independent_source(op, port, 'ordered-lane-adjacent-0'))

    def test_ordered_source_must_match_the_actual_consumer_demand(self):
        import copy
        for demanded, allowed in (('#base', False), ('#ordered', True)):
            obj, op, p, _ = self.space(bits=32)
            base = dict(register=[], lane=[[1 << i] for i in range(6)], warp=[], block=[])
            ordered = copy.deepcopy(base)
            ordered['lane'][0], ordered['lane'][1] = ordered['lane'][1], ordered['lane'][0]
            p.update(shape=[64], element_type='f32', encoding_kind='blocked', physical=base)
            p['candidates'].append(dict(encoding='#ordered', family='ordered-lane-adjacent-0',
                                       encoding_kind='linear', physical=ordered))
            consumer = dict(p, value_id='converted', encoding=demanded, candidates=[],
                            encoding_kind='linear' if demanded == '#ordered' else 'blocked',
                            physical=ordered if demanded == '#ordered' else base)
            obj.catalog['operations'].extend([
                dict(id='convert', name='ttg.convert_layout', kind='transfer', operands=[p], results=[consumer]),
                dict(id='gather', name='tt.gather', kind='constrained-collective', operands=[consumer], results=[],
                     semantic_roles={'gather-source': [{'side': 'operand', 'index': 0}]})])
            obj.graph = prop.GraphIndex(obj.catalog)
            obj.physical = physical.PhysicalLayoutIndex(obj.catalog)
            with self.subTest(demand= demanded):
                self.assertEqual(obj._independent_source(op, p, 'ordered-lane-adjacent-0', '#ordered'), allowed)

    def test_natural_and_compute_sources_are_not_transport_width_sweeps(self):
        obj, op, port, _ = self.space()
        self.assertTrue(obj._independent_source(op, port, 'natural-anchor'))
        self.assertTrue(obj._independent_source(op, port, 'reduction-register-vector-256'))

    def test_arrival_neighbourhoods_do_not_become_primitive_sources(self):
        obj, op, port, _ = self.space()
        for family in ('guided-footprint-lane-register-step', 'reduction-axis-local-pair',
                       'reduction-kept-grain-local-pair-survivor'):
            self.assertFalse(obj._independent_source(op, port, family))

    def resource_space(self, grain, *, known_parent=True):
        base = dict(register=[[0, 64]], lane=[[0, 1 << i] for i in range(6)],
                    warp=[[1, 0], [0, 0], [0, 0], [0, 0]], block=[])
        registers = [[0, 1 << i] for i in range(grain.bit_length() - 1)]
        lanes = [[0, grain << i] for i in range((128 // grain).bit_length() - 1)]
        lanes.append([1, 0])
        lanes.extend([[0, 0]] * (6 - len(lanes)))
        parent = dict(register=registers, lane=lanes, warp=[[0, 0] for _ in range(4)], block=[])
        import copy
        child = copy.deepcopy(parent)
        child['register'][-1], child['warp'][-1] = child['warp'][-1], child['register'][-1]
        candidates = [dict(encoding='#child', family='resource-register-warp-replica-exchange',
                           encoding_kind='linear', physical=child)]
        if known_parent:
            candidates.append(dict(encoding='#parent', family='memory-register-group-'+str(grain),
                encoding_kind='blocked', geometry={'order': [1, 0], 'size_per_thread': [1, grain]}, physical=parent))
        p = dict(tensor=True, value_id='value', shape=[2, 128], element_type='f16', element_bits=16,
                 encoding='#base', encoding_kind='blocked', physical=base,
                 geometry={'order': [1, 0], 'size_per_thread': [1, 1]}, candidates=candidates)
        op = dict(id='load', name='tt.load', kind='soft-memory', operands=[], results=[p])
        obj = object.__new__(space_mod.LocalCandidateSpace)
        obj.catalog = {'operations': [op]}
        obj.graph = prop.GraphIndex(obj.catalog)
        obj.physical = physical.PhysicalLayoutIndex(obj.catalog)
        obj.packing = {}
        return obj, op, p

    def test_resource_swap_from_full_transport_endpoint_remains_a_source(self):
        obj, op, p = self.resource_space(8)
        self.assertTrue(obj._independent_source(op, p, 'resource-register-warp-replica-exchange', '#child'))
        self.assertNotEqual(obj.physical.port_key(p, '#parent'), obj.physical.port_key(p, '#child'))

    def test_resource_swap_does_not_multiply_the_intermediate_transport_axis(self):
        obj, op, p = self.resource_space(4)
        self.assertFalse(obj._independent_source(op, p, 'resource-register-warp-replica-exchange', '#child'))

    def test_unknown_resource_origin_is_kept_conservatively(self):
        obj, op, p = self.resource_space(4, known_parent=False)
        self.assertTrue(obj._independent_source(op, p, 'resource-register-warp-replica-exchange', '#child'))

    def memory_profile_space(self, *, coupled=False):
        def p(value, shape, encoding, target):
            return dict(tensor=True, value_id=value, shape=list(shape), encoding=encoding,
                        element_type='f32', element_bits=32, candidates=[dict(
                            encoding=target, family='memory-register-group-4',
                            geometry={'size_per_thread': [4]})])
        a = p('a', (64,), '#base-a', '#left')
        b = p('b', (64,) if coupled else (8, 8), '#base-a' if coupled else '#base-b', '#right')
        shaped = dict(b, value_id='shaped', candidates=[])
        result = dict(b, value_id='sum', candidates=[])
        ops = [dict(id='a', name='tt.load', kind='soft-memory', operands=[], results=[a],
                    semantic_roles={'load-value': [{'side': 'result', 'index': 0}]}),
               dict(id='b', name='tt.load', kind='soft-memory', operands=[], results=[b],
                    semantic_roles={'load-value': [{'side': 'result', 'index': 0}]})]
        if not coupled:
            ops.append(dict(id='reshape', name='tt.reshape', kind='transfer', operands=[a], results=[shaped]))
        ops.append(dict(id='add', name='arith.addf', kind='transfer',
                        operands=[a if coupled else shaped, b], results=[result]))
        catalog = dict(schema='hcu-layout-catalog.v1', target='hip:gfx936', num_warps=1,
                       wave_size=64, module_fingerprint='profiles', layout_links=[], operations=ops)
        def infer(ident, side, index, encoding):
            if ident in ('a', 'b'):
                cfgs = [dict(id=key, operands=[], results=[encoding])
                        for key in (('a', 'b') if coupled else (ident,))]
            elif ident == 'reshape':
                changed = encoding in ('#left', '#right')
                cfgs = [dict(id=ident, operands=['#left' if changed else '#base-a'],
                             results=['#right' if changed else '#base-b'])]
            else:
                cfgs = [dict(id=ident, operands=[encoding, encoding], results=[encoding])]
            return dict(schema='hcu-local-layout-config.v1', block_arguments={}, configurations=cfgs)
        memo = prop.InferenceMemo(infer)
        closure = prop.close_layout_candidates(catalog, memo, domain_cap=None)
        return space_mod.LocalCandidateSpace(catalog, closure, memo)

    def test_one_transaction_profile_coordinates_distinct_tensor_shapes(self):
        obj = self.memory_profile_space()
        plans = [spec for spec, _ in obj.iter_specifications()]
        choices = [({op['id']: op for op in spec['operations']}) for spec in plans]
        self.assertTrue(any(ops['a']['results'] == ['#left'] and ops['b']['results'] == ['#right'] for ops in choices))
        self.assertTrue(all((ops['a']['results'] == ['#left']) == (ops['b']['results'] == ['#right']) for ops in choices))
        self.assertGreater(obj.statistics['memory_strategy_profiles'], 0)

    def test_native_coupling_conflict_decomposes_profile_instead_of_losing_sources(self):
        obj = self.memory_profile_space(coupled=True)
        choices = [{op['id']: op for op in spec['operations']} for spec, _ in obj.iter_specifications()]
        self.assertTrue(any(ops['a']['results'] == ['#left'] for ops in choices))
        self.assertTrue(any(ops['b']['results'] == ['#right'] for ops in choices))
        self.assertFalse(any(ops['a']['results'] == ['#left'] and ops['b']['results'] == ['#right'] for ops in choices))
        self.assertGreater(obj.statistics['ownership_source_omissions'].get('incompatible-memory-profile-fallback', 0), 0)

    def metadata_graph(self, endpoint, *, floating=False):
        p = dict(tensor=True, value_id='index', encoding='#base', shape=[16],
                 element_type='i32', element_bits=32, candidates=[])
        result = dict(p, value_id='used', element_type='f32' if floating else 'i32')
        root = dict(id='reduce', name='tt.reduce', kind='reduction-input', operands=[dict(p, value_id='input')],
                    results=[p], semantic_roles={'reduce-result': [{'side': 'result', 'index': 0}]})
        if endpoint == 'address':
            user = dict(id='user', name='tt.load', kind='soft-memory', operands=[p], results=[result],
                        semantic_roles={'offsets': [{'side': 'operand', 'index': 0}]})
        elif endpoint == 'payload':
            user = dict(id='user', name='tt.store', kind='soft-memory', operands=[p], results=[],
                        semantic_roles={'store-value': [{'side': 'operand', 'index': 0}]})
        else:
            user = dict(id='user', name='arith.sitofp' if floating else 'external.call',
                        kind='transfer' if floating else 'boundary', operands=[p], results=[result])
        obj = object.__new__(space_mod.LocalCandidateSpace)
        obj.catalog = {'operations': [root, user]}
        obj.graph = prop.GraphIndex(obj.catalog)
        obj.packing = {}
        return obj, root

    def test_integer_address_reduction_belongs_to_memory_interface(self):
        obj, root = self.metadata_graph('address')
        self.assertFalse(obj._independent_source(root, root['operands'][0], 'natural-anchor'))

    def test_integer_payload_reduction_retains_ownership_source(self):
        obj, root = self.metadata_graph('payload')
        self.assertTrue(obj._independent_source(root, root['operands'][0], 'natural-anchor'))

    def test_unknown_metadata_user_is_a_conservative_boundary(self):
        obj, root = self.metadata_graph('unknown')
        self.assertTrue(obj._independent_source(root, root['operands'][0], 'natural-anchor'))

    def test_numeric_cast_of_integer_result_is_payload(self):
        obj, root = self.metadata_graph('cast', floating=True)
        self.assertTrue(obj._independent_source(root, root['operands'][0], 'natural-anchor'))


if __name__ == '__main__':
    unittest.main()
