import copy
from dataclasses import replace
import importlib
import itertools
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package
load_package()
c = importlib.import_module(PACKAGE_NAME + '.contracts')
p = importlib.import_module(PACKAGE_NAME + '.propagation')
n = importlib.import_module(PACKAGE_NAME + '.native')
a = importlib.import_module(PACKAGE_NAME + '.candidates')
s = importlib.import_module(PACKAGE_NAME + '.candidate_space')


def fixture(count=4):
    def port(value):
        return {'tensor': True, 'value_id': value, 'encoding': '#base', 'shape': [64],
                'candidates': [{'encoding': '#new', 'family': 'blocked-structural'}]}
    catalog = {'schema': 'hcu-layout-catalog.v1', 'target': 'hip:gfx936', 'wave_size': 64,
               'num_warps': 4, 'module_fingerprint': 'catalog', 'layout_links': [], 'operations': []}
    for i in range(count):
        catalog['operations'].append({'id': 'op%d' % i, 'name': 'tt.load', 'kind': 'soft-memory',
            'operands': [port('ptr%d' % i)], 'results': [port('value%d' % i)],
            'semantic_roles': {'load-value': [{'side': 'result', 'index': 0}]}})
    def infer(operation, side, index, encoding):
        if encoding not in ('#base', '#new'): raise ValueError('Rejected encoding')
        return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                'configurations': [{'id': operation, 'operands': [encoding], 'results': [encoding]}]}
    memo = p.InferenceMemo(infer)
    closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
    return catalog, memo, closure


class CandidateSpaceTests(unittest.TestCase):
    def test_independent_anchors_are_additive_not_cartesian(self):
        catalog, memo, closure = fixture()
        specs = list(s.LocalCandidateSpace(catalog, closure, memo).iter_specifications())
        self.assertEqual(len(specs), 5)
        self.assertFalse(any(all(op['results'] == ['#new'] for op in spec['operations']) for spec, _ in specs))
        for spec, _ in specs:
            self.assertEqual(len(spec['operations']), 4)
            for op in spec['operations']: self.assertEqual(op['operands'], op['results'])
        self.assertEqual(specs[0][0], n.baseline_materialization(catalog))

    def test_post_pipeline_clones_adopt_one_source_anchor_layout_together(self):
        catalog, _, _ = fixture(2)
        for op in catalog['operations']:
            op['kind'] = 'coupled-compute'; op['name'] = 'tt.dot'; op['lineage_ids'] = ['source-dot']
            op['semantic_roles'] = {'mma-result': [{'side': 'result', 'index': 0}]}
        def infer(operation, side, index, encoding):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': operation, 'operands': [encoding], 'results': [encoding]}]}
        memo = p.InferenceMemo(infer); closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        space = s.LocalCandidateSpace(catalog, closure, memo, late_pipeline=True)
        plans = list(space.iter_specifications())
        self.assertEqual(len(plans), 2)
        self.assertEqual(plans[0][0], space.baseline)
        self.assertTrue(all(op['results'] == ['#new'] for op in plans[1][0]['operations']))
        self.assertTrue(plans[1][1].startswith('post-pipeline:'))

    def test_baseline_equivalent_seed_keeps_recipe_without_another_layout(self):
        catalog, memo, _ = fixture(1)
        catalog['operations'][0]['results'][0]['candidates'] = [
            {'encoding': '#base', 'family': 'reduction-register-vector-256'}]
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        plans = list(space.iter_specifications())
        self.assertEqual(len(plans), 1)
        self.assertEqual(len(space.roots), 1)
        self.assertTrue(any('reduction-register-vector-256' in name
                            for name in space.recipe_aliases[c.identity(space.baseline)]))

    def test_rejected_seeds_never_enter_the_legal_domain(self):
        catalog, memo, _ = fixture(1)
        catalog['operations'][0]['results'][0]['candidates'].append({'encoding': '#invalid', 'family': 'test'})
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        self.assertNotIn('#invalid', closure.port_domains[('op0', 'result', 0)])
        self.assertGreater(closure.unsupported_boundaries, 0)

    def test_more_than_64_encodings_are_not_first_n_pruned(self):
        catalog, _, _ = fixture(1)
        catalog['operations'][0]['results'][0]['candidates'] = [
            {'encoding': '#e%d' % i, 'family': 'structural'} for i in range(80)]
        def infer(op, side, index, enc):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': op, 'operands': [enc], 'results': [enc]}]}
        closure = p.close_layout_candidates(catalog, p.InferenceMemo(infer), domain_cap=None)
        self.assertFalse(closure.truncated)
        self.assertEqual(len(closure.port_domains[('op0', 'result', 0)]), 82)  # base/new + e0..e79

    def test_explicit_request_budget_remains_incomplete(self):
        catalog, memo, _ = fixture()
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None, request_cap=1)
        self.assertTrue(closure.truncated)

    def test_coupled_ports_cannot_be_cartesian_mixed(self):
        catalog, _, _ = fixture(1)
        catalog['operations'][0]['results'][0]['candidates'] = [{'encoding': '#b', 'family': 'reduction-register-vector'}]
        def infer(op, side, index, encoding):
            config = {'id': op, 'operands': ['#a' if encoding == '#b' else '#base'], 'results': [encoding]}
            return {'schema': 'hcu-local-layout-config.v1', 'configurations': [config], 'block_arguments': {}}
        memo = p.InferenceMemo(infer)
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        values = [spec['operations'][0] for spec, _ in s.LocalCandidateSpace(catalog, closure, memo).iter_specifications()]
        self.assertIn({'id': 'op0', 'operands': ['#a'], 'results': ['#b']}, values)
        self.assertNotIn({'id': 'op0', 'operands': ['#a'], 'results': ['#base']}, values)

    def test_unrooted_loop_fields_do_not_invent_independent_choices(self):
        catalog, _, _ = fixture(1)
        port = copy.deepcopy(catalog['operations'][0]['results'][0])
        catalog['operations'] = [
            {'id': 'loop', 'name': 'scf.for', 'kind': 'boundary', 'operands': [dict(port, value_id='init0'), dict(port, value_id='init1')],
             'results': [dict(port, value_id='out0'), dict(port, value_id='out1')]},
            {'id': 'yield', 'name': 'scf.yield', 'kind': 'boundary',
             'operands': [dict(port, value_id='loop.region0.block0.arg1'), dict(port, value_id='loop.region0.block0.arg2')], 'results': []}]
        catalog['block_arguments'] = {'loop.region0.block0.arg1': '#base', 'loop.region0.block0.arg2': '#base'}
        catalog['layout_links'] = [[f'loop:operand:{i}', f'loop:result:{i}', f'yield:operand:{i}', f'arg:loop.region0.block0.arg{i+1}'] for i in range(2)]
        domains = {('loop', 'result', 0): {'#new': 'propagated'}, ('loop', 'result', 1): {'#other': 'propagated'}}
        space = s.LocalCandidateSpace(catalog, p.LayoutClosure(domains, (), False, 0, 0))
        specs = list(space.iter_specifications())
        self.assertEqual(len(specs), 1)
        for spec, _ in specs: self.assertTrue(space.valid_links(spec))
        self.assertEqual(specs[0][0], n.baseline_materialization(catalog))

    def test_inconsistent_linked_baseline_is_rejected(self):
        catalog, _, closure = fixture(2)
        catalog['operations'][1]['results'][0]['encoding'] = '#different'
        catalog['layout_links'] = [['op0:result:0', 'op1:result:0']]
        with self.assertRaisesRegex(c.ContractError, 'linked SCF'):
            s.LocalCandidateSpace(catalog, closure)


    def test_disconnected_padding_and_compute_sinks_exchange_typed_ownership(self):
        catalog,_,_=fixture(2)
        for i,op in enumerate(catalog['operations']):
            value=copy.deepcopy(op['operands'][0]);value['value_id']='computed%d'%i
            value['shape']=[4];value['element_type']='f32';value['candidates']=[]
            address=copy.deepcopy(value);address['value_id']='pointer%d'%i;address['source_roots']=[7]
            op['operands']=[value,address];op['results']=[];op['name']='tt.store'
            op['semantic_roles']={'store-value':[{'side':'operand','index':0}], 'address':[{'side':'operand','index':1}]}
        catalog['operations'][0]['operands'][0]['candidates']=[{'encoding':'#slice','family':'native-view'}]
        def infer(op,side,index,encoding):
            return {'schema':'hcu-local-layout-config.v1','block_arguments':{},
                    'configurations':[{'id':op,'operands':[encoding,encoding],'results':[]}]}
        closure=p.close_layout_candidates(catalog,p.InferenceMemo(infer),domain_cap=None)
        self.assertIn('#slice',closure.port_domains[('op1','operand',0)])
        space=s.LocalCandidateSpace(catalog,closure,p.InferenceMemo(infer))
        specification=n.baseline_materialization(catalog)
        specification['operations'][0]['operands']=['#slice','#slice']
        coherent=list(space._coherent_sink_peers(specification))
        self.assertTrue(any(all(op['operands']==['#slice','#slice']for op in spec['operations'])for spec,_ in coherent))
        catalog['operations'][1]['operands'][1]['source_roots']=[9]
        closure=p.close_layout_candidates(catalog,p.InferenceMemo(infer),domain_cap=None)
        self.assertNotIn('#slice',closure.port_domains[('op1','operand',0)])

    def test_sink_cohorts_do_not_relayout_differently_shaped_outputs(self):
        catalog,_,_=fixture(2)
        for i,op in enumerate(catalog['operations']):
            op['name']='tt.store';op['results']=[]
            op['semantic_roles']={'store-value':[{'side':'operand','index':0}]}
            op['operands'][0]['shape']=[4 if i==0 else 512]
            op['operands'][0]['element_type']='f32'
        def infer(op,side,index,encoding):
            return {'schema':'hcu-local-layout-config.v1','block_arguments':{},
                    'configurations':[{'id':op,'operands':[encoding],'results':[]}]}
        memo=p.InferenceMemo(infer);closure=p.close_layout_candidates(catalog,memo,domain_cap=None)
        space=s.LocalCandidateSpace(catalog,closure,memo)
        self.assertFalse(space.sink_peers)
        self.assertTrue(all(sum(op != original for op, original in zip(spec['operations'], space.baseline['operations'])) <= 1
                            for spec, _ in space.iter_specifications()))

    def test_original_full_pipeline_is_an_immutable_clone_not_prefix_rewrite(self):
        from types import SimpleNamespace
        compiler_module=importlib.import_module(PACKAGE_NAME+'.compiler')
        catalog,_,_=fixture(1)
        compiler=compiler_module.KernelCompiler.__new__(compiler_module.KernelCompiler)
        compiler.original_pipeline=True;compiler.catalog=catalog;compiler.context=object()
        compiler.planning=SimpleNamespace(verify=lambda:True)
        def clone(module):return SimpleNamespace(verify=lambda:True)
        def forbidden(*args):raise AssertionError('prefix rewriter must not run on final baseline')
        compiler.hcu=SimpleNamespace(layout=SimpleNamespace(clone=clone,materialize=forbidden))
        specification=n.baseline_materialization(catalog)
        result=compiler.materialize(specification)
        self.assertIsNot(result,compiler.planning)
        specification['operations'][0]['results'][0]='#new'
        with self.assertRaisesRegex(c.ContractError,'cannot be edited'):compiler.materialize(specification)

    def test_store_frontier_can_keep_compute_and_change_two_sinks_together(self):
        from test_propagation import catalog as source_catalog,infer_mock
        catalog=source_catalog();store=catalog['operations'][2]
        catalog['operations'][0]['semantic_roles']={'load-value':[{'side':'result','index':0}]}
        store['semantic_roles']={'store-value':[{'side':'operand','index':1}]}
        other=copy.deepcopy(store);other['id']='op4';catalog['operations'].append(other)
        memo=p.InferenceMemo(infer_mock(catalog));closure=p.close_layout_candidates(catalog,memo,domain_cap=None)
        space=s.LocalCandidateSpace(catalog,closure,memo)
        candidates=list(itertools.islice(space.iter_specifications(),64))
        self.assertTrue(any(spec['operations'][1]['results']==['#new']and
                            spec['operations'][2]['operands']==['#base','#base']and
                            spec['operations'][4]['operands']==['#base','#base']for spec,_ in candidates))
        self.assertTrue(any(':joint-boundary' in family for _, family in candidates))

    def test_original_store_frontier_does_not_rewind_adopted_producers(self):
        from test_propagation import catalog as source_catalog, infer_mock
        catalog = source_catalog()
        catalog['operations'][0]['semantic_roles'] = {'load-value': [{'side': 'result', 'index': 0}]}
        catalog['operations'][2]['semantic_roles'] = {'store-value': [{'side': 'operand', 'index': 1}]}
        memo = p.InferenceMemo(infer_mock(catalog))
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        derived = p.derive_complete_plan(catalog, memo, ('op0', 'result', 0, '#new')).specification
        retained = space._retained_store_frontier(derived)
        self.assertEqual(retained['operations'][0]['results'], ['#new'])
        self.assertEqual(retained['operations'][1]['results'], ['#new'])
        self.assertEqual(retained['operations'][2]['operands'], ['#base', '#base'])
        self.assertEqual(len(retained['operations']), len(derived['operations']))
        self.assertEqual(derived['operations'][2]['operands'], ['#new', '#new'])

    def test_index_coalescing_is_one_common_frontier_not_per_load_product(self):
        catalog, _, _ = fixture(3)
        for op in catalog['operations']:
            op['results'][0]['candidates'] = [{'encoding': '#index', 'family': 'index-coalescing'}]
        def infer(op, side, index, encoding):
            return {'schema': 'hcu-local-layout-config.v1', 'block_arguments': {},
                    'configurations': [{'id': op, 'operands': [encoding], 'results': [encoding]}]}
        memo = p.InferenceMemo(infer)
        closure = p.close_layout_candidates(catalog, memo, domain_cap=None)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        proposals = list(space.iter_specifications())
        self.assertEqual(len(space.roots), 3)  # Only the natural roots.
        self.assertEqual(len(proposals), 2)  # Not 2**3 index choices.
        self.assertTrue(all(op['results'] == ['#index'] for op in proposals[1][0]['operations']))
        self.assertEqual(proposals[1][1], 'planning-baseline:index-frontier')

    def test_store_frontier_leaves_scalar_fixed_effects_untouched(self):
        catalog, memo, closure = fixture(1)
        catalog['operations'].append({'id': 'scalar-store', 'name': 'tt.store', 'kind': 'soft-memory',
            'operands': [{'tensor': False, 'value_id': 'scalar-pointer'}, {'tensor': False, 'value_id': 'scalar-value'}],
            'results': [], 'semantic_roles': {'store-value': [{'side': 'operand', 'index': 1}]}})
        space = s.LocalCandidateSpace(catalog, closure, memo)
        values = list(space.iter_specifications())
        self.assertEqual(len(values), 2)
        self.assertTrue(all('scalar-store' not in {op['id'] for op in spec['operations']} for spec, _ in values))

    def test_preserved_store_is_a_conversion_boundary_not_a_global_pin(self):
        from test_propagation import catalog as source_catalog, infer_mock
        source=source_catalog();source['operations'][2]['semantic_roles']={'store-value':[{'side':'operand','index':1}]}
        derived=p.derive_complete_plan(source,p.InferenceMemo(infer_mock(source)),('op1','result',0,'#new'),
            policy=p.PropagationPolicy(preserve_stores=True))
        self.assertEqual(derived.specification['operations'][1]['results'],['#new'])
        self.assertEqual(derived.specification['operations'][2]['operands'],['#base','#base'])
        self.assertTrue(derived.boundary_conversions)

    def test_two_dimensional_broadcast_scale_is_not_frozen_as_bulk_matrix(self):
        catalog, _, _ = fixture(2)
        for op in catalog['operations']:
            op['results'][0]['shape']=[128,64]
            op['memory_access']={'varying_axes':[1],'constancy':[128,1],'shape':[128,64]}
        # Connect two memory anchors through a pure transfer; the non-root
        # broadcast scale must accept incoming ownership under the bulk policy.
        catalog['operations'][1]['operands'][0]['value_id']='value0'
        def infer(op,side,index,encoding):
            return {'schema':'hcu-local-layout-config.v1','block_arguments':{},
                    'configurations':[{'id':op,'operands':[encoding],'results':[encoding]}]}
        memo=p.InferenceMemo(infer)
        result=p.derive_complete_plan(catalog,memo,('op1','result',0,'#new'),
            policy=p.PropagationPolicy(preserve_bulk_global_loads=True))
        self.assertEqual(result.specification['operations'][0]['results'],['#new'])
        catalog['operations'][0]['memory_access']['varying_axes']=[0,1]
        result=p.derive_complete_plan(catalog,memo,('op1','result',0,'#new'),
            policy=p.PropagationPolicy(preserve_bulk_global_loads=True))
        self.assertEqual(result.specification['operations'][0]['results'],['#base'])

    def test_while_block_arguments_keep_separate_before_and_after_sides(self):
        catalog, _, _ = fixture(1)
        catalog['operations'][0]['name'] = 'scf.while'
        port = copy.deepcopy(catalog['operations'][0]['operands'][0])
        catalog['operations'].append({'id':'body','name':'arith.addf','kind':'transfer',
            'operands':[dict(port,value_id='op0.region0.block0.arg0'),dict(port,value_id='op0.region1.block0.arg1')],
            'results':[]})
        graph=p.GraphIndex(catalog)
        self.assertEqual(graph.producer('op0.region0.block0.arg0'),('op0','before_arg',0))
        self.assertEqual(graph.producer('op0.region1.block0.arg1'),('op0','after_arg',1))

    def test_many_independent_anchors_still_have_linear_cardinality(self):
        catalog, memo, closure = fixture(32)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        proposals = list(space.iter_specifications())
        self.assertEqual(len(proposals), 33)
        self.assertEqual(len(space.roots), 64)

    def test_closure_transfers_do_not_become_independent_source_seeds(self):
        catalog, memo, closure = fixture(1)
        catalog['operations'][0]['results'][0]['candidates'] = []
        space = s.LocalCandidateSpace(catalog, closure, memo)
        self.assertEqual(len(space.roots), 1)
        self.assertEqual(len(list(space.iter_specifications())), 1)


class CandidateCollectionTests(unittest.TestCase):
    def make(self, root, *, calls=1, truncated=False, **limits):
        catalog, memo, closure = fixture()
        source = Path(root) / 'source.ttir'; source.write_text('test TTIR for fake native provider')
        tensor = c.TensorSpec('x', (64,), 'f32', (1,), 'storage')
        graph = c.OperatorGraph('entry', tuple(c.KernelCall('call%d' % i, a.file_sha256(source), ('x',), (1, 1, 1), 'source')
                    for i in range(calls)), (), tuple('call%d' % i for i in range(calls)), (tensor,))
        relations = list(closure.local_configurations)
        response = {'schema': 'hcu-candidate-worker.v1', 'catalog': catalog, 'compilation_identity': 'compiler',
                    'inference_requests': [(key, next(i for i, value in enumerate(relations) if value == result))
                                           for key, result in memo.cache.items()],
                    'closure': {'port_domains': [{'operation': k[0], 'side': k[1], 'index': k[2], 'encodings': v}
                                                for k, v in closure.port_domains.items()],
                                'local_configurations': relations, 'truncated': truncated,
                                'requests': closure.requests, 'unsupported_boundaries': 0}}
        sources = {call.id: a.KernelSource(source, {'num_warps': 4}) for call in graph.calls}
        with patch.object(a.CandidateWorkers, 'run', return_value=response) as discover:
            result = a.CandidateCollection(graph, sources, Path(root) / 'collection',
                a.CandidateLimits(topologies=(4,), **limits))
            discover.assert_not_called()
            result.discover()
        return result

    def test_inline_assembly_never_gets_an_unproven_alternative_topology(self):
        with tempfile.TemporaryDirectory() as root:
            original = self.make(root)
            response = {
                'schema':'hcu-candidate-worker.v1','catalog':dict(original.spaces[next(iter(original.spaces))][0][0].catalog),
                'closure':{},'compilation_identity':'unused'}
            response['catalog']['operations'] = [{'id':'asm','name':'tt.elementwise_inline_asm'}]
            original.directory = Path(root)/'second'
            source = next(iter(original.sources.values()))
            def run(request):
                if request['options']['num_warps']==4:
                    # Reuse a valid original discovery response, without
                    # pretending that the physical instruction is transferable.
                    space, context, _ = original.spaces[source.id][0]
                    raw=space.closure
                    return {'schema':'hcu-candidate-worker.v1','catalog':space.catalog,
                        'compilation_identity':context.compilation_identity,'inference_requests':[],
                        'closure':{'port_domains':[], 'local_configurations':raw.local_configurations,
                                   'truncated':False,'requests':raw.requests,'unsupported_boundaries':0}}
                return response
            with patch.object(a.CandidateWorkers,'run',side_effect=run):
                collection=a.CandidateCollection(original.graph,original.sources,original.directory,
                    a.CandidateLimits(topologies=(1,4)))
                collection.discover()
            self.assertEqual(len(collection.spaces[source.id]),1)
            self.assertTrue(any(row.get('status')=='unsupported_topology' for row in collection.report['diagnostics']))


    def test_tensorless_kernel_retains_only_original_topology(self):
        with tempfile.TemporaryDirectory() as root:
            original = self.make(root)
            source = next(iter(original.sources.values()))
            catalog = copy.deepcopy(original.spaces[source.id][0][0].catalog)
            for op in catalog['operations']:
                for port in op['operands'] + op['results']:
                    port['tensor'] = False
                    port.pop('encoding', None)
                    port.pop('candidates', None)
            calls = []
            def run(request):
                calls.append(request['options']['num_warps'])
                return {'schema': 'hcu-candidate-worker.v1', 'catalog': catalog,
                        'compilation_identity': 'scalar-compiler', 'inference_requests': [],
                        'closure': {'port_domains': [], 'local_configurations': [], 'truncated': False,
                                    'requests': 0, 'unsupported_boundaries': 0}}
            with patch.object(a.CandidateWorkers, 'run', side_effect=run):
                with a.CandidateCollection(original.graph, original.sources, Path(root) / 'scalar',
                        a.CandidateLimits(topologies=(1, 2, 4, 8, 16))) as collection:
                    collection.discover()
                    self.assertEqual(calls, [4])
                    self.assertEqual(len(list(collection.iter_kernel_plans())), 1)

    def test_source_identity_is_bound_throughout_verification(self):
        with tempfile.TemporaryDirectory() as root, self.make(root) as pool:
            source = pool.sources['call0']
            stream = pool.iter_kernel_plans()
            next(stream)
            source.options['num_stages'] = 7
            with self.assertRaisesRegex(c.ContractError, 'changed during candidate verification'):
                list(stream)
            self.assertNotIn(pool._source_key(source), pool.exhausted)

    def test_matrix_trials_use_physical_order_before_acceptance(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root, self.make(root) as pool:
            plan = next(iter(pool.iter_kernel_plans()))
            original = pool.variants[plan.id]
            context = SimpleNamespace(structural_mode='identity', normalization_supported=True)
            space = SimpleNamespace(late_pipeline=True)
            pending = {}
            for revision in ('build-one', 'build-two'):
                variant = replace(original, plan=replace(plan, compilation_identity=revision))
                key = variant.plan.id
                pending[key] = variant
                edit = a.describe(variant)
                pool.trial_policy.edits[key] = replace(edit, geometry=replace(edit.geometry, matrices=(object(),)))
            self.assertEqual(len(pending), 2)
            observed = []
            def capture(keys, check):
                observed.extend(pool.trial_policy.edits[k].order for k in keys)
                return ()
            with patch.object(pool.trial_policy, 'local_trials', side_effect=capture):
                self.assertEqual(list(pool._verification_trials(pending, space, context, None)), [])
            order = a.assignment_order(a.pack_candidate_record(plan, original.specification))
            self.assertTrue(order)
            self.assertEqual(observed, [order, order])
            self.assertTrue(set(pending).isdisjoint(pool.variants))

    def test_repeated_sources_have_both_single_and_coordinated_assignments(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root, calls=2)
            plans = list(collection.iter_operator_plans())
            self.assertEqual(len(plans), 13)
            self.assertEqual(collection.report['generated_operator_plans'], len(plans))
            self.assertEqual(collection.report['generated_kernel_plans'], len(collection.variants))
            # This fixture has no native worker files. Enumeration needs only progress I/O.
            self.assertEqual({path.name for path in collection.directory.iterdir()}, {'coordinator-progress.json'})
            self.assertEqual(collection.report['rule_summary']['primary_counts']['composition'], 4)
            self.assertTrue(collection.report['enumeration_exhausted'])
            self.assertEqual(collection.report['status'], 'complete')
            for plan in plans:
                self.assertEqual(len(plan.assignments), 2)
            self.assertTrue(any(len({variant for _, variant in plan.assignments}) == 2 for plan in plans))

    def test_equivalent_plans_keep_their_representative_without_writing_alias_files(self):
        with tempfile.TemporaryDirectory() as root, self.make(root) as pool:
            source = pool.sources['call0']
            ir = Path(root) / 'materialized.ttgir'
            ir.write_bytes(b'common verified IR')
            proof = dict(native_materialization_verified=True, materialized_ttgir=str(ir),
                         materialized_sha256=a.file_sha256(ir), codegen_context='same', continuation='final-ttgir')
            generate = pool._context_variants

            def equivalent(*args, **kwargs):
                for variant, accepted in generate(*args, **kwargs):
                    yield replace(variant, native_verification=proof), accepted

            with patch.object(pool, '_context_variants', side_effect=equivalent):
                representative, = pool.iter_kernel_plans()
            self.assertEqual(len(pool.raw_intents[source.id]), 5)
            self.assertEqual(set(pool.canonical_plan_ids.values()), {representative.id})
            self.assertEqual(pool.report['native_equivalent_count'], 4)
            self.assertFalse((pool.directory / 'equivalent-plans').exists())

    def test_deferred_handoff_retries_when_a_cover_witness_fails(self):
        for accepted in (True, False):
            with self.subTest(accepted=accepted), tempfile.TemporaryDirectory() as root, self.make(root) as collection:
                source = collection.sources['call0']
                _, context, _ = collection.spaces[source.id][0]
                context.normalization_supported = True
                verified = []
                witnesses = set()

                def trials(pending, *args):
                    keys = list(pending)
                    witnesses.add(keys[1])
                    return [(witnesses, set(keys[2:]))]

                def verify(source, context, options, pending):
                    for key, variant in pending.items():
                        verified.append(key)
                        ok = accepted or key not in witnesses
                        yield replace(variant, native_verification={'final_layout_verified': ok}), ok

                with patch.object(a, 'handoff_trials', side_effect=trials), \
                        patch.object(collection, '_verify_pending', side_effect=verify), \
                        patch.object(a.MaterializationIndex, 'find_or_add', return_value=None):
                    plans = list(collection.iter_kernel_plans())
                self.assertEqual(len(verified), 2 if accepted else 5)
                self.assertEqual(len(set(verified)), len(verified))
                self.assertEqual(len(plans), 2 if accepted else 4)
                self.assertEqual(collection.structure_stats['handoff:dense-pairing:avoided'], 3 if accepted else 0)

    def test_recheck_deferred_trials_after_alias_or_missing_receipt(self):
        for failure in ('alias', 'missing-proof', 'timeout', 'verified'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as root, self.make(root) as pool:
                source = pool.sources['call0']
                space, context, options = pool.spaces[source.id][0]
                context.normalization_supported = True
                batches = []

                def trials(pending, *_):
                    keys = list(pending)
                    yield 'region:register-footprint', {keys[1]}, set(keys[2:])

                def verify(source, context, options, pending):
                    if pending:
                        batches.append(list(pending))
                    if failure == 'timeout' and len(batches) == 2:
                        raise a.CandidateBudgetExceeded('retry deadline')
                    for key, variant in pending.items():
                        pool.canonical_plan_ids[key] = 'merged' if failure == 'alias' else key
                        proof = {'final_layout_verified': failure == 'verified'}
                        pool.variants[key] = replace(variant, native_verification=proof)
                        yield pool.variants[key], True

                with patch.object(pool, '_verification_trials', side_effect=trials), \
                        patch.object(pool, '_verify_pending', side_effect=verify):
                    stream = pool._context_variants(source, space, context, options)
                    if failure == 'timeout':
                        with self.assertRaises(a.CandidateBudgetExceeded):
                            list(stream)
                    else:
                        list(stream)
                self.assertEqual([len(b) for b in batches], [2] if failure == 'verified' else [2, 3])
                self.assertEqual(len(set().union(*batches)), sum(map(len, batches)))
                outcome = 'avoided' if failure == 'verified' else 'fallback'
                self.assertEqual(pool.structure_stats['region:register-footprint:' + outcome], 3)

    def test_origin_label_preserves_single_and_joint_edits(self):
        with tempfile.TemporaryDirectory() as root, self.make(root, calls=2) as collection:
            kernels = list(collection.iter_kernel_plans())
            key = kernels[-1].id
            family = 'propagated:coherent:input:structured:compute-io-direction'
            collection.variants[key] = replace(collection.variants[key], family=family)
            collection.recipe_aliases[key] = {family}
            plans = list(collection.iter_operator_plans())
            self.assertEqual(len(plans), 13)
            edits = [p.assignments for p in plans if key in dict(p.assignments).values()]
            self.assertEqual(len(edits), 3)
            self.assertIn((('call0', key), ('call1', key)), edits)
            self.assertEqual(collection.report['operator_admission'], dict(
                before=13, deferred=0, eligible=13, by_reason={}))
            self.assertTrue(collection.report['policy_complete'])
            self.assertEqual(set(collection.operator_aliases), {p.id for p in plans})
            self.assertEqual(list(collection.iter_operator_plans()), plans)
            self.assertEqual(collection.report['generated_operator_plans'], len(plans))
            self.assertEqual(len(collection.report['operator_source_policy_omissions']), 0)


    def test_global_empty_proof_only_elides_matching_factory_and_keeps_slots(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as root, self.make(root) as pool:
            source = next(iter(pool.sources.values()))
            space, ctx, options = pool.spaces[source.id][0]
            ctx.verification_supported = ctx.late_pipeline = True
            ctx.shared = SimpleNamespace(empty_factories={})
            ctx.structural_mode = 'shared-interfaces'
            spec = space.baseline
            plan = a._typed_plan(ctx, spec)
            base = a.CandidateVariant(plan, spec, source, options, 'planning-baseline')
            proof = dict(plan_id=plan.id, status='rejected', execution_status='completed',
                         empty_shared_factory='materialized-fingerprint')
            with patch.object(pool.workers, 'run', return_value={'verification': [proof]}):
                self.assertEqual(list(pool._verify_pending(source, ctx, options, {plan.id: base})), [(base, False)])
            target = replace(base, plan=replace(plan, compilation_identity='target'))
            other = replace(target, plan=replace(target.plan, block_argument_encodings=(('arg', '#other'),)))
            pending = {v.plan.id: v for v in (target, other)}
            def check(source, context, options, batch):
                return [(v, True) for v in batch.values()]
            with patch.object(pool, '_verify_native_batch', side_effect=check):
                ctx.structural_mode = 'shared-interfaces@op1'
                self.assertEqual(list(pool._verify_pending(source, ctx, options, pending)),
                                 [(target, False), (other, True)])
                ctx.structural_mode = 'shared-padded@op1'
                self.assertEqual(list(pool._verify_pending(source, ctx, options, pending)),
                                 [(target, True), (other, True)])
            self.assertEqual(pool.structure_stats['shared:empty-factory:avoided'], 1)

    def test_native_verification_yields_batches_after_collecting_late_aliases(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root)
            source = next(iter(collection.sources.values()))
            space, context, options = collection.spaces[source.id][0]
            context.verification_supported = True

            def specs():
                for i in range(9):
                    space.recipe_aliases[i] = {'initial'}
                    space.specification_intents[i] = {('initial', i)}
                    yield i, 'initial'
                space.recipe_aliases[0].add('late')
                space.specification_intents[0].add(('late', 0))

            def verify(request):
                ids = [row['plan_id'] for row in request['candidates']]
                return {'verification': [dict(plan_id=i, final_layout_verified=True,
                    status={1: 'rejected', 2: 'unfinished'}.get(i, 'accepted')) for i in ids]}

            from types import SimpleNamespace
            with patch.object(space.physical, 'specification_identity', side_effect=lambda i: i) as digest, \
                 patch.object(a, '_typed_plan', side_effect=lambda _, spec: SimpleNamespace(id=spec)), \
                 patch.object(a, 'pack_candidate_record', side_effect=lambda _, spec: spec), \
                 patch.object(collection.workers, 'run', side_effect=verify) as run:
                stream = collection._context_variants(source, space, context, options, specifications=specs())
                variant, accepted = next(stream)
                self.assertTrue(accepted)
                self.assertEqual(variant.plan.id, 0)
                self.assertEqual(collection.intent_recipes[0], {'initial', 'late'})
                self.assertEqual(collection.typed_intents[0], {('initial', 0), ('late', 0)})
                self.assertEqual(digest.call_count, 9)
                self.assertEqual(run.call_count, 1)
                self.assertEqual([(row.plan.id, ok) for row, ok in stream],
                                 [(1, False), *[(i, True) for i in range(3, 9)]])
                self.assertEqual([[r['plan_id'] for r in call.args[0]['candidates']] for call in run.call_args_list],
                                 [list(range(4)), list(range(4, 8)), [8]])
            self.assertFalse(collection.report['native_verification_complete'])
            self.assertEqual(collection.report['native_accepted_candidates'], 7)


    def test_late_descriptor_aliases_reuse_native_and_preserve_typed_occurrences(self):
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root)
            source = next(iter(collection.sources.values()))
            list(collection._source_plans(source))
            variant = next(iter(collection.variants.values()))
            space, context, options = collection.spaces[source.id][0]
            spec = variant.specification
            key = space.physical.specification_identity(spec)
            late = intents.TemplateIntent(intents.VariantKey(intents.TemplateKind.TRANSPORT, 'late-joint'),
                                          intents.BoundaryContract(closed=True))
            space.specification_intents[key].add(late)
            space.recipe_aliases[key].add('handoff:late')
            before = len(collection.plan_occurrences)
            with patch.object(a.CandidateWorkers, 'run', side_effect=AssertionError('Known plan reverified')):
                for item, accepted in collection._context_variants(source, space, context, options,
                        specifications=((spec, 'handoff:late'),)):
                    collection._record_variant(source, item, accepted)
            self.assertEqual(len(collection.plan_occurrences), before + 1)
            self.assertIn(late, collection.typed_intents[variant.plan.id])
            self.assertTrue(all('handoff:late' in occurrence.aliases
                for occurrence in collection.plan_occurrences if occurrence.plan_id == variant.plan.id))
            self.assertEqual(collection.canonical_plan_ids[variant.plan.id], variant.plan.id)

    def test_truncated_closure_never_becomes_complete(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root, truncated=True)
            list(collection.iter_operator_plans())
            self.assertEqual(collection.report['status'], 'incomplete')

    def test_early_iteration_is_not_reported_exhaustive(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root)
            iterator = collection.iter_operator_plans(); next(iterator); iterator.close()
            self.assertFalse(collection.report['enumeration_exhausted'])
            self.assertEqual(collection.report['generated_operator_plans'], 1)

    def test_deadline_is_explicit(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root); collection.deadline = time.monotonic() - 1
            with self.assertRaises(a.CandidateBudgetExceeded): list(collection.iter_kernel_plans())
            self.assertEqual(collection.report['status'], 'incomplete')

    def test_cached_source_domain_still_obeys_the_shared_deadline(self):
        with tempfile.TemporaryDirectory() as root, self.make(root) as collection:
            self.assertTrue(list(collection.iter_kernel_plans()))
            collection.deadline = time.monotonic() - 1
            with self.assertRaises(TimeoutError):
                list(collection.iter_kernel_plans())

    def test_cached_source_domain_preserves_original_only_policy(self):
        with tempfile.TemporaryDirectory() as root, self.make(root) as collection:
            plans = list(collection.iter_kernel_plans())
            source = next(iter(collection.sources.values()))
            collection.originals.setdefault(source.id, collection.variants[plans[0].id])
            expected = collection.originals[source.id].plan.id
            self.assertEqual([plan.id for plan in collection._source_plans(source, original_only=True)],
                             [expected])


    def test_no_model_import_during_collection_or_enumeration(self):
        import builtins
        original = builtins.__import__
        def guarded(name, *args, **kwargs):
            if any(part in name for part in ('cost_model_ttgir', 'model_adapter', 'selection')):
                raise AssertionError('Unexpected model import: ' + name)
            return original(name, *args, **kwargs)
        with tempfile.TemporaryDirectory() as root, patch('builtins.__import__', guarded):
            collection = self.make(root)
            self.assertEqual(len(list(collection.iter_operator_plans())), 5)
            self.assertFalse(collection.report['model_called'])
