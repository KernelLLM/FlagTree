import copy
from dataclasses import replace
import importlib
import itertools
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
from _support import PACKAGE_NAME, load_package
load_package()
products = importlib.import_module(PACKAGE_NAME + '.diagnostics.products')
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

    def test_fair_root_schedule_does_not_drain_one_geometry_family(self):
        from unittest.mock import patch
        domains = importlib.import_module(PACKAGE_NAME + '.diagnostics.domains')
        catalog, _, closure = fixture(4)
        values = {}
        for op in catalog['operations']:
            values[(op['id'], 'result', 0)] = {
                **{'#many%d' % i: 'anchor-exchange' for i in range(100)},
                '#canonical': 'blocked-vectorization'}
        closure = p.LayoutClosure(values, closure.local_configurations, False, 0, 0)
        with patch.object(domains, 'geometry_family', side_effect=lambda port, enc, family: family + ':' + enc):
            prefix = list(itertools.islice(domains.root_requests(catalog, closure, fair=True), 12))
        self.assertTrue(any(root[0] == 'op3' and root[3] == '#canonical' for root, _ in prefix))
        self.assertEqual(len({root for root, _ in domains.root_requests(catalog, closure, fair=True)}), 408)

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
    def make(self, root, *, calls=1, truncated=False, page_size=3, **limits):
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
            result = a.generate_layout_candidates(graph, sources, Path(root) / 'collection',
                a.CandidateLimits(topologies=(4,), page_size=page_size, **limits))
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
                collection=a.generate_layout_candidates(original.graph,original.sources,original.directory,
                    a.CandidateLimits(topologies=(1,4)))
                collection.discover()
            self.assertEqual(len(collection.spaces[source.id]),1)
            self.assertTrue(any(row.get('status')=='unsupported_topology' for row in collection.report['diagnostics']))

    def test_entire_source_is_sealed_before_first_suffix(self):
        with tempfile.TemporaryDirectory() as root:
            with self.make(root) as collection:
                source, = collection.sources.values()
                space, context, options = collection.spaces[source.id][0]
                second = copy.copy(context)
                second.compilation_identity = 'other-structure'
                collection.spaces[source.id].append((space, second, options))
                events = []
                construct = collection._build_variants
                verify = collection._verify_pending

                def build(*args, **kwargs):
                    events.append('build')
                    return construct(*args, **kwargs)

                def check(*args):
                    events.append('verify')
                    self.assertTrue((collection.directory / 'sealed-plans.json').is_file())
                    yield from verify(*args)

                with patch.object(collection, '_build_variants', side_effect=build), \
                     patch.object(collection, '_verify_pending', side_effect=check):
                    list(collection.iter_kernel_plans())
                self.assertEqual(events, ['build', 'build', 'verify', 'verify'])
                self.assertEqual(collection.report['sealed_candidates'], 10)

    def test_pages_are_not_total_budget(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root)
            pages = list(collection.pages())
            self.assertEqual(sum(map(len, pages)), 5)
            self.assertTrue(all(len(page) <= 3 for page in pages))
            self.assertEqual(len(collection.variants), 5)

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
                with a.generate_layout_candidates(original.graph, original.sources, Path(root) / 'scalar',
                        a.CandidateLimits(topologies=(1, 2, 4, 8, 16))) as collection:
                    collection.discover()
                    self.assertEqual(calls, [4])
                    self.assertEqual(len(list(collection.iter_kernel_plans())), 1)

    def test_cohort_recipes_cover_two_gemms_without_a_full_product(self):
        from types import SimpleNamespace
        graph = SimpleNamespace(calls=tuple(SimpleNamespace(id=str(i)) for i in range(8)))
        domains = {str(i): [SimpleNamespace(id=str(i) + '-base'), SimpleNamespace(id=str(i) + '-edit')]
                   for i in range(8)}
        roles = {str(i): {'coupled-compute'} for i in (2, 5)}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_key=lambda plan: plan.id.rsplit('-', 1)[-1]))
        self.assertEqual(len(plans), 8)
        desired = next(i for i, plan in enumerate(plans) if plan['2'].id.endswith('-edit') and
                       plan['5'].id.endswith('-edit') and all(plan[str(j)].id.endswith('-base') for j in (0,1,3,4,6,7)))
        self.assertLess(desired, 12)
        self.assertFalse(any(all(value.id.endswith('-edit') for value in plan.values()) for plan in plans))

    def test_repeated_sources_have_both_single_and_coordinated_assignments(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root, calls=2)
            plans = list(collection.iter_operator_plans())
            self.assertEqual(len(plans), 13)
            self.assertEqual(collection.report['rule_summary']['primary_counts']['composition'], 4)
            self.assertTrue(collection.report['enumeration_exhausted'])
            self.assertEqual(collection.report['status'], 'complete')
            for plan in plans:
                self.assertEqual(len(plan.assignments), 2)
            self.assertTrue(any(len({variant for _, variant in plan.assignments}) == 2 for plan in plans))

    def test_singleton_admission_preserves_joint_edits_and_precedes_explicit_limit(self):
        with tempfile.TemporaryDirectory() as root, self.make(root, calls=2, operator_plan_limit=11) as collection:
            kernels = list(collection.iter_kernel_plans())
            sealed = (collection.directory / 'sealed-plans.json').read_bytes()
            key = kernels[-1].id
            family = 'propagated:coherent:input:structured:compute-io-direction'
            collection.variants[key] = replace(collection.variants[key], family=family)
            collection.recipe_aliases[key] = {family}
            plans = list(collection.iter_operator_plans())
            self.assertEqual(len(plans), 11)
            self.assertEqual([p.assignments for p in plans if key in dict(p.assignments).values()],
                             [(('call0', key), ('call1', key))])
            self.assertEqual(collection.report['operator_admission'], dict(
                before=13, deferred=2, eligible=11, by_reason={'compute-io-direction': 2}))
            self.assertTrue(collection.report['policy_complete'])
            self.assertEqual(set(collection.operator_aliases), {p.id for p in plans})
            self.assertEqual(list(collection.iter_operator_plans()), plans)
            self.assertEqual(len(collection.report['operator_source_policy_omissions']), 2)
            self.assertEqual((collection.directory / 'sealed-plans.json').read_bytes(), sealed)

    def test_operator_limit_cannot_publish_a_partial_pool(self):
        with tempfile.TemporaryDirectory() as root:
            with self.make(root, calls=2, operator_plan_limit=5) as collection:
                plans = []
                with self.assertRaises(a.CandidateBudgetExceeded):
                    plans.extend(collection.iter_operator_plans())
                self.assertEqual(len(plans), 1)
                self.assertTrue(collection.report['discovery_complete'])
                self.assertFalse(collection.report['policy_complete'])
                self.assertFalse(collection.report['enumeration_exhausted'])
                self.assertEqual(collection.report['operator_candidate_budget']['eligible'], 13)
                self.assertFalse(collection.report['operator_candidate_budget']['all_verified_plans_included'])

    def test_operator_recipes_match_semantics_not_candidate_positions(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'), S(id='b')))
        def plan(name, recipe): return S(id=name, recipe=recipe)
        domains = {'a': [plan('a0', 'base'), plan('ar', 'reduction'), plan('av', 'vector')],
                   'b': [plan('b0', 'base'), plan('bv', 'vector'), plan('br', 'reduction')]}
        plans = list(products.complete_operator_products(graph, domains, {key:{'coupled-compute'} for key in domains}, proposal_key=lambda p: p.recipe))
        pairs = {(p['a'].id, p['b'].id) for p in plans}
        self.assertIn(('ar', 'br'), pairs)
        self.assertIn(('av', 'bv'), pairs)
        self.assertNotIn(('ar', 'bv'), pairs)
        self.assertEqual(len(plans), 3)

    def test_matching_names_do_not_cochange_unrelated_memory_kernels(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'), S(id='b')))
        domains = {key: [S(id=key+'0'), S(id=key+'1')] for key in ('a', 'b')}
        roles = {key: {'soft-memory'} for key in domains}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_key=lambda p: 'natural-anchor:soft-memory:0:result:0:cross-anchor'))
        self.assertEqual(len(plans), 3)
        self.assertFalse(any(p['a'].id == 'a1' and p['b'].id == 'b1' for p in plans))

    def test_matrix_operator_keeps_pure_io_auxiliaries_and_tunes_real_compute(self):
        from types import SimpleNamespace as S
        names = ('gemm', 'copy', 'sum', 'state')
        graph = S(calls=tuple(S(id=name) for name in names))
        domains = {name: [S(id=name+'0'), S(id=name+'1')] for name in names}
        roles = {'gemm': {'coupled-compute', 'matrix-instruction'}, 'copy': {'soft-memory'},
                 'sum': {'reduction-input'}, 'state': {'loop-state', 'soft-memory'}}
        plans = list(products.complete_operator_products(graph, domains, roles))
        self.assertTrue(all(plan['copy'].id == 'copy0' for plan in plans))
        self.assertTrue(any(plan['gemm'].id == 'gemm1' for plan in plans))
        self.assertTrue(all(plan['sum'].id == 'sum0' for plan in plans))
        self.assertTrue(all(plan['state'].id == 'state0' for plan in plans))

    def test_unlabeled_kernel_alternatives_are_not_zipped_by_ordinal(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'), S(id='b')))
        domains = {key: [S(id=key+'0'), S(id=key+'1')] for key in ('a', 'b')}
        plans = list(products.complete_operator_products(graph, domains))
        self.assertEqual(len(plans), 3)
        self.assertFalse(any(p['a'].id == 'a1' and p['b'].id == 'b1' for p in plans))

    def test_duplicate_recipe_variants_are_not_silently_overwritten(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'), S(id='b')))
        domains = {key: [S(id=key+'0'), S(id=key+'1'), S(id=key+'2')] for key in ('a', 'b')}
        plans = list(products.complete_operator_products(graph, domains, {key:{'reduction-input'} for key in domains}, proposal_key=lambda p: 'same-recipe'))
        pairs = {(p['a'].id, p['b'].id) for p in plans}
        self.assertIn(('a1', 'b1'), pairs)
        self.assertIn(('a2', 'b2'), pairs)
        self.assertEqual(len(plans), 3)

    def test_same_recipe_waves_are_co_planned_only_for_interacting_reductions(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='dx', buffers=('x',)), S(id='dw', buffers=('x',))))
        domains = {'dx': [S(id='dx-base', waves=4), S(id='dx8', waves=8)],
                   'dw': [S(id='dw-base', waves=4), S(id='dw2', waves=2)]}
        roles = {'dx': {'reduction-input'}, 'dw': {'reduction-input'}}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda p: ['row-or-column-reduction:128-bit'], topology_key=lambda p: p.waves))
        self.assertEqual(len(plans), 3)
        self.assertFalse(any(p['dx'].id == 'dx8' and p['dw'].id == 'dw2' for p in plans))
        graph.calls[1].buffers = ('unrelated',)
        independent = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda p: ['row-or-column-reduction:128-bit'], topology_key=lambda p: p.waves))
        self.assertEqual(len(independent), 3)

    def test_storage_components_preserve_ordered_plan_ids_and_budget_cuts(self):
        from types import SimpleNamespace as S

        def previous_components(graph, _):
            groups = [{i} for i in range(len(graph.calls))]
            storage = {tensor.name: tensor.storage for tensor in graph.tensors}
            for i, left in enumerate(graph.calls):
                for j, right in enumerate(graph.calls[i + 1:], i + 1):
                    if not hasattr(left, 'buffers') or not hasattr(right, 'buffers') or (
                            {storage.get(x, x) for x in left.buffers} & {storage.get(x, x) for x in right.buffers}):
                        merged = groups[i] | groups[j]
                        for member in merged:
                            groups[member] = merged
            return {call.id: min(groups[i]) for i, call in enumerate(graph.calls)}

        for buffers in ((('x',), ('view_x', 'x'), ('x',), ('view_x',)),
                        (('x',), ('y',), ('z',), ()),
                        (('x',), ('y', 'z'), ('view_x', 'y'), ('z',)),
                        (('x',), (), None, ('z',))):
            with self.subTest(buffers=buffers):
                calls = tuple(S(id=name, **({'buffers': refs} if refs is not None else {}))
                              for name, refs in zip(('d', 'b', 'c', 'a'), buffers))
                graph = S(calls=calls, tensors=(S(name='x', storage='shared'), S(name='view_x', storage='shared')))
                domains = {call.id: [S(id=call.id + str(i), recipe=i) for i in range(3)] for call in calls}
                roles = {key: {'reduction-input'} for key in domains}
                self.assertEqual(products._storage_components(graph, lambda: None), previous_components(graph, None))

                def plan_ids(budget):
                    stream = products.complete_operator_products(graph, domains, roles, budget=budget)
                    return [c.OperatorPlan('graph', tuple((call.id, plan[call.id].id) for call in calls)).id
                            for plan in stream]

                for budget in (0, 2, 4, 7):
                    current = plan_ids(budget)
                    with patch.object(products, '_storage_components', side_effect=previous_components):
                        self.assertEqual(current, plan_ids(budget))

    def test_mma_pairs_do_not_enumerate_cross_wave_products(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',))))
        domains = {name: [S(id=name+'-base', waves=4)] +
                         [S(id=name+str(w), waves=w) for w in (1,2,4,8,16)] for name in ('a','b')}
        roles = {name: {'coupled-compute'} for name in domains}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda p: ['same-matrix-recipe'], topology_key=lambda p: p.waves))
        self.assertEqual(len(plans), 1 + 5)
        self.assertTrue(any(p['a'].id == 'a1' and p['b'].id == 'b1' for p in plans))
        self.assertFalse(any(p['a'].id == 'a1' and p['b'].id == 'b8' for p in plans))

    def test_internal_metadata_reductions_do_not_reclassify_matrix_calls(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',)),
                         S(id='sum', buffers=('x',))))
        domains = {name: [S(id=name+'-base', waves=4)] +
                         [S(id=name+str(w), waves=w) for w in (1, 4, 8)]
                   for name in ('a', 'b', 'sum')}
        roles = {'a': {'matrix-instruction', 'coupled-compute', 'reduction-input'},
                 'b': {'matrix-instruction', 'coupled-compute', 'reduction-input'},
                 'sum': {'reduction-input'}}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda choice: ['same-interface'], topology_key=lambda choice: choice.waves))
        pairs = {(point['a'].id, point['b'].id, point['sum'].id) for point in plans}
        self.assertIn(('a4', 'b4', 'sum-base'), pairs)
        self.assertTrue(all(point[2] == 'sum-base' for point in pairs))
        self.assertIn(('a1', 'b1', 'sum-base'), pairs)
        self.assertNotIn(('a1', 'b8', 'sum-base'), pairs)
        self.assertNotIn(('a1', 'b-base', 'sum8'), pairs)

    def test_exact_recipe_reductions_cover_each_topology_without_cross_product(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',))))
        domains = {name: [S(id=name+'-base', waves=4)] +
                         [S(id=name+str(w), waves=w) for w in (1,2,4,8,16)] for name in ('a','b')}
        roles = {name: {'reduction-input'} for name in domains}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda p: ['same-reduction-recipe'], topology_key=lambda p: p.waves))
        self.assertEqual(len(plans), 1 + 5)
        self.assertEqual({(point['a'].id, point['b'].id) for point in plans},
                         {('a-base', 'b-base')} | {('a'+str(w), 'b'+str(w)) for w in (1, 2, 4, 8, 16)})

    def test_mixed_widths_and_waves_do_not_multiply_two_independent_choices(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='dx', buffers=('x',)), S(id='dw', buffers=('x',))))
        domains = {'dx': [S(id='dx0', waves=4, recipes=[]), S(id='dx8', waves=8,
                           recipes=['propagated:reduction-register-vector-256:reduction-input:0:operand:0:cross-anchor'])],
                   'dw': [S(id='dw0', waves=4, recipes=[]), S(id='dw2', waves=2,
                           recipes=['propagated:reduction-register-vector-64:reduction-input:0:operand:0:cross-anchor'])]}
        roles = {'dx': {'reduction-input'}, 'dw': {'reduction-input'}}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda p: p.recipes, topology_key=lambda p: p.waves))
        self.assertEqual(len(plans), 3)
        self.assertFalse(any(p['dx'].id == 'dx8' and p['dw'].id == 'dw2' for p in plans))

    def test_row_and_column_reductions_can_choose_different_native_widths(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='dx', buffers=('x',)), S(id='dw', buffers=('x',))))
        domains = {'dx': [S(id='dx0', waves=4, recipes=[]), S(id='dx8', waves=1,
                           recipes=['propagated:reduction-register-vector-256:reduction-input:0:operand:0:cross-anchor'])],
                   'dw': [S(id='dw0', waves=4, recipes=[]), S(id='dw2', waves=4,
                           recipes=['propagated:reduction-register-vector-64:reduction-input:0:operand:0:cross-anchor'])]}
        roles = {'dx': {'reduction-input'}, 'dw': {'reduction-input'}}
        plans = list(products.complete_operator_products(graph, domains, roles,
            proposal_keys=lambda p: p.recipes, topology_key=lambda p: p.waves))
        self.assertEqual(len(plans), 2)
        self.assertTrue(any(p['dx'].id == 'dx8' and p['dw'].id == 'dw2' for p in plans))

    def test_equivalent_derivation_aliases_are_available_for_joint_planning(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'), S(id='b')))
        domains = {'a': [S(id='a0'), S(id='a1', recipes=['early-a', 'common-frontier'])],
                   'b': [S(id='b0'), S(id='b1', recipes=['early-b', 'common-frontier'])]}
        plans = list(products.complete_operator_products(graph, domains, {key:{'coupled-compute'} for key in domains}, proposal_keys=lambda p: p.recipes))
        self.assertEqual(len(plans), 2)
        self.assertTrue(any(p['a'].id == 'a1' and p['b'].id == 'b1' for p in plans))
        catalog, memo, closure = fixture(1)
        space = s.LocalCandidateSpace(catalog, closure, memo)
        list(space.iter_specifications())
        self.assertGreater(len(space.recipe_aliases[c.identity(space.baseline)]), 1)

    def test_closed_cohort_omissions_keep_every_explicit_source_assignment(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',))))
        domains = {name: [S(id=name+'0'), S(id=name+'1')] for name in ('a', 'b')}
        omissions = []
        plans = list(products.complete_operator_products(graph, domains,
            {name: {'reduction-input'} for name in domains}, proposal_key=lambda p: 'same-interface',
            composition_audit=omissions.append))
        self.assertEqual(len(plans), 2)
        self.assertEqual(len(omissions), 2)
        for row in omissions:
            omitted, retained = dict(row['omitted']), dict(row['retained'])
            changed = {name for name in domains if omitted[name] != name+'0'}
            self.assertTrue(changed)
            self.assertTrue(all(retained[name] == omitted[name] for name in changed))
            self.assertNotEqual(omitted, retained)  # Policy pruning, never physical aliasing.

    def test_same_recipe_does_not_close_unrelated_storage_components(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('y',))))
        domains = {name: [S(id=name+'0'), S(id=name+'1')] for name in ('a', 'b')}
        plans = list(products.complete_operator_products(graph, domains,
            {name: {'reduction-input'} for name in domains}, proposal_key=lambda p: 'same-interface'))
        self.assertEqual(len(plans), 3)
        self.assertFalse(any(point['a'].id == 'a1' and point['b'].id == 'b1' for point in plans))

    def test_budget_constructs_only_representative_complete_assignments(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'), S(id='b')))
        domains = {call: [S(id=call+'0')] + [S(id=call+str(i)) for i in range(1, 1001)]
                   for call in ('a', 'b')}
        stats = {}
        # Count full baseline copies: the former output selector allocated
        # every one of the 2001 complete dictionaries before keeping seven.
        with patch.object(a, 'dict', wraps=dict, create=True) as dictionaries:
            plans = list(products.complete_operator_products(graph, domains, budget=7,
                feature_of=lambda plan: 'exploration:grid', composition_stats=stats))
        self.assertEqual(len(plans), 7)
        self.assertLessEqual(dictionaries.call_count, 2 * len(plans))
        self.assertTrue(any(plan['a'].id == 'a1000' for plan in plans))
        self.assertTrue(any(plan['b'].id == 'b1000' for plan in plans))
        self.assertEqual(stats['stream'], 2001)
        self.assertTrue(stats['truncated'])


    def test_width_boundary_product_is_indexed_before_materialization(self):
        from types import SimpleNamespace as S
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        count = 80
        variants = [intents.VariantKey(intents.TemplateKind.COLLECTIVE, 'width-test',
            sources=(intents.adapt_family('reduction-register-vector-' + str(width)),))
            for width in range(1, count + 1)]
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',))))
        domains = {call: [S(id=call+'0', variant=None)] +
            [S(id=call+str(index + 1), variant=variant) for index, variant in enumerate(variants)]
            for call in ('a', 'b')}
        stats = {}
        with patch.object(a, 'dict', wraps=dict, create=True) as dictionaries:
            plans = list(products.complete_operator_products(graph, domains,
                {call: {'reduction-input'} for call in domains},
                semantic_keys=lambda plan: (plan.variant,), topology_key=lambda plan: 4,
                budget=9, feature_of=lambda plan: 'exploration:grid', composition_stats=stats))
        self.assertEqual(len(plans), 9)
        self.assertLessEqual(dictionaries.call_count, 18)
        self.assertEqual(stats['stream'], 1 + count + count * (count - 1) + 2 * count)
        self.assertTrue(any(plan['a'].id == 'a80' and plan['b'].id == 'b79' for plan in plans))

    def test_width_aliases_survive_without_collapsing_their_semantic_relations(self):
        from types import SimpleNamespace as S
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        small, large = (intents.VariantKey(intents.TemplateKind.COLLECTIVE, 'width-alias',
            sources=(intents.adapt_family('reduction-register-vector-' + str(width)),))
            for width in (128, 256))
        graph = S(calls=tuple(S(id=call, buffers=('x',)) for call in ('a', 'b', 'c')))
        domains = {call: [S(id=call+'0', keys=()),
            S(id=call+'1', keys=(small, large) if call == 'a' else (large,))]
            for call in ('a', 'b', 'c')}
        plans = list(products.complete_operator_products(graph, domains,
            {call: {'reduction-input'} for call in domains},
            semantic_keys=lambda plan: plan.keys, topology_key=lambda plan: 4))
        self.assertEqual({tuple(plan[call].id for call in ('a', 'b', 'c')) for plan in plans},
            {('a0', 'b0', 'c0'), ('a1', 'b1', 'c1'), ('a1', 'b1', 'c0'), ('a1', 'b0', 'c1')})

    def test_source_witnesses_do_not_expand_the_width_pair_product(self):
        from types import SimpleNamespace as S
        intents = importlib.import_module(PACKAGE_NAME + '.candidate_intents')
        variants = [intents.VariantKey(intents.TemplateKind.COLLECTIVE, 'width-witness',
            sources=(intents.adapt_family('reduction-register-vector-' + str(width)),))
            for width in range(1, 81)]
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',))))
        domains = {call: [S(id=call+'0', variant=None)] +
            [S(id=call+str(index+1), variant=variant) for index, variant in enumerate(variants)]
            for call in ('a', 'b')}
        with patch.object(a, 'dict', wraps=dict, create=True) as dictionaries:
            plans = list(products.complete_operator_products(graph, domains,
                {call: {'reduction-input'} for call in domains},
                semantic_keys=lambda plan: (plan.variant,), topology_key=lambda plan: 4,
                source_witnesses={'a1', 'a40', 'b80'}))
        self.assertLessEqual(len(plans), 3)
        self.assertLessEqual(dictionaries.call_count, 6)
        self.assertTrue({'a1', 'a40', 'b80'} <= {plan.id for row in plans for plan in row.values()})


    def test_composition_checks_shared_deadline_during_domain_work(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a'),))
        def expired(): raise a.CandidateBudgetExceeded('deadline')
        with self.assertRaises(a.CandidateBudgetExceeded):
            list(products.complete_operator_products(graph, {'a': [S(id='a0')]}, check_budget=expired))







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


    def test_pending_source_bundles_coordinate_kernels_without_spending_legacy_slots(self):
        from types import SimpleNamespace as S
        graph = S(calls=(S(id='a', buffers=('x',)), S(id='b', buffers=('x',))))
        domains = {call: [S(id=call+'0', recipe='baseline', feature='legacy')] +
            [S(id=call+str(index), recipe=str(index), feature='exploration:grid')
             for index in range(1, 1001)] for call in ('a', 'b')}
        bundles = list(products.complete_operator_products(graph, domains,
            {call: {'reduction-input'} for call in domains}, proposal_key=lambda plan: plan.recipe,
            feature_of=lambda plan: plan.feature, budget=7, exploration_only=True))
        self.assertEqual(len(bundles), 7)
        self.assertTrue(any(bundle['a'].id == 'a1' and bundle['b'].id == 'b1' for bundle in bundles))
        self.assertTrue(any(bundle['a'].id == 'a1000' and bundle['b'].id == 'b1000' for bundle in bundles))
        self.assertTrue(any(bundle['a'].id == 'a0' and bundle['b'].id != 'b0' for bundle in bundles))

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

    def test_native_failure_does_not_abort_later_candidate(self):
        with tempfile.TemporaryDirectory() as root:
            collection = self.make(root); plans = list(collection.iter_kernel_plans())
            with patch.object(collection.workers, 'run', side_effect=[RuntimeError('native failed'), {'schema': 'hcu-candidate-worker.v1'}]):
                self.assertEqual(collection.materialize(plans[0])['status'], 'unfinished')
                self.assertEqual(collection.materialize(plans[1])['status'], 'accepted')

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
