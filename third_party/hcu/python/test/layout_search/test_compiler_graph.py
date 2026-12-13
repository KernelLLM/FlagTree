import copy,importlib,json
from pathlib import Path
from types import SimpleNamespace
import tempfile,unittest
from _support import PACKAGE_NAME,load_package
load_package()
protocol=importlib.import_module('cost_model_ttgir.compiler_graph')
store=importlib.import_module('cost_model_ttgir.storage')

class CompilerGraphTests(unittest.TestCase):
    def fixture(self,root):
        producer=root/'producer.py';producer.write_text('# actual test exporter\n')
        tensor={'name':'a','shape':[128],'strides':[1],'dtype':'f32','storage':'s0','offset':0}
        control={'name':'n','value':128,'origin':'host_scalar','source_node':'actual-shape'}
        binding=[{'index':0,'tensor':'a','scalar':None,'null_pointer':False},{'index':1,'scalar':'n','tensor':None,'null_pointer':False}]
        calls=[{'id':'site'+str(i),'grid':[i+1,1,1],'grid_provenance':'source','stream':'serial0','arguments':binding} for i in range(2)]
        fixed=[{'id':'sum','reads':['a'],'writes':['a'],'layout_invariant':True,'source_provenance':'original-source:sum'}]
        graph={'schedule':['site0','site1','sum'],'tensors':[tensor],'controls':[control],'calls':calls,'fixed_effects':fixed}
        source=root/'graph.json';source.write_text(json.dumps(graph))
        args=[dict(index=0,kind='tensor',buffer='a',**{k:v for k,v in tensor.items() if k!='name'}),
            {'index':1,'kind':'scalar','value':128,'source':{'name':'n','kind':'host_scalar','node':'actual-shape'}}]
        caller={'dialect':protocol.DIALECT,'operator_graph_id':'graph','origin':'explicit_aot_graph',
            'target':{'arch':'gfx936','wave_size':64},'decision_mode':'compile_time','prefix':{},
            'candidate_gpu_execution':False,'operator_timings_used':False,'has_tensor_payloads':False,
            'source':{'path':str(source),'sha256':store.digest(source)},'producer':{'path':str(producer),'sha256':store.digest(producer)},
            'schedule':graph['schedule'],'buffers':graph['tensors'],'controls':graph['controls'],'fixed_effects':fixed,
            'launches':[0,1],'operations':[dict(op='kernel_call',callsite=c['id'],grid=c['grid'],grid_provenance='source',kernel_symbol='entry',compiler_argument_bindings=copy.deepcopy(args)) for c in calls]}
        path=root/'caller.json';path.write_text(json.dumps(caller))
        return caller,path,{'upper_ir':str(path),'kernels':[{'symbol':'entry'}]*2},{'provenance':{'compiler_graph_id':'graph'}}

    def test_single_candidate_full_occurrences_and_fixed_suffix(self):
        with tempfile.TemporaryDirectory() as temp:
            _,_,spec,instance=self.fixture(Path(temp))
            self.assertIsNone(protocol.validate_spec(spec,instance,lambda r:r['symbol']))
            spec['kernels'].pop();self.assertIn('occurrence',protocol.validate_spec(spec,instance,lambda r:r['symbol']))

    def test_tampered_grid_abi_or_fixed_effect_rejected(self):
        for field in ('grid','arguments','effect'):
            with self.subTest(field=field),tempfile.TemporaryDirectory() as temp:
                caller,path,spec,instance=self.fixture(Path(temp))
                if field=='grid':caller['operations'][0]['grid']=[77,1,1]
                elif field=='arguments':caller['operations'][0]['compiler_argument_bindings'][0]['storage']='foreign'
                else:caller['fixed_effects'][0]['source_provenance']='forged'
                path.write_text(json.dumps(caller));self.assertIsNotNone(protocol.validate_spec(spec,instance,lambda r:r['symbol']))

    def test_prefix_and_source_hash_cannot_be_forged(self):
        with tempfile.TemporaryDirectory() as temp:
            caller,path,spec,instance=self.fixture(Path(temp));caller['prefix']={'executed_once':True};path.write_text(json.dumps(caller))
            self.assertIn('executed a prefix',protocol.validate_spec(spec,instance,lambda r:r['symbol']))
            caller['prefix']={};caller['producer']['sha256']='invalid';path.write_text(json.dumps(caller))
            self.assertIn('closure changed',protocol.validate_spec(spec,instance,lambda r:r['symbol']))
