import hashlib
import importlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from _support import PACKAGE_NAME, PACKAGE_ROOT, load_package

load_package()
resources = importlib.import_module(PACKAGE_NAME + '.resources')


class ModelSourceTests(unittest.TestCase):
    def test_source_identity_and_local_calibration(self):
        identity = resources.model_identity()
        self.assertEqual(len(identity), 64)
        self.assertTrue((resources.model_resources().ROOT/'data/microbench/gfx936').is_dir())
        self.assertFalse((resources.model_resources().PACKAGE_ROOT/'_assets').exists())

    def test_private_predictor_has_no_original_workspace_reads(self):
        predictor = resources.create_predictor()
        opened = set(predictor.initialization_reads)
        self.assertGreater(len(opened), 100)
        for path in opened:
            self.assertFalse(path.startswith(('/home/li/dcu/cost-model-mix/',
                                              '/home/li/dcu/microbench-v2/')))
        self.assertTrue(type(predictor).__module__ == 'cost_model_ttgir.api')
        self.assertIn('cost_model_ttgir', sys.modules)

    def test_explicit_ttgir_budget_without_implicit_generic_cap(self):
        predictor = resources.create_predictor()
        self.assertIsNone(predictor.config.get('analysis_timeout_seconds'))
        self.assertEqual(predictor.config['ttgir_timeout_seconds'], 180)
        with self.assertRaises(TypeError):
            resources.create_predictor(mode='mix')

    def test_original_resource_path_never_falls_back(self):
        resolver = importlib.import_module('cost_model_ttgir._resources')
        original = '/home/li/dcu/cost-model-mix/not-copied-an-operator-result.json'
        resolved = resolver.resource_path(original)
        self.assertEqual(resolved, Path(original))
        self.assertFalse(resolved.exists())

    def test_source_checkout_relocated_and_original_paths_denied(self):
        with tempfile.TemporaryDirectory(prefix='hcu-model-relocation-') as temp:
            checkout = Path(temp)/'a path with spaces'
            destination = checkout/'third_party/hcu/backend/layout_search'
            shutil.copytree(PACKAGE_ROOT, destination, ignore=shutil.ignore_patterns('__pycache__', 'vendor'))
            model = resources.model_resources()
            for relative in dict.fromkeys(('src/cost_model_ttgir','configs','data/prepared/reference','data/microbench/gfx936',str(Path(resources.prediction_config()['calibration_root']).relative_to(model.ROOT)))):
                shutil.copytree(model.ROOT/relative, checkout/'cost_model'/relative, ignore=shutil.ignore_patterns('__pycache__'))
            script = r'''
import importlib.util, json, sys
from pathlib import Path
root=Path(sys.argv[1])
def guard(event,args):
    if event == 'open' and args and isinstance(args[0],(str,bytes)):
        name=args[0].decode() if isinstance(args[0],bytes) else args[0]
        if name.startswith(('/home/li/dcu/cost-model-mix/','/home/li/dcu/microbench-v2/')):
            raise RuntimeError('Original workspace dependency: '+name)
sys.addaudithook(guard)
spec=importlib.util.spec_from_file_location('_relocated_hcu',root/'__init__.py',submodule_search_locations=[str(root)])
m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m)
assert 'torch' not in sys.modules
assert not any(x.startswith('_relocated_hcu.vendor') for x in sys.modules)
from _relocated_hcu.resources import create_predictor,model_identity
p=create_predictor()
print(json.dumps({'ok':True,'identity':model_identity(),'module':type(p).__module__}))
'''
            result = subprocess.run([sys.executable, '-B', '-c', script, str(destination)],
                                    cwd=temp, text=True, capture_output=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stderr[-4000:])
            self.assertTrue(json.loads(result.stdout)['ok'])

    def test_raw_kernel_without_verified_grid_is_unscorable(self):
        text = '''#b = #ttg.blocked<{sizePerThread = [1], threadsPerWarp = [64], warpsPerCTA = [1], order = [0]}>
module attributes {"ttg.num-warps" = 1 : i32, "ttg.threads-per-warp" = 64 : i32, ttg.target = "hip:gfx936"} {
  tt.func public @copy(%in: !tt.ptr<f32>, %out: !tt.ptr<f32>) {
    %r = tt.make_range {start = 0 : i32, end = 64 : i32} : tensor<64xi32, #b>
    %a = tt.splat %in : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #b>
    %p = tt.addptr %a, %r : tensor<64x!tt.ptr<f32>, #b>, tensor<64xi32, #b>
    %x = tt.load %p : tensor<64x!tt.ptr<f32>, #b>
    %b = tt.splat %out : !tt.ptr<f32> -> tensor<64x!tt.ptr<f32>, #b>
    %q = tt.addptr %b, %r : tensor<64x!tt.ptr<f32>, #b>, tensor<64xi32, #b>
    tt.store %q, %x : tensor<64x!tt.ptr<f32>, #b>
    tt.return
  }
}
'''
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'copy.ttgir'; path.write_text(text)
            request = {'schema': 'ttgir-request.v1', 'id': 'private-relocatable-smoke',
                       'instance': {'sizes': {'n': 64}},
                       'candidates': [{'id': str(i), 'layout_identity': str(i),
                                       'ttgir': {'kernels': [{'ttgir': str(path)}]}}
                                      for i in range(2)],
                       'read_contract': {str(path): hashlib.sha256(path.read_bytes()).hexdigest()}}
            result = resources.create_predictor().predict(request)
            self.assertEqual(result['analysis_counts']['score_requests'], 2)
            self.assertEqual(result['best_candidate_set'],[])
            self.assertTrue(all(row['reason_code']=='unbound_grid' for row in result['candidate_scores'].values()))
            self.assertTrue(all(r['status'] == 'unscorable' for r in result['candidate_scores'].values()))


if __name__ == '__main__':
    unittest.main()

class CompilerCallerScoringTests(unittest.TestCase):
    def test_real_compiler_caller_scores_with_bytecode_disabled(self):
        import ast
        from dataclasses import asdict
        contracts=importlib.import_module(PACKAGE_NAME+'.contracts')
        # Reuse the actual copy kernel fixture, not a made-up caller dialect.
        tree=ast.parse(Path(__file__).read_text())
        text=next(ast.literal_eval(node.value) for node in ast.walk(tree) if isinstance(node,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='text' for t in node.targets) and isinstance(node.value,ast.Constant))
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);ttgir=root/'copy.ttgir';ttgir.write_text(text)
            tensors=tuple(contracts.TensorSpec(n,(64,),'f32',(1,),n) for n in ('in','out'))
            call=contracts.KernelCall('site','source',('in','out'),(1,1,1),'actual-source',
                arguments=tuple(contracts.ArgumentBinding(i,tensor=n) for i,n in enumerate(('in','out'))))
            graph=contracts.OperatorGraph('source',(call,),(),('site',),tensors)
            source=root/'graph.json';source.write_text(json.dumps(asdict(graph)))
            producer=root/'producer.py';producer.write_text('# test source exporter\n')
            caller={'dialect':'compiler_operator_graph.v1','operator_graph_id':graph.id,'origin':'explicit_aot_graph',
                'target':{'arch':'gfx936','wave_size':64},'decision_mode':'compile_time','candidate_gpu_execution':False,
                'operator_timings_used':False,'has_tensor_payloads':False,'prefix':{},'schedule':['site'],'buffers':[asdict(t) for t in tensors],
                'fixed_effects':[],'controls':[],'source':{'path':str(source),'sha256':hashlib.sha256(source.read_bytes()).hexdigest()},
                'producer':{'path':str(producer),'sha256':hashlib.sha256(producer.read_bytes()).hexdigest()},
                'launches':[0],'operations':[{'op':'kernel_call','callsite':'site','grid':[1,1,1],'grid_provenance':'actual-source',
                    'kernel_symbol':'copy','compiler_argument_bindings':[dict(index=i,kind='tensor',buffer=t.name,
                        **{k:asdict(t)[k] for k in ('shape','strides','dtype','storage','offset')}) for i,t in enumerate(tensors)]}]}
            path=root/'caller.json';path.write_text(json.dumps(caller))
            files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ttgir,path,source,producer)}
            request={'schema':'ttgir-request.v1','id':'compiler-copy','instance':{'provenance':{'compiler_graph_id':graph.id}},
                'candidates':[{'id':'one','layout_identity':'copy','ttgir':{'kernels':[{'ttgir':str(ttgir)}],'upper_ir':str(path)}}],
                'read_contract':files}
            result=resources.create_predictor().predict(request)
            self.assertEqual(result['selected_candidate'],'one',str(result['unjudged_layouts']))
            self.assertEqual(result['candidate_scores']['one']['status'],'scored')
