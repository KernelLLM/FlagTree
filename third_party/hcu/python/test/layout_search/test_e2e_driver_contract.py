"""Run the actual frozen driver callbacks against the common storage API."""
import ast
import importlib.util
import os
from pathlib import Path
import unittest


@unittest.skipUnless(os.environ.get('HCU_LAYOUT_E2E_DRIVER'),'requires a deployed case driver')
class CaseDriverContractTests(unittest.TestCase):
    def test_generated_module_constants_keep_their_transitive_host_helpers(self):
        from types import SimpleNamespace
        driver=Path(os.environ['HCU_LAYOUT_E2E_DRIVER'])
        source=driver.with_name('source_slice.py')
        spec=importlib.util.spec_from_file_location('_actual_source_slice',source)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        tree=ast.parse('''COUNT=2
def text(n):return str(n)
def generate(n):return text(n)*n
generated=tl.constexpr(generate(COUNT))
@triton.jit
def kernel(x=generated):return x
def unused(x=missing):return x
''')
        constants=[n for n in tree.body if isinstance(n,ast.Assign)]
        functions=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='kernel']
        declarations=module.ordered_module_declarations(tree,constants,functions)
        namespace={'tl':SimpleNamespace(constexpr=lambda value:value),
                   'triton':SimpleNamespace(jit=lambda function:function)}
        exec(compile(ast.Module(body=declarations,type_ignores=[]),str(source),'exec'),namespace)
        self.assertEqual(namespace['kernel'](),'22')
        self.assertNotIn('unused',namespace)

    def test_topk_callbacks_check_unordered_values_and_original_index_origins(self):
        import sys
        import torch
        from unittest.mock import patch
        driver=Path(os.environ['HCU_LAYOUT_E2E_DRIVER'])
        tree=ast.parse(driver.read_text())
        functions=[next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
                   for name in ('topk_fixture_contract','compare_outputs')]
        tools=Path(__file__).resolve().parents[3]/'tools/layout_search/evaluate_operator.py'
        spec=importlib.util.spec_from_file_location('_actual_topk_evaluation',tools)
        evaluation=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluation)
        namespace={'output_key':'out'}
        exec(compile(ast.Module(body=functions,type_ignores=[]),str(driver),'exec'),namespace)
        values=torch.tensor([[100.,99.,2.,8.,4.,6.,101.]])
        starts=torch.tensor([2]);ends=torch.tensor([6]);output=torch.empty((1,2),dtype=torch.int32)
        selector=dict(x_ptr=values,out_ptr=output,starts_ptr=starts,ends_ptr=ends)
        prefill=dict(logits_ptr=values,out_indices_ptr=output,row_starts=starts,row_ends=ends)
        with patch.dict(sys.modules,{'evaluate_operator':evaluation}):
            for scope,bindings,valid,invalid in [
                ('topk_selector',selector,[[5,3]],([[3,3]],[[1,3]],[[2,4]])),
                ('top_k_per_row_prefill',prefill,[[3,1]],([[1,1]],[[1,6]],[[0,2]]))]:
                with self.subTest(scope=scope):
                    namespace['topk_args']=namespace['topk_fixture_contract'](scope,[{'values':bindings}])
                    namespace['compare_outputs']({'out':torch.tensor(valid,dtype=torch.int32)},{})
                    for wrong in invalid:
                        with self.assertRaises(evaluation.NumericalError):
                            namespace['compare_outputs']({'out':torch.tensor(wrong,dtype=torch.int32)},{})
            decode=dict(logits_ptr=torch.tensor([[1.,4.,3.,6.,5.,7.,100.]]).repeat(2,1),
                seq_lens_ptr=torch.tensor([6]),next_n=2,out_indices_ptr=torch.empty((2,2),dtype=torch.int32))
            contract=namespace['topk_fixture_contract']('top_k_per_row_decode',[{'values':decode}])
            self.assertEqual(contract['end'],[5,6]);namespace['topk_args']=contract
            namespace['compare_outputs']({'out':torch.tensor([[4,3],[5,3]],dtype=torch.int32)},{})

    def test_fixture_attribute_defaults_do_not_reuse_a_previous_literal(self):
        import torch
        driver=Path(os.environ['HCU_LAYOUT_E2E_DRIVER'])
        tree=ast.parse(driver.read_text())
        factory=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='random_calls')
        loops=[n for n in factory.body if isinstance(n,ast.For) and ast.unparse(n.iter)=='tree.body'][:2]
        fixture=ast.parse('''WORKLOADS=[{'id':'case'}]
FP8_DTYPE=torch.float8_e4m3fn
FIXTURE_DTYPE=torch.float8_e4m3fnuz
def make_inputs(w,fp8_dtype=FP8_DTYPE,fixture_dtype=FIXTURE_DTYPE):
    return fp8_dtype,fixture_dtype
''')
        namespace={'torch':torch}
        scope={'tree':fixture,'ns':namespace,'ast':ast,'p':Path('fixture.py')}
        exec(compile(ast.Module(body=loops,type_ignores=[]),str(driver),'exec'),scope)
        self.assertEqual(namespace['make_inputs']({}),(torch.float8_e4m3fn,torch.float8_e4m3fnuz))

    def test_real_reset_callback_preserves_aliases_and_restores_bytes(self):
        import torch
        driver=Path(os.environ['HCU_LAYOUT_E2E_DRIVER'])
        source=ast.parse(driver.read_text())
        reset=next(node for node in ast.walk(source) if isinstance(node,ast.FunctionDef) and node.name=='reset')
        tools=Path(__file__).resolve().parents[3]/'tools/layout_search/evaluate_operator.py'
        spec=importlib.util.spec_from_file_location('_actual_case_evaluation',tools)
        evaluation=importlib.util.module_from_spec(spec);spec.loader.exec_module(evaluation)
        base=torch.arange(16,dtype=torch.float32)
        view=base[2:10:2]
        initial=base.clone()
        snapshot=evaluation.StorageSnapshot({'x':base,'alias':view},{'x':base},device_type='cpu')
        namespace={'snapshot':snapshot}
        exec(compile(ast.Module(body=[reset],type_ignores=[]),str(driver),'exec'),namespace)
        base.fill_(-1)
        namespace['reset']()
        torch.testing.assert_close(base,initial)
        self.assertEqual(view.untyped_storage()._cdata,base.untyped_storage()._cdata)
        self.assertEqual(tuple(view.stride()),(2,))


if __name__=='__main__':unittest.main()
