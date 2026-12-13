#!/usr/bin/env python3
"""Offline whole-operator checks of frozen, generically generated candidates.

Read the original formal numerical checker ASTs, restrict their version loop to
one real TLE call, and omit post-loop layout/timing reports. Numerical assertions
inside that loop are retained verbatim. Original files and accepted results are
never edited. No model is imported and no timing data chooses a layout.

The caller MUST hold the established physical-GPU lock. This program executes
original input/oracle/preprocessing code and explicitly requested candidates.
"""
from __future__ import annotations
import argparse
from collections import Counter
import ast
import copy
from dataclasses import asdict
import hashlib
import importlib.util
import itertools
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
from types import SimpleNamespace


def load_file(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); sys.modules[name] = module
    sys.path.insert(0, str(Path(path).parent)); spec.loader.exec_module(module)
    return module


def functions_from_source(path, names, namespace, *, method=False, numeric=False):
    """Never exec the legacy compiler installers or their module-level runners."""
    tree = ast.parse(Path(path).read_text())
    body = next(node.body for node in tree.body if isinstance(node, ast.ClassDef) and node.name == 'Session') if method else tree.body
    selected = []
    for name in names:
        fn = copy.deepcopy(next(node for node in body if isinstance(node, ast.FunctionDef) and node.name == name))
        if numeric:
            def names_in(target): return {node.id for node in ast.walk(target) if isinstance(node, ast.Name)}
            loop_index = next(i for i, node in enumerate(fn.body) if isinstance(node, ast.For) and
                              ('v' in names_in(node.target) if method else 'kernel' in names_in(node.target)))
            loop = fn.body[loop_index]
            if isinstance(loop.iter, ast.List): loop.iter.elts = loop.iter.elts[:1]
            elif isinstance(loop.iter, ast.Name) and loop.iter.id == 'jobs':
                assignment = next(node for node in fn.body[:loop_index] if isinstance(node, ast.Assign) and
                                  any(isinstance(target, ast.Name) and target.id == 'jobs' for target in node.targets))
                value = assignment.value
                while isinstance(value, ast.BinOp) and isinstance(value.op, ast.Add): value = value.left
                if not isinstance(value, ast.List): raise ValueError('Unknown formal job-list structure')
                assignment.value = ast.List(elts=value.elts[:1], ctx=ast.Load())
            def checks(node):
                return [ast.dump(item, include_attributes=False) for item in ast.walk(node)
                        if isinstance(item, ast.Assert) or (isinstance(item, ast.Call) and
                        ((isinstance(item.func, ast.Attribute) and item.func.attr == 'assert_close') or
                         (isinstance(item.func, ast.Name) and item.func.id == 'correctness')))]
            original_checks = checks(loop)
            class NoLayoutReports(ast.NodeTransformer):
                def visit_Assign(self, node):
                    if isinstance(node.value, ast.Call) and (
                        isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'extract' or
                        isinstance(node.value.func, ast.Name) and node.value.func.id == 'profiles'):
                        return None
                    return self.generic_visit(node)
                def visit_Expr(self, node):
                    if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Attribute) and node.value.func.attr == 'write_text':
                        return None
                    return self.generic_visit(node)
                def visit_If(self, node):
                    node = self.generic_visit(node)
                    if not node.body: node.body = [ast.Pass()]
                    return node
            loop = NoLayoutReports().visit(loop)
            fn.body[loop_index] = loop
            if checks(loop) != original_checks:
                raise ValueError('Numerical checker AST changed during adapter extraction')
            namespace.setdefault('__checker_receipts', []).append({
                'source': str(path), 'function': name,
                'source_sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                'numerical_checks_sha256': hashlib.sha256(json.dumps(original_checks).encode()).hexdigest(),
                'numerical_checks': len(original_checks)})
            # For RMS, NEW={} yields exactly the original TLE specification. For
            # MV, probe=True prevents appending manual/legacy versions.
            fn.body = fn.body[:loop_index + 1] + ast.parse('__capture_numeric(locals())\nreturn record').body
        selected.append(fn)
    module = ast.fix_missing_locations(ast.Module(body=selected, type_ignores=[]))
    exec(compile(module, str(path), 'exec'), namespace)
    return {name: namespace[name] for name in names}


class WitnessStore:
    def __init__(self, request, coverage):
        self.records = {row['id']: row for row in json.loads(Path(request).read_text())['cases']}
        self.profiles = {}
        for row in json.loads((Path(coverage) / 'summary.json').read_text()):
            if row['exit_code']: continue
            directory = Path(row['output'])
            self.profiles.setdefault(row['id'], []).append((row['num_warps'], directory,
                json.loads((directory / 'coverage.json').read_text())))
        self.loaded = {}; self.plan_records = {}; self.plan_sources = {}

    def record(self, operator, case, stage=None):
        suffix = '/tle/' + stage if stage else '/tle'
        matches = [key for key in self.records if key.startswith(operator + '/' + case + '/') and key.endswith(suffix)]
        if len(matches) != 1: raise ValueError('Missing/ambiguous frozen kernel: ' + repr((operator, case, stage, matches)))
        key = matches[0]; record = self.records[key]
        metadata = json.loads(Path(record['metadata']).read_text())
        original_waves = metadata.get('launch', {}).get('num_warps', metadata['metadata']['num_warps'])
        profiles = sorted(self.profiles.get(key, ()), key=lambda row: (row[0] != original_waves, row[0]))
        if not profiles: raise ValueError('No successful native discovery for ' + key)
        return key, record, metadata, profiles

    def original(self, key, profiles):
        result = profiles[0][2].get('original_artifact')
        if not result or not result.get('directory'): raise ValueError('Original full-pipeline artifact is missing: ' + key)
        return result

    def indexed_domains(self, profiles):
        seen = set(); values = []; kinds = set()
        for wave, directory, _ in profiles:
            index = json.loads((directory / 'domain-index.json').read_text())
            kinds.update(index['operation_kinds'])
            for choice in index['choices']:
                if choice['id'] not in seen:
                    seen.add(choice['id']); values.append(SimpleNamespace(id=choice['id'],
                        family=choice['family'], recipes=choice.get('recipes', [choice['family']]), num_warps=wave))
        return values, kinds

    def kernel_record(self, plan_id, profiles):
        if plan_id not in self.plan_records:
            for wave, directory, _ in profiles:
                index = json.loads((directory / 'domain-index.json').read_text())
                if not any(row['id'] == plan_id for row in index['choices']): continue
                self.plan_sources[plan_id] = index.get('source_ttir')
                raw = json.loads((directory / 'domain.json').read_text())
                choice = next(row for row in raw['choices'] if row['plan']['compilation_identity'] and
                              self._plan_id(row['plan']) == plan_id)
                self.plan_records[plan_id] = (choice, raw['specifications'][plan_id], wave)
                break
            else: raise ValueError('Plan did not come from a frozen native domain')
        return self.plan_records[plan_id]

    @staticmethod
    def _plan_id(record):
        from triton.backends.hcu.layout_search.serde import kernel_plan_from_dict
        return kernel_plan_from_dict(record).id

    def compiled(self, plan_id, profiles):
        for _, _, coverage in profiles:
            for row in coverage['plans']:
                lower = row.get('lowering', {})
                if row['plan_id'] == plan_id and lower.get('directory'): return lower
        return None


class KernelProxy:
    def __init__(self, kernel, harness): self.kernel, self.harness = kernel, harness
    def __getattr__(self, name): return getattr(self.kernel, name)
    def __getitem__(self, grid):
        return lambda *args, **kwargs: self.harness.launch(self.kernel, args, grid, kwargs)


class NumericalHarness:
    def __init__(self, args):
        import torch
        import triton
        from triton.backends.hcu.layout_search.candidates import CandidateWorkers
        self.args, self.torch, self.triton = args, torch, triton
        self.store = WitnessStore(args.request, args.coverage)
        self.output = args.output; self.output.mkdir(parents=True, exist_ok=args.mode != 'capture')
        self.workers = CandidateWorkers(time.monotonic() + 21600, self.output / ('workers-' + args.mode + '-' + str(time.time_ns())))
        self.operator = ''; self.case = ''; self.mode = 'original'; self.reference = 'gluon_optimized'
        self.calls = []; self.tensors = {}; self.storage = {}; self.controls = []; self.specs = {}
        self._active = {}; self._captures = {}; self.artifacts = {}; self.results = []; self.selected = {}
        self.modules = {}
        sys.path.insert(0, str(args.suite / 'validation/tools'))
        self.namespace = dict(torch=torch, triton=triton, math=math, json=json, hashlib=hashlib,
                              __checker_receipts=[],
                              os=os, Path=Path, ROOT=args.suite)
        from measurement import Workload
        self.namespace.update(Workload=Workload, NEW={}, OLD={}, PROFILES={}, BASE_KEYS={}, OPT_KEYS={},
            ART=self.output / 'numeric-ir', RESULT=self.output / 'numeric-results',
            AUDIT=SimpleNamespace(extract=lambda _: {}, compare=lambda *_: {}),
            profiles=lambda *_: {}, __capture_numeric=self.capture, save_compiled=self.save_compiled)
        self.namespace['__checker_receipts'] = []
        self.namespace['__capture_numeric'] = self.capture
        tools = args.suite / 'validation/tools'
        self.phase4 = functions_from_source(tools / 'phase4_driver.py',
            ['group_mm_case', 'conv2d_case', 'marlin_case'], dict(self.namespace), method=True, numeric=True)
        self.rms = functions_from_source(tools / 'run_rms_norm.py', ['execute_case'], dict(self.namespace), numeric=True)['execute_case']
        self.mv = functions_from_source(tools / 'run_mv.py', ['execute'], dict(self.namespace), numeric=True)['execute']
        self.clamp = functions_from_source(tools / 'run_phase1.py', ['inputs', 'reference'], dict(self.namespace))
        self.upper = functions_from_source(tools / 'run_fp8_fp4_paged_mqa_logits.py',
            ['inputs', 'original_preprocess', 'reference'], dict(self.namespace))
        self.phase2 = load_file(tools / 'phase2_workloads.py', 'frozen_phase2_candidate_oracles')
        self.clamp_checks = load_file(Path(__file__).with_name('validate_clamp_operator.py'), 'frozen_clamp_candidate_checks')
        (self.output / 'numerical-checker-provenance.json').write_text(json.dumps(self.namespace['__checker_receipts'], indent=2))

    def module(self, operator, *, proxy=True):
        if operator not in self.modules:
            self.modules[operator] = load_file(self.args.suite / operator / 'tle_kernels.py',
                                               'candidate_original_' + operator.replace('/', '_'))
        original = self.modules[operator]
        if not proxy: return original
        harness = self
        class Proxy:
            def __getattr__(self, name):
                value = getattr(original, name)
                return KernelProxy(value, harness) if hasattr(value, 'signature') else value
        return Proxy()

    def tensor(self, value):
        from triton.backends.hcu.layout_search.contracts import TensorSpec
        from triton.backends.hcu.layout_search.host import dtype_name
        handle = value.untyped_storage()._cdata
        storage = self.storage.setdefault(handle, 'storage%d' % len(self.storage))
        key = (storage, tuple(value.shape), tuple(value.stride()), value.storage_offset(), dtype_name(value.dtype))
        if key not in self.tensors:
            pointer = value.data_ptr(); alignment = math.gcd(16, pointer) if pointer else 16
            self.tensors[key] = TensorSpec('tensor%d' % len(self.tensors), key[1], key[4], key[2], storage,
                                           key[3], alignment=alignment)
        return self.tensors[key]

    def launch(self, kernel, args, grid, kwargs, stage=None):
        from triton.backends.hcu.layout_search.runtime import load_selected_variant, exported_variant_abi, bind_exported_arguments
        from triton.backends.hcu.layout_search.compiler import file_sha256
        from triton.backends.hcu.layout_search.contracts import ArgumentBinding, ControlBinding, ControlOrigin, KernelCall
        key, record, metadata, profiles = self.store.record(self.operator, self.case, stage)
        if file_sha256(Path(kernel.fn.__code__.co_filename)) != metadata['source_sha256']:
            raise ValueError('Original kernel source differs from the frozen formal evidence')
        source_values = dict(kernel.signature.bind(*args, **{k: v for k, v in kwargs.items() if k in kernel.signature.parameters}).arguments)
        for name, parameter in kernel.signature.parameters.items():
            if name not in source_values and parameter.default is not parameter.empty: source_values[name] = parameter.default
        for name, value in kwargs.items():
            if name in kernel.signature.parameters: continue
            expected = metadata.get('launch', {}).get(name, metadata.get('metadata', {}).get(name))
            if expected is not None and value != expected:
                raise ValueError('Original non-search launch context changed: ' + name)
        actual_grid = grid(source_values) if callable(grid) else grid
        actual_grid = tuple(actual_grid) + (1,) * (3 - len(actual_grid))
        expected_grid = tuple(metadata['grid']) + (1,) * (3 - len(metadata['grid']))
        if actual_grid != expected_grid: raise ValueError('Actual formal grid differs from frozen input')
        artifact = self.store.original(key, profiles) if self.mode == 'original' else self.selected[self.calls[len(self._active)]['id']]
        path = Path(artifact['directory'])
        if str(path) not in self.artifacts:
            self.artifacts[str(path)] = (load_selected_variant(path), exported_variant_abi(path), json.loads((path / 'compiler-metadata.json').read_text()))
        compiled, abi, native_metadata = self.artifacts[str(path)]
        expansions = {}
        from triton.tools.tensor_descriptor import TensorDescriptor
        from triton.backends.hcu.driver import make_tensordesc_arg
        descriptor_metadata = native_metadata.get('tensordesc_meta') or []
        descriptor_index = 0
        for name, value in source_values.items():
            if isinstance(value, TensorDescriptor):
                desc = descriptor_metadata[descriptor_index] if descriptor_metadata else None
                descriptor_index += 1
                expansions[name] = lambda value, desc=desc: make_tensordesc_arg(value, (native_metadata['num_warps'],), desc)
        native = bind_exported_arguments(abi, source_values, expansions=expansions)
        if self.mode == 'original':
            call_id = 'call%d' % len(self.calls); bindings = []; buffers = []
            for index, value in enumerate(native):
                if isinstance(value, self.torch.Tensor):
                    spec = self.tensor(value); buffers.append(spec.name); bindings.append(ArgumentBinding(index, tensor=spec.name))
                elif value is None:
                    bindings.append(ArgumentBinding(index, null_pointer=True))
                elif type(value) in (int, float, bool):
                    name = call_id + ':argument:' + str(index)
                    self.controls.append(ControlBinding(name, value, ControlOrigin.HOST_SCALAR, 'actual-formal-binding:' + name))
                    bindings.append(ArgumentBinding(index, scalar=name))
                else: raise ValueError('Unsupported real ABI argument in numerical graph: ' + type(value).__name__)
            call = KernelCall(call_id, metadata['sha256']['ttir'], tuple(dict.fromkeys(buffers)), actual_grid,
                              'actual-original-formal-grid', arguments=tuple(bindings))
            self.calls.append({'id': call_id, 'call': call, 'key': key, 'record': record, 'profiles': profiles,
                               'metadata': metadata, 'stage': stage})
        else:
            call_id = self.calls[len(self._active)]['id']
        if self.mode != 'original':
            from triton.backends.hcu.layout_search.operator import validate_metadata
            by_name = {spec.name: spec for spec in self.tensors.values()}
            control_values = {control.name: control.value for control in self.controls}
            for binding, value in zip(self.calls[len(self._active)]['call'].arguments, native):
                if binding.tensor is not None:
                    validate_metadata(by_name[binding.tensor], value, self.candidate_storage,
                                      path=call_id + ':' + str(binding.index))
                elif binding.null_pointer:
                    if value is not None: raise ValueError('Null pointer binding changed')
                elif value != control_values[binding.scalar]:
                    raise ValueError('Actual scalar argument differs from the original operator ledger')
        self._active[call_id] = artifact
        compiled[actual_grid](*native)
        self.torch.cuda.synchronize()
        return compiled

    def save_compiled(self, compiled, path, **unused):
        Path(path).parent.mkdir(parents=True, exist_ok=True); Path(path).mkdir(exist_ok=True)
        return {'sha256': {'hsaco': hashlib.sha256(compiled.asm['hsaco']).hexdigest()}}

    def capture(self, values):
        for name in ('out', 'output', 'output_inv', 'buffers', 'x', 'dy', 'inv_ref', 'weight', 'reference'):
            if name in values: self._captures[name] = values[name]

    def graph(self):
        from triton.backends.hcu.layout_search.contracts import OperatorGraph, FixedEffect, identity
        effects = []; schedule = []
        for name, semantic, reads, writes in getattr(self, 'prefix_effects', ()):
            effects.append(FixedEffect(name, semantic, tuple(self.tensor(x).name for x in reads),
                                       tuple(self.tensor(x).name for x in writes), self.checker_identity))
            schedule.append(name)
        schedule.extend(row['id'] for row in self.calls)
        for name, semantic, reads, writes in getattr(self, 'post_effects', ()):
            effects.append(FixedEffect(name, semantic, tuple(self.tensor(x).name for x in reads),
                                       tuple(self.tensor(x).name for x in writes), self.checker_identity))
            schedule.append(name)
        return OperatorGraph(identity((self.operator, self.case, self.checker_identity)),
            tuple(row['call'] for row in self.calls), tuple(effects), tuple(schedule),
            tuple(self.tensors.values()), tuple(self.controls))

    def freeze_pool(self, directory, graph=None):
        """No reference labels or layout signatures are inputs to this producer."""
        from triton.backends.hcu.layout_search.diagnostics.products import complete_operator_products
        from triton.backends.hcu.layout_search.contracts import OperatorPlan
        graph = self.graph() if graph is None else graph
        graph_id = graph.id
        domains = {}; roles = {}
        for row in self.calls:
            domains[row['id']], roles[row['id']] = self.store.indexed_domains(row['profiles'])
        directory.mkdir(parents=True, exist_ok=True)
        (directory / 'actual-operator-graph.json').write_text(json.dumps(asdict(graph), indent=2))
        iterator = complete_operator_products(graph, domains, roles,
            proposal_keys=lambda choice: choice.recipes, topology_key=lambda choice: choice.num_warps)
        count = 0; exhausted = False
        with (directory / 'operator-pool.jsonl').open('w') as stream:
            for _ in range(self.args.operator_plans):
                try: values = next(iterator)
                except StopIteration: exhausted = True; break
                plan = OperatorPlan(graph_id, tuple((row['id'], values[row['id']].id) for row in self.calls))
                stream.write(json.dumps({'id': plan.id, 'assignments': plan.assignments}) + '\n'); count += 1
        iterator.close()
        (directory / 'pool-freeze.json').write_text(json.dumps({
            'generated_complete_operator_plans': count, 'enumeration_exhausted': exhausted,
            'reference_labels_used_by_pool_generator': False, 'graph_id': graph_id,
            'operator_pool_sha256': hashlib.sha256((directory / 'operator-pool.jsonl').read_bytes()).hexdigest()}, indent=2))
        return graph

    def matches_reference(self, directory, record, reference):
        from triton.backends.compiler import GPUTarget
        from triton.backends.hcu.compiler import HIPBackend
        from triton._C.libtriton import ir, hcu
        from candidate_audit import catalog_anchors
        context = ir.context(); ir.load_dialects(context)
        HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(context)
        def read(path):
            module = ir.parse_mlir_module(str(path), context); module.context = context
            return json.loads(hcu.layout.analyze(module, 1))
        actual = read(Path(directory) / 'final.ttgir')
        expected = read(record['reference_ir'][reference])
        if actual['num_warps'] != expected['num_warps']: return False
        allocations = lambda catalog: [port['type'] for op in catalog['operations'] if op['name'] == 'ttg.local_alloc' for port in op['results']]
        if Counter(allocations(actual)) != Counter(allocations(expected)): return False
        metadata = json.loads((Path(directory) / 'compiler-metadata.json').read_text())
        source = json.loads(Path(record['references'][reference]).read_text()).get('shared_contract', {})
        if source.get('shared_bytes') is not None and source['shared_bytes'] != metadata.get('shared'): return False
        return not catalog_anchors(expected, True) - catalog_anchors(actual, True)

    def choose_frozen_witness(self, graph, directory, reference):
        from triton.backends.hcu.layout_search.contracts import OperatorPlan
        from triton.backends.hcu.layout_search.serde import kernel_plan_from_dict
        from probe_inputs import source_record_options
        self.selected = {}
        allowed = {}; compiled = {}; cached_failures = set()
        for row in self.calls:
            ids = set()
            for _, _, coverage in row['profiles']:
                ids.update(coverage['reference_anchor_matches'].get(reference, ()))
                for item in coverage['plans']:
                    lower = item.get('lowering', {})
                    if reference in lower.get('final_reference_anchor_matches', ()):
                        compiled[(row['id'], item['plan_id'])] = lower
            allowed[row['id']] = ids
            if not ids: raise ValueError('No generated kernel ownership witness for ' + row['key'] + ':' + reference)
        with (directory / 'operator-pool.jsonl').open() as stream:
            for line in stream:
                point = json.loads(line); assignments = dict(point['assignments'])
                if any(assignments[row['id']] not in allowed[row['id']] for row in self.calls): continue
                found = {}; plans = {}; invalid = False
                for row in self.calls:
                    plan_id = assignments[row['id']]; key = (row['id'], plan_id)
                    if key in cached_failures: invalid = True; break
                    if key in compiled:
                        result = compiled[key]
                    else:
                        choice, specification, wave = self.store.kernel_record(plan_id, row['profiles'])
                        options = dict(source_record_options(row['record']), num_warps=wave)
                        try:
                            result = self.workers.run({'schema': 'hcu-candidate-worker.v1', 'phase': 'lower',
                                'source': self.store.plan_sources.get(plan_id) or row['record']['ttir'], 'source_sha256': row['metadata']['sha256']['ttir'],
                                'options': options, 'plan': choice['plan'], 'specification': specification,
                                'original_pipeline': choice['family'] == 'original-pipeline',
                                'late_pipeline': choice.get('late_pipeline', False),
                                'artifact_root': str(self.output / 'extra-variants')})
                            result['directory'] = result.pop('artifact_directory')
                            result['kernel_plan'] = choice['plan']
                            if not self.matches_reference(result['directory'], row['record'], reference):
                                raise ValueError('Final typed ownership/shared contract does not match reference')
                            compiled[key] = result
                        except Exception as error:
                            cached_failures.add(key)
                            with (directory / 'rejected-witnesses.jsonl').open('a') as log:
                                log.write(json.dumps({'plan_id': plan_id, 'reason': str(error)}) + '\n')
                            invalid = True; break
                    if not result.get('kernel_plan'):
                        choice, _, _ = self.store.kernel_record(plan_id, row['profiles'])
                        result['kernel_plan'] = choice['plan']
                    plans[plan_id] = kernel_plan_from_dict(result['kernel_plan']); found[row['id']] = result
                if invalid: continue
                plan = OperatorPlan(graph.id, tuple(tuple(pair) for pair in point['assignments']))
                plan.validate(graph, plans)
                self.selected = found
                (directory / (reference + '-witness.json')).write_text(json.dumps({
                    'operator_plan': asdict(plan), 'id': plan.id, 'variants': found,
                    'emitted_in_frozen_operator_pool': True, 'model_called': False}, indent=2))
                return
        raise ValueError('Frozen complete operator pool has no materializable joint witness: ' + reference)

    def execute_phase4(self, operator, case, index):
        self.operator = operator; self.case = case['id']
        module = self.module(operator, proxy=False)
        harness = self
        def compile_kernel(c, version, kernel, params, grid, launch, stage=None):
            compiled = harness.launch(kernel, params, grid, launch, stage)
            return {'sha256': {'hsaco': hashlib.sha256(compiled.asm['hsaco']).hexdigest()}}, {}
        session = SimpleNamespace(category='basic', op=operator.split('/')[-1], modules={'tle_kernels': module},
            compile=compile_kernel, aggregate=lambda c,v,parts,physical: {'sha256': {key:value['sha256'] for key,value in parts.items()}})
        method = {'group_mm':'group_mm_case', 'conv2d':'conv2d_case', 'fused_marlin_moe_w8a16_int8':'marlin_case'}[session.op]
        result = self.phase4[method](session, case, index)
        buffers = self._captures.get('buffers', {})
        if buffers:
            self.prefix_effects = [('allocation', 'original Marlin allocate/initialize', (), tuple(buffers.values()))]
        return result

    def execute_clamp(self, case, index):
        torch = self.torch
        torch.manual_seed(41000 + index)
        values = self.clamp['inputs'](case); expected = self.clamp['reference'](case, values)
        guards = self.clamp_checks.memory_guards(torch, values, expected)
        for name in expected: values[name].fill_(float('nan'))
        kernel = getattr(self.module(self.operator), case['capture']['name'])
        kernel[tuple(case['capture']['grid'])](**values, **case['capture']['options'])
        self.clamp_checks.check_memory_guards(torch, guards)
        return self.clamp_checks.compare_outputs(torch, values, expected)

    def execute_inv(self, case, index):
        data = self._inv_data
        kernel = self.module(self.operator)._fused_inv_rope_fp8_quant_per_head
        invoke, reset, check, _, _ = self.phase2.bind_inv(data, case, kernel,
            'tle' if self.mode == 'original' else 'candidate')
        reset(); invoke(); self.torch.cuda.synchronize()
        return check()

    def execute_rms(self, case, index):
        stage, m, n, dtype = case
        self.rms.__globals__['TLE'] = self.module(self.operator)
        return self.rms(stage, m, n, dtype, True)

    def execute_mv(self, case, index):
        self.mv.__globals__['TLE'] = self.module(self.operator).mv_kernel
        return self.mv(case, index, SimpleNamespace(probe=True, audit_only=True), {}, {})

    def execute_upper(self, case, index):
        torch, triton = self.torch, self.triton
        data = self.upper['inputs'](case, index)
        ref = self.upper['reference'](data)
        original = {key: data[key].clone() for key in ('q','kv','scales','weights','table','lens','packed')}
        work = self.upper['original_preprocess'](data)
        out = torch.full((data['rows'], data['out_len']), data['fill'], device='cuda')
        block = 256 if case['ctx'] <= 2048 else 512 if case['ctx'] <= 4096 else 1024 if case['ctx'] <= 8192 else 2048
        params = (work['q'], work['kv'], work['scales'], data['weights'], work['table'], out, work['lens'],
                  data['rows'], data['ctx'], 64, 128, data['out_len'], 64, data['bpr'], data['nphys'],
                  8192, 128, data['bpr'], data['out_len'], 64)
        self.module(self.operator)._mqa_logits_kernel[(triton.cdiv(case['ctx'], block), case['rows'])](
            *params, BLOCK_KV=block, BLOCK_D=128, NUM_BLOCKS=block//64,
            num_warps=4, num_stages=2, waves_per_eu=1)
        torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-4)
        assert torch.equal(torch.isneginf(out), torch.isneginf(ref))
        for key in ('q','kv','scales','table','lens'):
            torch.testing.assert_close(work[key], data[key], atol=0, rtol=0)
        for key, value in original.items(): torch.testing.assert_close(data[key], value, atol=0, rtol=0)
        self.prefix_effects = [('preprocess', 'original packed KV unpack, context repeat/max, table/Q conversion and output initialization',
            tuple(data[key] for key in ('packed','q','table','lens')),
            tuple(work[key] for key in ('q','kv','scales','table','lens','max_device')) + (out,))]
        self._captures['out'] = out
        return {'correctness':'passed', 'original_preprocessing_executed': True}

    def execute_rms_backward(self, case, index):
        torch, triton = self.torch, self.triton
        m, n, dtype_name = case
        torch.manual_seed(17101 + m + n)
        dtype = getattr(torch, dtype_name)
        x = torch.randn((m, n), device='cuda', dtype=dtype)
        weight = torch.randn((n,), device='cuda', dtype=dtype)
        dy = torch.randn_like(x); inverse = torch.rsqrt(x.float().square().mean(-1) + 1e-5)
        dx = torch.empty_like(x); partial = torch.empty((triton.cdiv(m, 16), n), device='cuda', dtype=torch.float32)
        module = self.module(self.operator)
        self.case = f'dx_m{m}_n{n}_{dtype_name}'
        module.rms_norm_grad_dx_kernel[(m,)](x, dy, inverse, dx, weight, n, 1, n, 1, n, 1e-5,
            triton.next_power_of_2(n), num_warps=4, num_stages=2, waves_per_eu=1)
        self.case = f'dw_m{m}_n{n}_{dtype_name}'
        module.rms_norm_grad_dw_kernel[(triton.cdiv(m,16),triton.cdiv(n,256))](x,dy,inverse,partial,
            n,1,n,1,m,n,16,256,num_warps=4,num_stages=2,waves_per_eu=1)
        dw_float = partial.sum(0, dtype=torch.float32); dw = dw_float.to(dtype)
        norm = x.float() * inverse[:,None]; d = dy.float() * weight
        reference_dx = ((d - norm/n * (norm*d).sum(-1)[:,None]) * inverse[:,None]).to(dtype)
        product = x.float() * dy.float() * inverse[:,None]
        reference_partial = torch.stack([product[i*16:min((i+1)*16,m)].sum(0) for i in range(triton.cdiv(m,16))])
        tolerance = .03 if dtype == torch.bfloat16 else 8e-5
        torch.testing.assert_close(dx, reference_dx, atol=tolerance, rtol=tolerance)
        torch.testing.assert_close(partial, reference_partial, atol=5e-3, rtol=5e-3)
        torch.testing.assert_close(dw_float, product.sum(0), atol=5e-3, rtol=5e-3)
        self.post_effects = [('dw_sum_cast', 'original float32 sum(partial_DW, dim=0), then input-dtype cast',
                              (partial,), (dw_float,dw))]
        self._captures.update(output=dx, partial_dw=partial, final_dw=dw)
        return {'correctness':'passed', 'kernel_occurrences':2, 'fixed_float32_sum_and_dtype_cast_executed':True,
                'partial_dw_original_tolerance':[.005,.005]}

    def jobs(self):
        tools = self.args.suite / 'validation/tools'; inputs = self.args.suite / 'validation/inputs'
        result = []
        def add(operator, cases, execute, references=('gluon_optimized',)):
            if self.args.only and self.args.only != operator.split('/')[-1]: return
            for index, case in enumerate(cases): result.append((operator,case,index,execute,references))
        add('basic/silu_and_mul_with_clamp', json.loads((inputs/'silu_and_mul_with_clamp.json').read_text())['cases'], self.execute_clamp)
        for operator in ('group_mm','conv2d','fused_marlin_moe_w8a16_int8'):
            op='basic/'+operator
            cases=json.loads((inputs/'phase4/basic'/(operator+'.json')).read_text())['cases']
            add(op,cases,lambda c,i,op=op:self.execute_phase4(op,c,i))
        add('basic/fused_inv_rope_fp8_quant',self.phase2.inv_cases(),self.execute_inv,('gluon_optimized','gluon_optimized_2'))
        tree=ast.parse((tools/'run_rms_norm.py').read_text()); tables={}
        for node in tree.body:
            if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('FORWARD','BACKWARD') for t in node.targets):
                tables[node.targets[0].id]=ast.literal_eval(node.value)
        rms=[('forward',*case)for case in tables['FORWARD']]+[(stage,*case)for case in tables['BACKWARD']for stage in ('dx','dw')]
        add('basic/rms_norm',rms,self.execute_rms,('gluon_optimized','gluon_optimized_2'))
        add('basic/rms_norm',tables['BACKWARD'],self.execute_rms_backward,('gluon_optimized','gluon_optimized_2'))
        add('basic/mv',json.loads((inputs/'mv.json').read_text())['cases'],self.execute_mv)
        add('upper/fp8_fp4_paged_mqa_logits',json.loads((inputs/'upper-fp8_fp4_paged_mqa_logits.json').read_text())['cases'],self.execute_upper)
        return result

    def capture_record(self, graph, directory):
        directory.mkdir(parents=True,exist_ok=True)
        records=[{'id':row['id'],'key':row['key'],'stage':row['stage']}for row in self.calls]
        (directory/'capture.json').write_text(json.dumps({'graph':asdict(graph),'calls':records},indent=2))

    def restore_record(self, directory):
        from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
        data=json.loads((directory/'capture.json').read_text())
        graph=operator_graph_from_dict(data['graph']);calls={call.id:call for call in graph.calls}
        self.calls=[]
        for row in data['calls']:
            record=self.store.records[row['key']];metadata=json.loads(Path(record['metadata']).read_text())
            original_wave=metadata.get('launch',{}).get('num_warps',metadata['metadata']['num_warps'])
            profiles=sorted(self.store.profiles[row['key']],key=lambda item:(item[0]!=original_wave,item[0]))
            self.calls.append(dict(row,call=calls[row['id']],record=record,metadata=metadata,profiles=profiles))
        return graph

    def run(self):
        torch=self.torch
        for operator,case,index,execute,references in self.jobs():
            self.operator=operator
            if isinstance(case,dict):case_id=case['id']
            elif len(case)==4:case_id=f'{case[0]}_m{case[1]}_n{case[2]}_{case[3]}'
            else:case_id=f'backward_m{case[0]}_n{case[1]}_{case[2]}'
            if self.args.case and self.args.case!=case_id:continue
            self.case=case_id;self.calls=[];self.controls=[];self.storage={};self.tensors={};self.specs={}
            self._active={};self._captures={};self.prefix_effects=[];self.post_effects=[]
            self.checker_identity=hashlib.sha256(json.dumps([self.namespace['__checker_receipts'],operator,case_id,
                hashlib.sha256(Path(__file__).read_bytes()).hexdigest()],sort_keys=True).encode()).hexdigest()
            directory=self.output/operator.replace('/','-')/case_id
            entry={'operator':operator,'case':case_id,'stage':self.args.mode,'checks':[],
                   'model_called':False,'performance_selection':False}
            self.results.append(entry)
            try:
                if self.args.mode=='prepare':
                    graph=self.restore_record(directory)
                    # The frozen native domains and actual call graph alone
                    # generate the pool; only then may the observer read labels.
                    # Reusing the already captured graph avoids GPU execution.
                    self.freeze_restored_pool(graph,directory)
                    for reference in references:self.choose_frozen_witness(graph,directory,reference)
                    entry['prepared']=True;entry['passed']=True
                else:
                    if operator.endswith('fused_inv_rope_fp8_quant'):self._inv_data=self.phase2.make_inv(case,index)
                    torch.manual_seed(240000+index);self.mode='original'
                    entry['original_checker']=execute(case,index)
                    original_capture={key:value.clone()for key,value in self._captures.get('buffers',{}).items()
                                      if key in ('inter1','inter2','inter3','output')}
                    original_output=self._captures.get('out')
                    if original_output is not None:original_output=original_output.clone()
                    self.case=case_id;graph=self.graph()
                    entry['kernel_occurrences']=len(graph.calls)
                    entry['fixed_effects']=[effect.semantic for effect in graph.fixed_effects]
                    if self.args.mode=='capture':
                        self.capture_record(graph,directory)
                    else:
                        from triton.backends.hcu.layout_search.contracts import OperatorPlan
                        from triton.backends.hcu.layout_search.operator import StorageBindings
                        from triton.backends.hcu.layout_search.serde import kernel_plan_from_dict,operator_graph_from_dict
                        frozen=operator_graph_from_dict(json.loads((directory/'capture.json').read_text())['graph'])
                        if graph.id!=frozen.id:raise ValueError('Actual caller metadata/alias graph changed since capture')
                        for reference in references:
                            record=json.loads((directory/(reference+'-witness.json')).read_text())
                            self.selected=record['variants']
                            plan=OperatorPlan(graph.id,tuple(tuple(pair)for pair in record['operator_plan']['assignments']))
                            variants={kernel_plan_from_dict(value['kernel_plan']).id:kernel_plan_from_dict(value['kernel_plan'])
                                      for value in self.selected.values()}
                            plan.validate(graph,variants)
                            torch.manual_seed(240000+index);self.mode='candidate';self._active={};self._captures={};self.case=case_id
                            self.candidate_storage=StorageBindings()
                            numeric=execute(case,index)
                            if len(self._active)!=len(self.calls):raise ValueError('Incomplete candidate operator ledger')
                            if original_capture:
                                for key,expected in original_capture.items():
                                    torch.testing.assert_close(self._captures['buffers'][key],expected,atol=.01,rtol=.02)
                            if operator.endswith('conv2d')and original_output is not None:
                                torch.testing.assert_close(self._captures['out'],original_output,atol=0,rtol=0)
                            entry['checks'].append({'reference':reference,'passed':True,'original_checker':numeric,
                                                    'actual_kernel_occurrences':len(self._active)})
                    entry['passed']=True
            except Exception:
                entry['passed']=False;entry['traceback']=traceback.format_exc()
            directory.mkdir(parents=True,exist_ok=True)
            (directory/('numeric-'+self.args.mode+'.json')).write_text(json.dumps(entry,indent=2,default=str))
            (self.output/('results-'+self.args.mode+'.json')).write_text(json.dumps(self.results,indent=2,default=str))
            print(json.dumps({'operator':operator,'case':case_id,'stage':self.args.mode,'passed':entry['passed']}),flush=True)
            if not entry['passed']:print(entry['traceback'][-2500:],flush=True)
            self.artifacts.clear();self._captures.clear()
        failed=sum(not row['passed']for row in self.results)
        summary={'stage':self.args.mode,'cases':len(self.results),'failed':failed,'model_called':False,
                 'gpu_execution':self.args.mode!='prepare',
                 'complete_operator_pool_frozen_before_witness_selection':self.args.mode!='capture',
                 'original_numerical_checker_preserved':True,'performance_selection':False,
                 'full_target_acceptance':self.args.mode=='run'and bool(self.results)and failed==0}
        (self.output/('summary-'+self.args.mode+'.json')).write_text(json.dumps(summary,indent=2))
        print(json.dumps(summary),flush=True)
        return bool(failed or not self.results)

    def freeze_restored_pool(self, graph, directory):
        # Same producer as the live-capture path; no tensor values needed.
        self.freeze_pool(directory, graph=graph)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True,type=Path)
    parser.add_argument('--coverage',required=True,type=Path)
    parser.add_argument('--suite',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--mode',choices=('capture','prepare','run'),required=True)
    parser.add_argument('--only')
    parser.add_argument('--case')
    parser.add_argument('--operator-plans',type=int,default=65536)
    args=parser.parse_args()
    if args.operator_plans<1:raise ValueError('operator-plans must be positive')
    return NumericalHarness(args).run()


if __name__=='__main__':raise SystemExit(main())
