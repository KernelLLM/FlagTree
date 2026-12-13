"""Export original Triton/TLE bodies against frozen, source-traced callers.

Only JIT definitions, their literal constants and compiler imports are loaded;
standalone experiment guards, timers, GPU launchers and module effects are not
executed. Kernel bodies are copied without mathematical AST edits. Ambiguous
callee/binding evidence is rejected and remains in the scope ledger.
"""
import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import traceback


def sha(data):
    return hashlib.sha256(data).hexdigest()


def original_module(source, directory, additional_sources=()):
    tree = ast.parse(source.read_text())
    trees = [tree]
    for record in additional_sources:
        path = Path(record['path'])
        if sha(path.read_bytes()) != record['sha256']:
            raise ValueError('Pinned original source changed')
        trees.append(ast.parse(path.read_text()))
    seen_text = set()
    def embedded(value):
        if isinstance(value, dict):
            for child in value.values(): embedded(child)
        elif isinstance(value, (tuple, list)):
            for child in value: embedded(child)
        elif isinstance(value, str) and value not in seen_text:
            seen_text.add(value)
            if 'def ' not in value or '.jit' not in value:
                return
            try:
                candidate = ast.parse(value)
                if any(isinstance(node, ast.FunctionDef) for node in ast.walk(candidate)):
                    trees.append(candidate)
            except SyntaxError:
                try: embedded(json.loads(value))
                except (ValueError, TypeError): pass
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            embedded(node.value)
    functions = {}
    constants, imports = [], []
    for tree in trees:
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or '']
                if all(name.startswith(('triton', 'torch', 'math', 'typing')) for name in names) and not (
                        any('gluon' in name for name in names) or
                        isinstance(node, ast.ImportFrom) and any(alias.name == 'gluon' for alias in node.names)):
                    imports.append(node)
            if isinstance(node, ast.Assign) and all(isinstance(target, ast.Name) for target in node.targets):
                try:
                    ast.literal_eval(node.value)
                    constants.append(node)
                except (TypeError, ValueError):
                    if isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == 'tl.constexpr' and len(node.value.args) == 1:
                        try:
                            ast.literal_eval(node.value.args[0])
                            constants.append(node)
                        except (ValueError, TypeError): pass
            jit = ([d for d in node.decorator_list if ast.unparse(d.func if isinstance(d, ast.Call) else d)
                    in ('triton.jit', 'tle.jit', 'jit')] if isinstance(node, ast.FunctionDef) else [])
            if isinstance(node, ast.FunctionDef) and jit:
                clone = ast.parse(ast.unparse(node)).body[0]
                clone.decorator_list = jit
                body_sha = sha(ast.dump(ast.Module(body=node.body, type_ignores=[]), include_attributes=False).encode())
                if node.name in functions and functions[node.name][1] != body_sha:
                    raise ValueError('Distinct original namespaces define the same JIT name: ' + node.name)
                functions[node.name] = clone, body_sha
    if not functions:
        raise ValueError('No original, unencoded Triton/TLE kernel body in the frozen program')
    header = ast.parse('import math\nimport torch\nimport triton\nimport triton.language as tl\nimport triton.experimental.tle as tle\n').body
    module = ast.Module(body=header + imports + constants + [node for node, _ in functions.values()], type_ignores=[])
    ast.fix_missing_locations(module)
    path = directory / 'original_jit.py'
    path.write_text('# Original mathematical JIT bodies; provenance in capture.json.\n' + ast.unparse(module) + '\n')
    name = 'candidate_original_' + sha(source.read_bytes())
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    sys.modules[name] = loaded
    spec.loader.exec_module(loaded)
    return loaded, functions


def worker(case, output):
    from emit_candidate_ttgir import NoModelImports
    sys.meta_path.insert(0, NoModelImports())
    from triton.backends.hcu.layout_search.contracts import TensorSpec, OperatorGraph
    from triton.backends.hcu.layout_search.frontend import export_jit_specialization
    from triton.backends.hcu.layout_search.host import dtype_name
    import triton._flagtree_backend as backend_selection
    backend_selection.FLAGTREE_BACKEND = 'hcu'
    output.mkdir(parents=True, exist_ok=False)
    source = Path(case['baseline']['source'])
    if sha(source.read_bytes()) != case['baseline']['source_sha256']:
        raise ValueError('Frozen original program changed')
    module, functions = original_module(source, output, case.get('original_sources', ()))
    tensors = {}
    def value(item):
        if not isinstance(item, dict):
            return item
        if 'shape' not in item or 'storage' not in item:
            raise ValueError('Compile-time object is not a source tensor/scalar: ' + repr(item))
        dtype = dtype_name(item['dtype'])
        dtype = {'float8_e4m3fn': 'fp8e4nv', 'float8_e4m3fnuz': 'fp8e4b8',
                 'float8_e5m2': 'fp8e5', 'float8_e5m2fnuz': 'fp8e5b16'}.get(dtype, dtype)
        sizes = {'i1': 1, 'i8': 1, 'u8': 1, 'fp8e4nv': 1, 'fp8e4b8': 1, 'fp8e5': 1, 'fp8e5b16': 1,
                 'fp16': 2, 'bf16': 2, 'i16': 2, 'fp32': 4, 'i32': 4, 'fp64': 8, 'i64': 8}
        offset = item.get('storage_offset', 0)
        alignment = math.gcd(16, offset * sizes[dtype])
        key = item['storage'], tuple(item['shape']), tuple(item['strides']), dtype, offset
        if key not in tensors:
            tensors[key] = TensorSpec('tensor' + str(len(tensors)), key[1], dtype, key[2], str(key[0]), offset, alignment=alignment)
        return tensors[key]
    calls, controls, sources, bodies = [], {}, {}, []
    for ordinal, row in enumerate(case['baseline']['calls']):
        supplied = dict(zip(row['argument_formals'], row['arguments']))
        for original, captured in case.get('argument_aliases', {}).items():
            if captured in supplied:
                supplied[original] = supplied[captured]
        suitable = []
        for name, (node, body_sha) in functions.items():
            if not any(isinstance(item, ast.Call) and ast.unparse(item.func) in ('tl.program_id', 'tle.program_id') for item in ast.walk(node)):
                continue
            parameters = [arg.arg for arg in node.args.posonlyargs + node.args.args]
            required = parameters[:len(parameters) - len(node.args.defaults)] if node.args.defaults else parameters
            if set(required) <= supplied.keys():
                suitable.append((name, parameters, body_sha))
        exact = [entry for entry in suitable if entry[0] == row['kernel_symbol']]
        suitable = exact or suitable
        if len(suitable) != 1:
            raise ValueError('No unique original callee with exact named source bindings: ' + repr([entry[0] for entry in suitable]))
        name, parameters, body_sha = suitable[0]
        bound = {key: value(supplied[key]) for key in parameters if key in supplied}
        call_id = 'call' + str(ordinal)
        exported = export_jit_specialization(getattr(module, name), bound, row['grid'], output / call_id,
            callsite=call_id, options={key: value for key, value in row['launch_options'].items() if key not in parameters},
            grid_provenance='frozen original source-traced caller')
        calls.append(exported.call)
        controls.update((control.name, control) for control in exported.controls)
        sources[call_id] = dict(ttir=str(exported.source.ttir), source_stage='ttir', options=exported.source.options)
        bodies.append(dict(name=name, mathematical_body_ast_sha256=body_sha))
    graph = OperatorGraph(case['scope'] + ':' + case['case'], tuple(calls), (), tuple(call.id for call in calls),
                          tuple(tensors.values()), tuple(controls.values()))
    refs = []
    for target in case['targets']:
        if len(target['kernels']) != len(calls):
            raise ValueError('Delivered target has a different complete call graph')
        for ordinal, kernel in enumerate(target['kernels']):
            refs.append(dict(kernel, call='call' + str(ordinal), program=target['program']))
    result = dict(name=case['scope'], scope=case['scope'], case=case['case'], references=refs,
        input=dict(graph=asdict(graph), sources=sources), input_provenance=dict(
            source_traced_metadata_caller=True, gpu_capture=False, original_math_bodies=bodies,
            original_program_sha256=case['baseline']['source_sha256'], all_shapes=False, scope=case['workload_scope']))
    (output / 'capture.json').write_text(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--case-index', type=int)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    if args.case_index is not None:
        try:
            worker(cases[args.case_index], args.output)
        except Exception:
            traceback.print_exc()
            sys.exit(1)
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        suite, failures = [], []
        for index, case in enumerate(cases):
            output = args.output / str(index)
            with (args.output / (str(index) + '.log')).open('wb') as log:
                result = subprocess.run([sys.executable, '-B', __file__, '--cases', str(args.cases),
                    '--output', str(output), '--case-index', str(index)], stdout=log, stderr=subprocess.STDOUT)
            (args.output / (str(index) + '.exit')).write_text(str(result.returncode) + '\n')
            if result.returncode:
                failures.append(dict(scope=case['scope'], workload=case['case'], status='needs-input-capture', exit_code=result.returncode))
            else:
                suite.append(json.loads((output / 'capture.json').read_text()))
            (args.output / 'suite.json').write_text(json.dumps(suite, indent=2))
            (args.output / 'capture-errors.json').write_text(json.dumps(failures, indent=2))
        print(json.dumps(dict(captured=len(suite), errors=len(failures))))
