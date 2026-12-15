"""Capture accepted hard workloads from original, unencoded TLE inputs.

Evaluate only frozen pure host argument projections on metadata tensors. Bind
through the actual Native public ABI, retaining view/storage identity and the
original complete call order. References never enter candidate generation.
"""
import argparse
import ast
from dataclasses import asdict
import hashlib
import importlib
import json
import math
from pathlib import Path
import sys
import traceback


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def capture(root, output, existing):
    import torch
    from triton.backends.hcu.layout_search.contracts import ControlBinding, ControlOrigin, KernelCall, OperatorGraph, TensorSpec
    from triton.backends.hcu.layout_search.frontend import bind_frontend_abi, DescriptorSpec
    from validate_operator_layout_repair import context, read_arguments
    sys.path.insert(0, str(root / 'input-producer-v8'))
    producer = importlib.import_module('prepare_hard')
    neutral = json.loads((root / 'hard-neutral.json').read_text())
    tle_inputs = json.loads((root / 'tle-inputs.json').read_text())
    already = {row['scope'] for row in json.loads(existing.read_text())}
    original_descriptor, original_scope = producer.descriptor, producer.Scope
    retained, call_cache = [], {}
    def descriptor(value, module):
        result = original_descriptor(value, module)
        tensor = value if isinstance(value, module.Tensor) else value[0] if isinstance(value, tuple) and value and isinstance(value[0], module.Tensor) else None
        if tensor is not None:
            retained.append(tensor)
            result['storage_token'] = str(tensor.untyped_storage()._cdata)
        return result
    producer.descriptor = descriptor
    def stable(value):
        if isinstance(value, torch.Tensor):
            return ('tensor', value.untyped_storage()._cdata, tuple(value.shape), tuple(value.stride()), value.storage_offset())
        if isinstance(value, dict):
            return tuple((k, stable(v)) for k, v in sorted(value.items()))
        if isinstance(value, (list, tuple)):
            return tuple(stable(v) for v in value)
        if value is None or type(value) in (int, float, str, bool):
            return value
        return repr(value)
    class Scope(original_scope):
        def assignment(self, name, *args, **kwargs):
            value, node = super().assignment(name, *args, **kwargs)
            if name in ('grid', 'agrid') and type(value) is int:
                value = (value,)
            return value, node

        def resolve(self, name, *args, **kwargs):
            value = super().resolve(name, *args, **kwargs)
            nodes = [node for node in self.tree.body if isinstance(node, ast.FunctionDef) and node.name == name]
            if not callable(value) or not nodes:
                return value
            node = nodes[0]
            parameters = {arg.arg for arg in node.args.posonlyargs + node.args.args + node.args.kwonlyargs}
            local = {item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store)}
            free = {item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Load)} - parameters - local
            captured = tuple((key, stable(self.values[key])) for key in sorted(free & self.values.keys()))
            def evaluate(*arguments, **keywords):
                key = str(self.source), name, stable(arguments), stable(keywords), captured
                if key not in call_cache:
                    call_cache[key] = value(*arguments, **keywords)
                return call_cache[key]
            return evaluate
    producer.Scope = Scope
    ctx = context()
    suite, errors = [], []
    for group in neutral['groups']:
        scope = 'hard81-new/' + group['operator']
        if scope in already:
            continue
        try:
            retained.clear(); call_cache.clear()
            record = tle_inputs[group['operator']]
            meta = record['metadata']
            stages = list(meta.get('kernels', {}).items()) or [('kernel', meta)]
            declared = group['input_case'].get('stages', group['input_case'].get('dispatch', ()))
            if not isinstance(declared, (list, tuple)):
                declared = ()
            if declared:
                labels = [row.get('label', row.get('name')) for row in sorted(declared, key=lambda row: row.get('order', 0))]
                if 'activation' in dict(stages) and 'activation' not in labels:
                    # The archived Marlin caller launches activation immediately
                    # before stage order 5; the source projection records this.
                    position = next(n for n, row in enumerate(sorted(declared, key=lambda row: row.get('order', 0))) if row.get('order') == 5)
                    labels.insert(position, 'activation')
                if set(labels) == set(dict(stages)):
                    stages = [(key, dict(stages)[key]) for key in labels]
            tensors, controls, calls, sources = {}, {}, [], {}
            def tensor(value, name):
                token = value.get('storage_token')
                if token is None:
                    original = group['input_case'].get('capture', {}).get('arguments', {}).get(name, {})
                    host = root / 'hard-source/validation/tools/run_phase1.py'
                    allocation = next(node for node in ast.parse(host.read_text()).body
                                      if isinstance(node, ast.FunctionDef) and node.name == 'inputs')
                    # Exact allocation-key rule in the original saved caller:
                    # a missing alias list means a private allocation by name.
                    if not any(isinstance(node, ast.Assign) and ast.unparse(node.value) == "tuple(alias) if alias else ('private', n)"
                               for node in ast.walk(allocation)):
                        raise ValueError('Original phase1 allocation/alias contract changed')
                    if name not in group['input_case'].get('capture', {}).get('arguments', {}):
                        raise ValueError('Missing original source tensor binding for ' + name)
                    aliases = original.get('aliases_input_storage', [])
                    token = 'captured-input-' + str(aliases) if aliases else 'captured-fresh-output-' + name
                key = token, tuple(value['shape']), value['dtype'].removeprefix('torch.'), tuple(value['strides']), value.get('storage_offset', 0)
                if key not in tensors:
                    element_bytes = torch.empty((), device='meta', dtype=getattr(torch, key[2])).element_size()
                    tensors[key] = TensorSpec('tensor' + str(len(tensors)), key[1], key[2], key[3], 'storage-' + str(token), key[4],
                                             alignment=math.gcd(16, key[4] * element_bytes))
                return tensors[key]
            proofs = []
            for ordinal, (key, original_meta) in enumerate(stages):
                km = dict(original_meta)
                km.setdefault('kernel', km['metadata']['name'])
                args, grid, driver, proof = producer.bindings(root, group, {'id': 'tle'}, key, km, torch)
                source_file = root / 'hard-source' / km['source']
                names = producer.formals(source_file, km['kernel'])
                source = root / record['sources'][key]['path']
                if digest(source) != record['sources'][key]['sha256']:
                    raise ValueError('Original TLE TTIR changed')
                values = {}
                expansions = {}
                for name, value in zip(names, args):
                    if isinstance(value, dict) and 'shape' in value:
                        if 'tensor_descriptor' in value:
                            from triton.backends.hcu.driver import make_tensordesc_arg
                            base = tensor(value, name)
                            desc = value['tensor_descriptor']
                            values[name] = DescriptorSpec(base, tuple(desc['shape']), tuple(desc['strides']), tuple(desc['block_shape']))
                            # Archived TTIR binding only: the software codec can
                            # expand DescriptorSpec directly, without fake tensors.
                            expansions[name] = make_tensordesc_arg(values[name], (km['launch']['num_warps'],), None)
                        else:
                            values[name] = tensor(value, name)
                    elif type(value) in (int, float, bool):
                        values[name] = ControlBinding('call%d:%s' % (ordinal, name), value, ControlOrigin.DERIVED_METADATA, str(driver))
                    else:
                        values[name] = value
                call_id = 'call' + str(ordinal)
                bindings, scalar_origins, exposed = bind_frontend_abi(read_arguments(source, ctx), values,
                    callsite=call_id, descriptor_expansions=expansions)
                controls.update((item.name, item) for item in scalar_origins)
                buffers = tuple(dict.fromkeys(binding.tensor for binding in bindings if binding.tensor is not None))
                calls.append(KernelCall(call_id, digest(source), buffers, tuple(grid) + (1,) * (3 - len(grid)),
                    'actual original host source projection:' + str(driver), arguments=bindings))
                sources[call_id] = dict(ttir=str(source), source_stage='ttir', options=km['launch'])
                proofs.append(proof)
            graph = OperatorGraph(scope + ':' + group['workload'], tuple(calls), (), tuple(call.id for call in calls),
                                  tuple(tensors.values()), tuple(controls.values()))
            references = []
            for target in group['candidates']:
                if target['id'] == 'gluon_baseline':
                    continue
                target_meta = target['metadata']; target_stages = dict(target_meta.get('kernels', {})) or {'kernel': target_meta}
                if set(target_stages) != {key for key, _ in stages}:
                    raise ValueError('Accepted target has a different call graph')
                for ordinal, (key, _) in enumerate(stages):
                    prefix = root / 'hard-source' / target['artifact_prefix']
                    if 'kernels' in target_meta:
                        prefix = prefix / key
                    path = prefix.with_suffix('.ttgir')
                    if digest(path) != target_stages[key]['sha256']['ttgir']:
                        raise ValueError('Accepted manual artifact changed')
                    references.append(dict(call='call' + str(ordinal), path=str(path), sha256=digest(path), program=target['id']))
            suite.append(dict(name=group['id'], scope=scope, case=group['workload'], input=dict(graph=asdict(graph), sources=sources),
                references=references, input_provenance=dict(host_evaluated_on_metadata_tensors=True, gpu_capture=False,
                    public_abi='actual Native export', source_projections=proofs, logical_tile='original TLE TTIR', all_shapes=False)))
        except Exception as error:
            errors.append(dict(scope=scope, status='needs-input-capture', error=str(error), traceback=traceback.format_exc()))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'suite.json').write_text(json.dumps(suite, indent=2))
    (output / 'capture-errors.json').write_text(json.dumps(errors, indent=2))
    print(json.dumps(dict(captured=len(suite), errors=len(errors))))
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--existing-suite', type=Path, required=True)
    args = parser.parse_args()
    sys.exit(capture(args.root, args.output, args.existing_suite))
