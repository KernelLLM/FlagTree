"""Compile and numerically check one already-frozen layout witness.

The fixture and tolerances come from immutable archived validation code. The
caller must hold the existing host GPU coordination lock for --run. This tool
never generates a candidate, selects by timing, or runs a performance loop.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, data):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')


def prepare(request, output):
    from emit_candidate_ttgir import NoModelImports
    sys.meta_path.insert(0, NoModelImports())
    from triton.backends.hcu.layout_search.compiler import KernelCompiler
    from triton._C import libtriton
    record = json.loads(Path(request['kernel_record']).read_text())
    final = Path(request['final_ttgir'])
    before = digest(final)
    if before != request['final_ttgir_sha256']:
        raise ValueError('Frozen witness final TTGIR changed')
    compiler = KernelCompiler(record['source'], record['options'], candidate_cap=0,
                              candidate_mode=True, original_pipeline=record['original_pipeline'],
                              late_pipeline=record['late_pipeline'], structural_mode=record['structural_mode'])
    if compiler.compilation_identity != record['plan']['compilation_identity']:
        raise ValueError('Witness compiler identity is not the frozen compiler')
    lowered = compiler.lower(record['specification'], final.parent.parent)
    if lowered.directory != final.parent or digest(final) != before:
        raise ValueError('ISA continuation did not retain the exact frozen final TTGIR')
    compiler.finalize_binary(lowered)
    proof = final.parent / 'structural-proof.json'
    result = {'status': 'prepared', 'gpu_execution': False,
              'artifact_directory': str(lowered.directory), 'native_sha256': digest(libtriton.__file__),
              'structural_mode': record['structural_mode'], 'final_ttgir_sha256': before,
              'structural_proof_sha256': digest(proof) if proof.exists() else None,
              'kernel_record_sha256': digest(request['kernel_record']), 'model_called': False}
    write(output, result)
    print(json.dumps(result), flush=True)


def run(request, prepared, output):
    import torch
    from triton.backends.hcu.layout_search.runtime import load_selected_variant, exported_variant_abi, bind_exported_arguments
    from triton._C import libtriton
    receipt = json.loads(Path(prepared).read_text())
    if digest(libtriton.__file__) != receipt['native_sha256']:
        raise ValueError('GPU loader has a different native compiler identity')
    if torch.cuda.device_count() != 1:
        raise ValueError('Witness runner expects the private one-device container')
    properties = torch.cuda.get_device_properties(0)
    if properties.gcnArchName.split(':')[0] != 'gfx936':
        raise ValueError('Witness target differs from gfx936')
    fixture = request['fixture']; path = Path(fixture['path'])
    if digest(path) != fixture['sha256']:
        raise ValueError('Archived fixture/oracle changed')
    spec = importlib.util.spec_from_file_location('archived_layout_witness_fixture', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    case = fixture['case']
    data = getattr(module, fixture['make'])(case, fixture['case_index'])
    _, reset, check, grid, launch = getattr(module, fixture['bind'])(data, case, None, 'candidate')
    original = json.loads(Path(request['kernel_record']).read_text())
    for name in ('num_stages', 'waves_per_eu'):
        if name in launch and launch[name] != original['options'].get(name, launch[name]):
            raise ValueError('Original non-layout launch context changed: ' + name)
    if list(grid) != request['grid']:
        raise ValueError('Actual fixture grid differs from the archived call')
    values = {}
    for name, binding in request['bindings'].items():
        if isinstance(binding, str):
            values[name] = data[binding]
        elif 'constant' in binding:
            values[name] = binding['constant']
        elif 'stride' in binding:
            key, axis = binding['stride']; values[name] = data[key].stride(axis)
        else:
            raise ValueError('Unsupported explicit ABI binding')
    directory = Path(receipt['artifact_directory'])
    if digest(directory / 'final.ttgir') != receipt['final_ttgir_sha256']:
        raise ValueError('Prepared final TTGIR changed')
    abi = exported_variant_abi(directory)
    native = bind_exported_arguments(abi, values)
    compiled = load_selected_variant(directory)
    untouched = {name: data[name].clone() for name in request.get('extra_readonly_inputs', ())}
    reset()
    compiled[tuple(grid) + (1,) * (3 - len(grid))](*native)
    torch.cuda.synchronize()
    numerical = check()
    for name, expected in untouched.items():
        torch.testing.assert_close(data[name], expected, atol=0, rtol=0)
    tensor_bindings = []
    storage_ids = {}
    for i, value in enumerate(native):
        if isinstance(value, torch.Tensor):
            pointer = value.untyped_storage().data_ptr()
            storage = storage_ids.setdefault(pointer, 'storage' + str(len(storage_ids)))
            tensor_bindings.append({'index': i, 'shape': list(value.shape), 'stride': list(value.stride()),
                                    'dtype': str(value.dtype), 'storage_offset': value.storage_offset(),
                                    'storage': storage})
        else:
            tensor_bindings.append({'index': i, 'scalar': value})
    result = dict(receipt, status='passed', gpu_execution=True, performance_timing=False,
                  scope=request['scope'], case=case, grid=list(grid), numerical=numerical,
                  fixture_sha256=fixture['sha256'], fixture_case_index=fixture['case_index'],
                  native_arguments=tensor_bindings, extra_readonly_inputs=list(untouched),
                  device={'name': properties.name, 'arch': properties.gcnArchName})
    write(output, result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--prepare', action='store_true')
    parser.add_argument('--run', type=Path, help='prepared ISA receipt; caller holds the host GPU lock')
    args = parser.parse_args()
    if args.prepare == bool(args.run):
        raise ValueError('Choose exactly one of --prepare or --run')
    request = json.loads(args.request.read_text())
    if args.prepare:
        prepare(request, args.output)
    else:
        run(request, args.run, args.output)


if __name__ == '__main__':
    main()
