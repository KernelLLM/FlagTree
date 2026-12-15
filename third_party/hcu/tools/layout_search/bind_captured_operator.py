#!/usr/bin/env python3
"""Bind an already documented single-call capture, preserving views/aliases.

The caller establishes the operator invocation boundary. This adapter only
binds the actual official TTIR ABI to its saved launch; a kernel name alone
does not establish a complete operator region.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path


def bind(identity_path, entry):
    from triton._C.libtriton import ir, hcu
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_search.frontend import bind_frontend_abi
    from triton.backends.hcu.layout_search.contracts import TensorSpec, KernelCall, OperatorGraph
    from triton.backends.hcu.layout_search.compiler import file_sha256
    identity_path = Path(identity_path)
    record = json.loads(identity_path.read_text())
    if record['schema'] != 'official-layout-reference-ttgir.v1' or \
            not record['triton'].startswith('/work/upstream/src/python/'):
        raise ValueError('An official source export is required')
    launch = record['launch_metadata']
    source = identity_path.parent / 'source.ttir'
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
    module = ir.parse_mlir_module(str(source), context); module.context = context
    abi = json.loads(hcu.layout.arguments(module))
    values = {}
    for name, value in launch['arguments'].items():
        if isinstance(value, dict) and value.get('kind') == 'tensor':
            values[name] = TensorSpec(name, tuple(value['shape']), value['dtype'], tuple(value['strides']),
                                     value.get('storage', name), offset=value.get('storage_offset', 0),
                                     alignment=value['alignment'])
        else:
            values[name] = value
    arguments, controls, tensors = bind_frontend_abi(abi, values, callsite='entry')
    grid = tuple(launch['grid']) + (1,) * (3 - len(launch['grid']))
    call = KernelCall('entry', file_sha256(source), tuple(t.name for t in tensors), grid,
                      'documented_single_call_region:' + entry, arguments=arguments)
    graph = OperatorGraph(entry, (call,), (), ('entry',), tensors, controls)
    return {'graph': asdict(graph), 'sources': {'entry': {'ttir': str(source), 'options': launch['options']}},
            'provenance': {'official_identity': str(identity_path),
                           'source_record_sha256': launch['source_record_sha256'],
                           'storage_aliases_and_offsets_preserved': True,
                           'scope': 'caller-documented single-call operator invocation'}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--identity', type=Path, required=True)
    parser.add_argument('--documented-entry', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    graph = bind(args.identity, args.documented_entry)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as output:
        output.write(json.dumps(graph, indent=2) + '\n')


if __name__ == '__main__':
    main()
