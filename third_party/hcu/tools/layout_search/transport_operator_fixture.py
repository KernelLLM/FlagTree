"""Bind the unchanged archived CP host workload and its exact original oracle.

This adapter supplies actual tensors, scalar ABI, launch options and the whole
single-call boundary. It contains no layout proposal or performance selection.
"""
import hashlib
import importlib.util
import inspect
from pathlib import Path


def load(record, name):
    path = Path(record['path'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
        raise ValueError('Archived original source changed')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make(case):
    host = load(case['original_host'], 'archived_transport_host')
    device = load(case['original_device'], 'archived_transport_device')
    original_case = next(c for c in host.cp_cases() if c['id'] == case['id'])
    if original_case != case['original_case']:
        raise ValueError('Frozen case differs from the original host parameters')
    base = host.make_cp(original_case, case['original_case_index'])
    kernel = device._cp_gather_indexer_quant_cache_kernel
    invoke, reset, check, grid, launch = host.bind_cp(base, original_case, kernel, 'tle')
    # Inspect the archived closure; do not call the kernel while binding the
    # full caller or substitute inferred strides/grid/compile-time arguments.
    closure = inspect.getclosurevars(invoke).nonlocals
    params = closure['params']
    names = tuple(kernel.arg_names)
    if len(names) != len(params) or tuple(closure['grid']) != tuple(grid) or closure['launch'] != launch:
        raise ValueError('Original host call cannot be reproduced exactly')
    values = dict(zip(names, params))
    return dict(base=base, values=values, grid=tuple(grid), launch=dict(launch),
                check=check, reset=reset, payload=values['k_fp8_ptr'], scales=values['k_scale_ptr'])


def calls(data, case):
    return [dict(id='call0', values=data['values'], grid=data['grid'], launch=data['launch'])]


def fixed_effects(data, case):
    return [dict(id='initialize-gather-outputs',
                 semantic='original host fills payload with 123 and scales with -123 before its one kernel call',
                 writes=(data['payload'], data['scales']))]


def readonly(data, case):
    return dict(packed_cache=data['base']['full'], block_table=data['base']['table'],
                cumulative_lengths=data['base']['cu'])


def intermediates(data, case):
    return dict(payload=data['payload'], scales=data['scales'])


def compare_intermediates(actual, original):
    import torch
    if set(actual) != set(original):
        raise ValueError('Complete gather output set changed')
    for name in actual:
        torch.testing.assert_close(actual[name], original[name], atol=0, rtol=0)


def check(data, case):
    return data['check']()
