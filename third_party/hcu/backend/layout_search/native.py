"""Complete materialization contracts for the HCU-native planning boundary.

The structural catalog is not a proof of candidate legality and is not a solved
kernel plan. These helpers validate representation/coverage; the native verifier
and subsequent lowering must independently accept the private result.
"""
from __future__ import annotations
from .contracts import ContractError, UnsupportedScope


def baseline_materialization(catalog: dict) -> dict:
    if catalog.get('schema') != 'hcu-layout-catalog.v1':
        raise ContractError('Unsupported native layout catalog')
    if catalog.get('target') != 'hip:gfx936' or catalog.get('wave_size') != 64:
        raise UnsupportedScope('Native layout catalog is not gfx936/Wave64')
    if not isinstance(catalog.get('module_fingerprint'), str) or not catalog['module_fingerprint']:
        raise ContractError('Native catalog must identify its immutable planning snapshot')
    operations = []
    block_arguments = dict(catalog.get("block_arguments", {}))
    for op in catalog.get('operations', []):
        operands, results = op.get('operands', []), op.get('results', [])
        if not any(port.get('tensor') for port in operands + results):
            continue

        def encodings(ports):
            output = []
            for port in ports:
                encoding = port.get('encoding')
                if port.get('tensor') and not encoding:
                    raise UnsupportedScope('Unencoded tensor in a GPU layout catalog')
                output.append(encoding if port.get('tensor') else None)
                value_id = port.get('value_id', '')
                if port.get('tensor') and '.region' in value_id and '.arg' in value_id:
                    previous = block_arguments.setdefault(value_id, encoding)
                    if previous != encoding:
                        raise ContractError('Conflicting block-argument identities')
            return output

        operations.append({'id': op['id'], 'operands': encodings(operands), 'results': encodings(results)})
    if len({op['id'] for op in operations}) != len(operations):
        raise ContractError('Duplicate native operation identity')
    return {'schema': 'hcu-kernel-materialization.v1', 'num_warps': catalog['num_warps'],
            'module_fingerprint': catalog['module_fingerprint'],
            'operations': operations, 'block_arguments': block_arguments}


def memory_anchor_materialization(catalog: dict, op_id: str, encoding: str) -> dict:
    """An explicit local memory edit embedded in a *complete* baseline plan.

    Whole-kernel propagation/solving is a separate layer. This helper never
    pretends that the one-site edit is the final optimal or reference plan.
    """
    if not isinstance(encoding, str) or not encoding:
        raise ContractError('An explicit distributed encoding is required')
    origin = next((op for op in catalog['operations'] if op['id'] == op_id), None)
    if origin is None or origin['kind'] != 'soft-memory':
        raise ContractError('Expected a soft memory anchor')
    plan = baseline_materialization(catalog)
    assignment = next(op for op in plan['operations'] if op['id'] == op_id)
    tensor_ports = [p for p in origin['operands'] + origin['results'] if p.get('tensor')]
    if not tensor_ports or len({len(p['shape']) for p in tensor_ports}) != 1:
        raise UnsupportedScope('This memory op needs a coupled nonuniform port configuration')
    for role in ('operands', 'results'):
        for i, port in enumerate(origin[role]):
            if port.get('tensor'):
                assignment[role][i] = encoding
    return plan


def scalar_reduction_materialization(catalog: dict, op_id: str, encoding: str) -> dict:
    origin = next((op for op in catalog['operations'] if op['id'] == op_id), None)
    if origin is None or origin['kind'] != 'reduction-input' or any(p.get('tensor') for p in origin['results']):
        raise ContractError('Expected an input-anchored scalar reduction')
    if not isinstance(encoding, str) or not encoding:
        raise ContractError('A reduction execution encoding is required')
    plan = baseline_materialization(catalog)
    assignment = next(op for op in plan['operations'] if op['id'] == op_id)
    for i, port in enumerate(origin['operands']):
        if port.get('tensor'):
            assignment['operands'][i] = encoding
    return plan
