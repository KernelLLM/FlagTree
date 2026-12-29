"""Strict metadata-only serialization for explicit compiler/AOT graph inputs."""
from .contracts import (ArgumentBinding, ContractError, ControlBinding, ControlOrigin,
                        FixedEffect, KernelCall, OperatorGraph, Target, TensorSpec)


def operator_graph_from_dict(data):
    allowed = {'entry_identity', 'calls', 'fixed_effects', 'schedule', 'tensors', 'controls', 'target'}
    if set(data) - allowed: raise ContractError('Unknown operator-graph input fields')
    tensors = []
    for record in data['tensors']:
        tensor = dict(record); tensor['shape'] = tuple(tensor['shape']); tensor['strides'] = tuple(tensor['strides'])
        tensors.append(TensorSpec(**tensor))
    controls = []
    for record in data.get('controls', ()):
        control = dict(record); control['origin'] = ControlOrigin(control['origin'])
        controls.append(ControlBinding(**control))
    calls = []
    for record in data['calls']:
        call = dict(record); call['grid'] = tuple(call['grid']); call['buffers'] = tuple(call['buffers'])
        call['arguments'] = tuple(ArgumentBinding(**argument) for argument in call.get('arguments', ()))
        calls.append(KernelCall(**call))
    effects = []
    for record in data.get('fixed_effects', ()):
        effect = dict(record); effect['reads'] = tuple(effect['reads']); effect['writes'] = tuple(effect['writes'])
        effects.append(FixedEffect(**effect))
    return OperatorGraph(data['entry_identity'], tuple(calls), tuple(effects), tuple(data['schedule']),
                         tuple(tensors), tuple(controls), Target(**data.get('target', {})))


def kernel_plan_from_dict(data, *, choice_cache=None):
    from .contracts import KernelPlan, PortChoice, Topology
    record = dict(data)
    topology = dict(record['topology'])
    topology['target'] = Target(**topology.get('target', {}))
    record['topology'] = Topology(**topology)
    cache = None
    if choice_cache is not None:
        namespace = record['specialization'], record['catalog_id'], record.get('compilation_identity', '')
        cache = choice_cache.setdefault(namespace, {})
    choices = []
    for op in record['choices']:
        key = op['op_id'], tuple(op['operands']), tuple(op['results'])
        choice = cache.get(key) if cache is not None else None
        if choice is None:
            choice = PortChoice(*key)
            if cache is not None:
                cache[key] = choice
        choices.append(choice)
    record['choices'] = tuple(choices)
    record['required_op_ids'] = tuple(record['required_op_ids'])
    for name in ('block_argument_encodings', 'view_choices'):
        record[name] = tuple(tuple(pair) for pair in record.get(name, ()))
    return KernelPlan(**record)
def restore_canonical(value):
    """Restore the typed JSON form used by compiler verification receipts."""
    if not isinstance(value,dict):return value
    if 'mapping' in value:return {k:restore_canonical(v) for k,v in value['mapping'].items()}
    if 'tuple' in value:return tuple(restore_canonical(v) for v in value['tuple'])
    if 'list' in value:return [restore_canonical(v) for v in value['list']]
    if 'float' in value:return float.fromhex(value['float'])
    raise ValueError('Unsupported typed verification value')
