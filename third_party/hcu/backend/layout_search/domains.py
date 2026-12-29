"""Typed identities for complete production kernel assignments."""
from .contracts import KernelPlan, PortChoice, Topology
from .configurations import configuration_key


def _typed_plan(compiler, spec, *, snapshot=None):
    # An immutable port assignment can be reused across complete plans. This
    # cache belongs to one immutable compiler snapshot, never to a source name
    # or to another discovery epoch.
    cache = getattr(compiler, '_typed_choice_cache', None)
    if cache is None:
        compiler._typed_choice_cache = cache = {}
    choices = []
    for op in spec['operations']:
        key = configuration_key(op)
        if key is None:
            key = op['id'], tuple(op['operands']), tuple(op['results'])
        choice = cache.get(key)
        if choice is None:
            cache[key] = choice = PortChoice(*key)
        choices.append(choice)
    choices = tuple(choices)
    catalog = snapshot.catalog if snapshot is not None else compiler.catalog
    return KernelPlan(compiler.source_identity, catalog['module_fingerprint'],
                      Topology(compiler.options.num_warps), choices, tuple(x.op_id for x in choices),
                      tuple(sorted(spec['block_arguments'].items())),
                      compilation_identity=compiler.interface_identity if snapshot is not None else compiler.compilation_identity)
