"""Typed identities for complete production kernel assignments."""
from .contracts import KernelPlan, PortChoice, Topology
from .configurations import configuration_key


def _typed_plan(compiler, spec):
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
    views = ()
    if 'dot_supply' in spec:
        route = spec['dot_supply']
        views = (('dot-supply', route['mode']), *sorted(route['descriptors'].items()))
    return KernelPlan(compiler.source_identity, compiler.catalog['module_fingerprint'],
                      Topology(compiler.options.num_warps), choices, tuple(x.op_id for x in choices),
                      tuple(sorted(spec['block_arguments'].items())),
                      view_choices=views, compilation_identity=compiler.compilation_identity)
