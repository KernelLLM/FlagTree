"""Operator composition over verified kernel plans and proven memory edges."""
from collections import defaultdict

from .heuristics import global_memory, role_ports
from .layout_encodings import parse_blocked


def access_ports(catalog):
    for op in catalog['operations']:
        argument = op.get('memory_access', {}).get('argument_index')
        if type(argument) is not int or not global_memory(op):
            continue
        for role in ('store-value', 'load-value'):
            for key, port in role_ports(op, role):
                yield argument, role, key, port


def changed_interfaces(catalog, spec, baseline, physical, *, retargeted=False):
    """Storage byte format is unchanged. Record changed register owners at its endpoints."""
    assigned = {op['id']: op for op in spec['operations']}
    original = {op['id']: op for op in baseline['operations']}
    changes = {}
    addresses = {op['id']: op.get('memory_access', {}) for op in catalog['operations']}
    for argument, role, (operation, side, index), port in access_ports(catalog):
        field = 'operands' if side == 'operand' else 'results'
        layout = assigned[operation][field][index]
        previous = original[operation][field][index]
        physical_key = physical.port_key(port, layout)
        if not retargeted and physical_key == physical.port_key(port, previous):
            continue
        blocked = parse_blocked(layout)
        signature = (port.get('element_type'), tuple(port['shape']),
                     blocked.order if blocked else (), blocked.size_per_thread if blocked else ())
        signatures = changes.setdefault((argument, role), set())
        signatures.add(signature)
        # Keep the existing coarse interface template and add a separate
        # ordered match for endpoints with native evidence of lane ownership.
        if physical_key[0] == 'physical':
            facts = addresses[operation]
            address = tuple(tuple(facts.get(key, ())) for key in ('varying_axes', 'contiguity', 'mask_run'))
            signatures.add((*signature, physical_key, address))
    return changes


def _bound_accesses(call, tensors, catalog):
    arguments = {arg.index: tensors[arg.tensor] for arg in call.arguments if arg.tensor is not None}
    reads, writes = {}, {}
    unknown_write = False
    by_argument = {key[0]: argument for argument, _, key, _ in access_ports(catalog)}
    for op in catalog['operations']:
        roles = op.get('semantic_roles', {})
        write = bool(roles.get('store-value') or op['kind'] == 'hard-atomic')
        if 'shared-destination' in roles or any(p.get('pointer_address_space') == 3 for p in op['operands']):
            continue
        op_id = op['id']
        index = by_argument.get(op_id)
        if index in arguments:
            (writes if write else reads).setdefault(_view(arguments[index]), set()).add(index)
        elif write or op['name'] in ('tt.call', 'func.call', 'tt.elementwise_inline_asm'):
            unknown_write = True
    if unknown_write:
        # An unbound write can reach any tensor passed to this occurrence.
        # Keep its clobber even when a known store targets the same view.
        for buffer in call.buffers:
            writes[_view(tensors[buffer])] = set()
    return reads, writes


def _view(tensor):
    return tensor.storage, tensor.offset, tensor.shape, tensor.strides, tensor.dtype, tensor.address_space


def storage_dependencies(graph, catalogs, check_budget):
    """Yield ordered writer/reader edges with an exact view and no intervening write."""
    tensors = {tensor.name: tensor for tensor in graph.tensors}
    calls = {call.id: call for call in graph.calls}
    effects = {effect.id: effect for effect in graph.fixed_effects}
    latest = {}
    for occurrence in graph.schedule:
        check_budget()
        if occurrence in effects:
            for name in effects[occurrence].writes:
                latest.pop(tensors[name].storage, None)
            continue
        call = calls[occurrence]
        catalog = catalogs.get(occurrence)
        if catalog is None:
            for name in call.buffers:
                latest.pop(tensors[name].storage, None)
            continue
        reads, writes = _bound_accesses(call, tensors, catalog)
        for view, indexes in reads.items():
            if view[0] not in latest:
                continue
            producer, views = latest[view[0]]
            if calls[producer].stream == call.stream and views.get(view):
                yield producer, occurrence, tuple(sorted(views[view])), tuple(sorted(indexes))
        by_storage = defaultdict(dict)
        for view, indexes in writes.items():
            by_storage[view[0]][view] = indexes
        for storage, views in by_storage.items():
            latest[storage] = occurrence, views


def assignments_stream(graph, domains, catalogs, source_ids, changes, intents, canonical_ids, check_budget):
    """Yield sparse ordered substitutions. Rejected slots never move a later peer forward."""
    from .candidate_intents import TemplateKind
    calls = {call.id: call for call in graph.calls}
    tensors = {t.name: t for t in graph.tensors}
    repeats = defaultdict(list)
    valid = {}
    yield ()
    for name in graph.schedule:
        if name not in calls:
            continue
        call = calls[name]
        bindings = tuple((a.index, _view(tensors[a.tensor])) for a in call.arguments if a.tensor is not None)
        repeats[source_ids[name], call.stream, bindings, tuple(map(_view, (tensors[b] for b in call.buffers)))].append(name)
        valid[name] = []
        for plan in domains[name][1:]:
            check_budget()
            if canonical_ids.get(plan.id) is not None:
                valid[name].append(plan)
                yield ((name, plan),)
    if len(calls) <= 1:
        return
    for occurrences in repeats.values():
        if len(occurrences) > 1:
            for plan in valid[occurrences[0]]:
                yield tuple((name, plan) for name in occurrences)

    stages = {}
    widths = {}
    for name, rows in domains.items():
        stages[name] = defaultdict(list)
        widths[name] = defaultdict(list)
        for plan in rows[1:]:
            check_budget()
            for key in sorted({x.variant for x in intents.get(plan.id, ())}, key=repr):
                if key.kind not in (TemplateKind.COLLECTIVE, TemplateKind.MATRIX):
                    continue
                wave = plan.topology.num_warps
                stages[name][key, wave].append(plan)
                width = key.without_accumulator_width()
                if width != key and key.kind == TemplateKind.COLLECTIVE:
                    widths[name][width].append((key, plan))
    cohorts = defaultdict(list)
    for producer, consumer, writes, reads in storage_dependencies(graph, catalogs, check_budget):
        by_signature = {}
        for plan in valid[consumer]:
            check_budget()
            for arg in reads:
                for signature in sorted(changes.get(plan.id, {}).get((arg, 'load-value'), ())):
                    by_signature.setdefault(signature, plan)
        matched = set()
        for plan in valid[producer]:
            check_budget()
            signatures = {signature for arg in writes
                          for signature in changes.get(plan.id, {}).get((arg, 'store-value'), ())}
            for signature in sorted(signatures.intersection(by_signature) - matched):
                matched.add(signature)
                yield ((producer, plan), (consumer, by_signature[signature]))

        for key, left in stages[producer].items():
            for slot, (a, b) in enumerate(zip(left, stages[consumer].get(key, ()))):
                if canonical_ids.get(a.id) is not None and canonical_ids.get(b.id) is not None:
                    pins = ((producer, a), (consumer, b))
                    yield pins
                    cohorts[key, slot].append(pins)
        for boundary, rows in widths[producer].items():
            for left_key, a in rows:
                if canonical_ids.get(a.id) is None:
                    continue
                for right_key, b in widths[consumer].get(boundary, ()):
                    check_budget()
                    if (left_key != right_key and canonical_ids.get(b.id) is not None and
                            (a.topology == domains[producer][0].topology or b.topology == domains[consumer][0].topology)):
                        yield ((producer, a), (consumer, b))
    # Extend pair templates along connected stages only.
    for edges in cohorts.values():
        groups = {}
        for edge in edges:
            merged = dict(edge)
            for name, _ in edge:
                merged.update(groups.get(name, {}))
            for name in merged:
                groups[name] = merged
        for group in {id(g): g for g in groups.values()}.values():
            if len(group) > 2:
                yield tuple((n, group[n]) for n in graph.schedule if n in group)
