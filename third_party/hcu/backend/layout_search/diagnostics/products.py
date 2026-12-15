"""Offline comparison of historical composition policies and budgeted samples."""
from ..candidate_intents import OperatorContract, VariantKey, adapt_legacy_variant
from ..contracts import ContractError


def _operator_call_policy(calls, roles):
    matrix_operator = any('matrix-instruction' in kinds for kinds in (roles or {}).values())
    matrix_calls = {call for call in calls if
                    {'matrix-instruction', 'coupled-compute'} & set((roles or {}).get(call, ()))}
    active = set(matrix_calls) if matrix_operator else set(calls)
    return OperatorContract(matrix_operator, tuple(call for call in calls if call in active),
                            tuple(call for call in calls if call in matrix_calls),
                            tuple(call for call in calls if call not in active))


def _storage_components(graph, check_budget):
    """Map each occurrence to the index of its component's first occurrence."""
    calls = graph.calls
    if any(not hasattr(call, 'buffers') for call in calls):
        # A legacy occurrence without buffer metadata can alias every other
        # occurrence, including those that explicitly pass no buffers.
        return {call.id: 0 for call in calls}

    storage = {tensor.name: tensor.storage for tensor in getattr(graph, 'tensors', ())}
    parent = list(range(len(calls)))
    sizes = [1] * len(calls)
    first_user = {}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for index, call in enumerate(calls):
        check_budget()
        for backing in dict.fromkeys(storage.get(name, name) for name in call.buffers):
            first = first_user.setdefault(backing, index)
            if first == index:
                continue
            left, right = find(first), find(index)
            if left != right:
                if sizes[left] < sizes[right]:
                    left, right = right, left
                parent[right] = left
                sizes[left] += sizes[right]

    first_member = {}
    return {call.id: first_member.setdefault(find(index), index) for index, call in enumerate(calls)}


def complete_operator_products(graph, domains, roles=None, *, proposal_key=None, proposal_keys=None,
                               topology_key=None, occurrences=None, eligible=None, composition_audit=None,
                               semantic_keys=None, budget=0, feature_of=None, composition_stats=None,
                               check_budget=lambda: None, exploration_only=False, source_witnesses=None):
    """Compose semantic source families before constructing complete assignments.

    Local choices, closed compute/reduction cohorts and real width boundaries
    keep their existing contracts. Families carry sparse pins or indexable
    factor domains; a budget chooses representative indices before any complete
    assignment is allocated. Existing non-exploration coverage is protected.
    Native acceptance and raw occurrence slots remain separate from this policy.
    """
    if type(budget) is not int or budget < 0:
        raise ContractError('Operator budget must be a non-negative integer')
    calls = tuple(call.id for call in graph.calls)
    if set(domains) != set(calls): raise ContractError('Incomplete operator candidate domains')
    values = {}; cached_sources = {}
    for call in calls:
        check_budget()
        source = (occurrences or {}).get(call, call)
        if source not in cached_sources:
            cached_sources[source] = tuple(domains[call])
        values[call] = cached_sources[source]
        if not values[call]: return
    baseline = {call: values[call][0] for call in calls}
    _, active, matrix_calls = _operator_call_policy(calls, roles)
    eligible = eligible or (lambda plan: True)
    if not all(eligible(plan) for plan in baseline.values()): return
    components = _storage_components(graph, check_budget)

    recipes = {}; recipe_counts = {}; width_boundaries = {}; semantic_groups = {}
    for call, variants in values.items():
        if call not in active: continue
        for plan in variants[1:]:
            check_budget()
            keys = semantic_keys(plan) if semantic_keys else proposal_keys(plan) if proposal_keys else (
                [proposal_key(plan)] if proposal_key else [getattr(plan, 'recipe', None)])
            for recipe in sorted(set(key for key in keys if key is not None), key=repr):
                topology = topology_key(plan) if topology_key else None
                key = recipe, topology
                if semantic_keys is not None:
                    semantic_groups.setdefault(key, {}).setdefault(call, {})[plan.id] = plan
                    continue
                counts = recipe_counts.setdefault(call, {})
                index = counts.get(key, 0); counts[key] = index + 1
                # Rejected slots still advance the raw occurrence index.
                if not eligible(plan): continue
                recipes.setdefault((key, index), {})[call] = plan
                if topology_key and isinstance(recipe, str):
                    variant = adapt_legacy_variant(recipe)
                    boundary = variant.without_accumulator_width()
                    if boundary != variant:
                        width_boundaries.setdefault((boundary, index), {}).setdefault(call, []).append(
                            (topology, plan, variant))
    if semantic_keys is not None:
        for key, members in semantic_groups.items():
            check_budget()
            selected = {}
            for call, plans in members.items():
                if len(plans) != 1:
                    if composition_audit is not None:
                        composition_audit(dict(reason='ambiguous-semantic-variant', call=call,
                            variant=repr(key), occurrences=list(plans), failure='retain-local'))
                    continue
                plan = next(iter(plans.values()))
                if eligible(plan):
                    selected[call] = plan
                    variant, topology = key
                    if isinstance(variant, VariantKey):
                        boundary = variant.without_accumulator_width()
                        if boundary != variant:
                            width_boundaries.setdefault(boundary, {}).setdefault(call, []).append((topology, plan, variant))
            recipes[key] = selected

    def features(pins):
        return tuple(sorted({feature_of(plan) for _, plan in pins})) if feature_of else ()

    def exploration(cls):
        return any(str(feature).startswith('exploration') for feature in cls)

    # Only sparse source pins are stored for the linear-size cohort domain.
    # Width products below store their factors and an indexed accessor.
    families = []
    cohort_buckets = {}
    extensions = {}
    seen_cohorts = set()
    def record_extension(pins, cls):
        if budget and exploration(cls): return
        for call, plan in pins:
            extensions.setdefault((call, plan.id), pins)

    for role in ('coupled-compute', 'reduction-input'):
        for recipe in recipes.values():
            check_budget()
            cohorts = {}
            for call, plan in recipe.items():
                if role in (roles or {}).get(call, ()):
                    cohorts.setdefault(components[call], {})[call] = plan
            for cohort in cohorts.values():
                if len(cohort) < 2: continue
                pins = tuple((call, cohort[call]) for call in calls
                             if call in cohort and cohort[call].id != baseline[call].id)
                key = tuple((call, plan.id) for call, plan in pins)
                if len(pins) < 2 or key in seen_cohorts: continue
                seen_cohorts.add(key)
                cls = features(pins)
                cohort_buckets.setdefault((role, tuple(call for call, _ in pins), cls), []).append(pins)
                record_extension(pins, cls)
    for key, rows in cohort_buckets.items():
        families.append((key[-1], len(rows), rows.__getitem__))

    # A boundary pair must differ in accumulator width and hold at least one
    # original topology fixed. Group by those semantic facts first: no scan of
    # a layout Cartesian product is needed to count or sample the valid pairs.
    for boundary in width_boundaries.values():
        members = tuple(boundary)
        for i, left in enumerate(members):
            for right in members[i + 1:]:
                check_budget()
                if components[left] != components[right] or left in matrix_calls or right in matrix_calls:
                    continue
                if any('reduction-input' not in (roles or {}).get(call, ()) for call in (left, right)):
                    continue
                def width_groups(call):
                    groups = {}
                    for wave, plan, variant in boundary[call]:
                        cls = feature_of(plan) if feature_of else ''
                        groups.setdefault((wave == topology_key(baseline[call]), cls), {})[(plan.id, variant)] = (plan, variant)
                    return {key: tuple(plans.values()) for key, plans in groups.items()}
                a_groups, b_groups = width_groups(left), width_groups(right)
                for (a_fixed, a_class), a_values in a_groups.items():
                    for (b_fixed, b_class), b_values in b_groups.items():
                        if not (a_fixed or b_fixed): continue
                        cls = tuple(sorted({a_class, b_class})) if feature_of else ()
                        # Equal-width blocks are skipped arithmetically.
                        # Prefix sizes locate the left row without enumerating
                        # all of its right-hand partners.
                        right_by_width = {}
                        for plan, variant in b_values:
                            right_by_width.setdefault(variant, []).append(plan)
                        right_values = []; intervals = {}
                        for variant, plans in right_by_width.items():
                            start = len(right_values); right_values.extend(plans)
                            intervals[variant] = (start, len(right_values))
                        prefix = [0]
                        for _, variant in a_values:
                            start, stop = intervals.get(variant, (0, 0))
                            prefix.append(prefix[-1] + len(right_values) - (stop - start))
                        if not prefix[-1]: continue
                        def pair(index, a_values=a_values, right_values=right_values,
                                 intervals=intervals, prefix=prefix, left=left, right=right):
                            from bisect import bisect_right
                            row = bisect_right(prefix, index) - 1
                            plan, variant = a_values[row]
                            offset = index - prefix[row]
                            start, stop = intervals.get(variant, (len(right_values), len(right_values)))
                            if offset >= start: offset += stop - start
                            return ((left, plan), (right, right_values[offset]))
                        families.append((cls, prefix[-1], pair))
                        if not budget or not exploration(cls):
                            for row in range(len(a_values)):
                                if prefix[row] < prefix[row + 1]:
                                    record_extension(pair(prefix[row]), cls)
                            # Reverse lookup also needs only one valid left
                            # width per right source, not every pair.
                            left_by_width = {}
                            for plan, variant in a_values:
                                left_by_width.setdefault(variant, plan)
                            first_widths = tuple(left_by_width)[:2]
                            for plan, variant in b_values:
                                other = next((width for width in first_widths if width != variant), None)
                                if other is not None:
                                    record_extension(((left, left_by_width[other]), (right, plan)), cls)

    if source_witnesses is not None:
        # Materialize only one existing legal extension per required source.
        # In particular, do not enumerate all implicit width-pair assignments
        # merely to retain a small endpoint cover afterwards.
        required = set(source_witnesses)
        covered = set()
        for call in calls:
            if call not in active: continue
            for plan in values[call][1:]:
                check_budget()
                if plan.id not in required or plan.id in covered or not eligible(plan): continue
                pins = extensions.get((call, plan.id), ((call, plan),))
                covered.update(member.id for _, member in pins if member.id in required)
                yield dict(baseline, **dict(pins))
                if required <= covered:
                    return
        return

    singleton_buckets = {}
    for call in calls:
        if call not in active: continue
        seen = set()
        for plan in values[call][1:]:
            check_budget()
            if not eligible(plan) or plan.id == baseline[call].id or plan.id in seen: continue
            seen.add(plan.id)
            extension = extensions.get((call, plan.id))
            if extension is not None:
                if composition_audit is not None:
                    retained = dict(baseline, **dict(extension))
                    composition_audit(dict(reason='closed-cohort-extends-source-assignment',
                        omitted=[[name, plan.id if name == call else baseline[name].id] for name in calls],
                        retained=[[name, retained[name].id] for name in calls]))
                continue
            pins = ((call, plan),)
            singleton_buckets.setdefault((call, features(pins)), []).append(pins)
    for key, rows in singleton_buckets.items():
        families.append((key[-1], len(rows), rows.__getitem__))

    if exploration_only:
        families = [family for family in families if exploration(family[0])]
    sizes = {index: count for index, (_, count, _) in enumerate(families)}
    if budget:
        from .index_sampling import budgeted_choice_indices
        selected, stats = budgeted_choice_indices(sizes, budget=max(0, budget - 1),
            protected=[index for index, (cls, _, _) in enumerate(families) if not exploration(cls)])
    else:
        selected = {index: range(count) for index, count in sizes.items()}
        total = sum(sizes.values())
        stats = {'stream': total, 'kept': total, 'truncated': False, 'events': []}
    stats['stream'] += 1; stats['kept'] += 1
    for event in stats['events']:
        event['budget'] = budget
        for field in ('stream', 'kept', 'legacy_proposals'):
            if field in event: event[field] += 1  # Include the protected baseline.
    stats['family_classes'] = {str(index): list(cls) for index, (cls, _, _) in enumerate(families)}
    if composition_stats is not None: composition_stats.update(stats)
    seen = {()}
    yield dict(baseline)
    for index, (_, _, choice) in enumerate(families):
        for position in selected[index]:
            check_budget()
            pins = choice(position)
            key = tuple(sorted((call, plan.id) for call, plan in pins))
            if key in seen: continue
            seen.add(key)
            yield dict(baseline, **dict(pins))
