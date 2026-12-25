"""Lossless storage for complete plans with repeated encoding strings.

The index is local to one self-contained record. It compresses representation,
never the set of plans, operation ports, resource bits, or recipe aliases.
"""
from dataclasses import asdict, fields

from .contracts import ContractError
from .configurations import configuration_key


_SCHEMA = 'hcu-indexed-candidate-record.v1'


class MaterializationEncoder:
    """An exact wire dictionary owned by one immutable compiler snapshot.

    Replay records contain their own dictionary. Live requests send changed
    rows and reuse IDs registered with their native session before a rewrite.
    A rejected rewrite cannot invalidate an ID.
    """
    def __init__(self, baseline=None, *, session=None, layout_links=()):
        self.session = session
        self.baseline = baseline
        self.natural = {op['id']: op for op in baseline['operations']} if baseline else {}
        # The resident parser may rebuild a printed MMA/Slice spelling as a
        # different MLIR attribute from the implicit snapshot value. Mixing
        # both representations across a loop can invalidate unchanged siblings
        # or insert spurious converts on their producers. Replay a linked
        # snapshot consistently, still using compact resident encoding IDs.
        self.linked_snapshot = bool(layout_links)
        self.encodings = []
        self.indices = {None: 0}
        self.configurations = {}

    def intern(self, spellings):
        missing = list(dict.fromkeys(e for e in spellings if e not in self.indices))
        if missing:
            self.indices.update(zip(missing, self.session.intern(missing)))

    def index(self, encoding):
        found = self.indices.get(encoding)
        if found is None:
            if type(encoding) is not str or not encoding:
                raise ContractError('Invalid materialization encoding')
            self.encodings.append(encoding)
            found = self.indices[encoding] = len(self.encodings)
        return found

    def encode(self, specification):
        assignments = []
        operations = specification['operations']
        arguments = specification['block_arguments']
        if self.baseline is not None:
            # A missing assignment in a full plan must never become an implicit default.
            if (len(operations) != len(self.natural) or {op['id'] for op in operations} != self.natural.keys()
                    or arguments.keys() != self.baseline['block_arguments'].keys()):
                raise ContractError('Incomplete materialization input')
            if not self.linked_snapshot:
                operations = (op for op in operations if op != self.natural[op['id']])
                arguments = {key: value for key, value in arguments.items()
                             if value != self.baseline['block_arguments'][key]}
        if self.session:
            operations = list(operations)
            self.intern(e for op in operations for side in ('operands', 'results') for e in op[side])
            self.intern(arguments.values())
        for op in operations:
            if set(op) != {'id', 'operands', 'results'}:
                return specification  # Preserve unknown extensions verbatim.
            key = configuration_key(op)
            if key is None:
                key = op['id'], tuple(op['operands']), tuple(op['results'])
            row = self.configurations.get(key)
            if row is None:
                row = [op['id'], [self.index(e) for e in op['operands']],
                       [self.index(e) for e in op['results']]]
                self.configurations[key] = row
            assignments.append(row)
        arguments = {name: self.index(e) for name, e in arguments.items()}
        if self.session:
            return dict(specification, schema='hcu-kernel-materialization.resident.v1', session=self.session.token,
                        operations=assignments, block_arguments=arguments)
        schema = 'hcu-kernel-materialization.delta.v1' if self.baseline else 'hcu-kernel-materialization.indexed.v1'
        return dict(specification, schema=schema,
                    encodings=list(self.encodings), operations=assignments,
                    block_arguments=arguments)


def verification_delta(baseline, specification):
    """Portable edits for a worker that may have evicted its native session."""
    if any(specification.get(key) != baseline[key] for key in ('schema', 'num_warps', 'module_fingerprint')):
        raise ContractError('Verification delta belongs to another snapshot')
    original, changed = baseline['operations'], specification['operations']
    if (len(original) != len(changed) or
            specification['block_arguments'].keys() != baseline['block_arguments'].keys()):
        raise ContractError('Incomplete verification delta input')
    edits = []
    for before, after in zip(original, changed):
        if before == after:
            continue
        if before['id'] != after['id'] or set(before) != set(after):
            raise ContractError('Verification delta changes operation identity')
        for side in ('operands', 'results'):
            if len(before[side]) != len(after[side]):
                raise ContractError('Verification delta changes port count')
            edits.extend([before['id'], side, i, value] for i, value in enumerate(after[side])
                         if before[side][i] != value)
    return {'schema': 'hcu-verification-delta.v1', 'num_warps': baseline['num_warps'],
            'module_fingerprint': baseline['module_fingerprint'], 'ports': edits,
            'arguments': {key: value for key, value in specification['block_arguments'].items()
                          if baseline['block_arguments'][key] != value}}


def expand_verification_delta(baseline, assignments, delta):
    if (delta.get('schema') != 'hcu-verification-delta.v1' or
            delta.get('module_fingerprint') != baseline['module_fingerprint'] or
            delta.get('num_warps') != baseline['num_warps']):
        raise ContractError('Stale verification delta')
    changes, touched = {}, set()
    for op, side, index, value in delta['ports']:
        key = op, side, index
        if (op not in assignments or side not in ('operands', 'results') or type(index) != int or
                not 0 <= index < len(assignments[op][side]) or key in touched):
            raise ContractError('Invalid or repeated verification port')
        touched.add(key)
        if op not in changes:
            natural = assignments[op]
            changes[op] = dict(id=op, operands=list(natural['operands']), results=list(natural['results']))
        changes[op][side][index] = value
    arguments = delta['arguments']
    if not arguments.keys() <= baseline['block_arguments'].keys():
        raise ContractError('Unknown verification block argument')
    return dict(baseline, operations=[changes.get(op['id'], op) for op in baseline['operations']],
                block_arguments={**baseline['block_arguments'], **arguments})


def pack_candidate_record(plan, specification, **metadata):
    operations = specification['operations']
    if any(set(op) != {'id', 'operands', 'results'} for op in operations):
        # Preserve extensions which the indexed format does not describe.
        return dict(metadata, plan=asdict(plan), specification=specification)
    if len(operations) != len(plan.choices) or any(
            op['id'] != choice.op_id or tuple(op['operands']) != choice.operands or
            tuple(op['results']) != choice.results
            for op, choice in zip(operations, plan.choices)):
        raise ContractError('Candidate plan and materialization assignments differ')
    if tuple(sorted(specification['block_arguments'].items())) != plan.block_argument_encodings:
        raise ContractError('Candidate plan and materialization block arguments differ')
    encodings = sorted({encoding for choice in plan.choices
                        for encoding in (*choice.operands, *choice.results) if encoding is not None} |
                       {encoding for _, encoding in plan.block_argument_encodings})
    indices = {encoding: i + 1 for i, encoding in enumerate(encodings)}
    indices[None] = 0
    header = {field.name: getattr(plan, field.name) for field in fields(plan)
              if field.name not in {'choices', 'block_argument_encodings', 'required_op_ids'}}
    header['topology'] = asdict(plan.topology)
    ordered_ids = tuple(choice.op_id for choice in plan.choices)
    if plan.required_op_ids != ordered_ids:
        header['required_op_ids'] = plan.required_op_ids
    return dict(metadata, schema=_SCHEMA, encodings=encodings, plan=header,
                specification={key: value for key, value in specification.items()
                               if key not in {'operations', 'block_arguments'}},
                assignments=[[choice.op_id, [indices[e] for e in choice.operands],
                              [indices[e] for e in choice.results]] for choice in plan.choices],
                arguments=[[name, indices[encoding]] for name, encoding in plan.block_argument_encodings])


def unpack_candidate_record(record):
    """Read indexed records and unchanged legacy complete-plan records."""
    if 'schema' not in record:
        return record
    if record['schema'] != _SCHEMA:
        raise ContractError('Unknown candidate record schema')
    encodings = record['encodings']
    if not isinstance(encodings, list) or any(type(e) is not str or not e for e in encodings) or \
            len(set(encodings)) != len(encodings):
        raise ContractError('Invalid candidate encoding dictionary')
    table = [None, *encodings]

    def encoding(index):
        if type(index) is not int or not 0 <= index < len(table):
            raise ContractError('Invalid candidate encoding index')
        return table[index]

    operations = []
    choices = []
    for row in record['assignments']:
        if not isinstance(row, (list, tuple)) or len(row) != 3:
            raise ContractError('Invalid indexed operation assignment')
        name, operands, results = row
        operands = [encoding(i) for i in operands]
        results = [encoding(i) for i in results]
        operations.append(dict(id=name, operands=operands, results=results))
        choices.append(dict(op_id=name, operands=operands, results=results))
    arguments = [(name, encoding(index)) for name, index in record['arguments']]
    if any(value is None for _, value in arguments) or len(dict(arguments)) != len(arguments):
        raise ContractError('Invalid indexed block-argument assignment')
    plan = dict(record['plan'], choices=choices, block_argument_encodings=arguments)
    plan.setdefault('required_op_ids', [op['id'] for op in operations])
    spec = dict(record['specification'], operations=operations, block_arguments=dict(arguments))
    metadata = {key: value for key, value in record.items()
                if key not in {'schema', 'encodings', 'assignments', 'arguments', 'plan', 'specification'}}
    return dict(metadata, plan=plan, specification=spec)
