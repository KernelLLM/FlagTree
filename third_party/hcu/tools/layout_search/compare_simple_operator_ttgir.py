#!/usr/bin/env python3
"""Offline, fail-closed comparison of unambiguous rank-1 operator layouts.

This initial comparator deliberately refuses matrix/Slice/shared/collective or
ambiguous semantic-role matching. Native control-region and reduction-coupling evidence is required where applicable. Such a refusal is a verification gap, NOT a
candidate miss or a full-corpus result. Production generation never imports it.
"""
import argparse
from collections import Counter, defaultdict, deque
import json
import os
from pathlib import Path
import sys

from candidate_audit import catalog_anchors

# These pure tensor constructors have no independent memory/collective
# contract. Ownership is checked at their consuming memory/reduction ports.
# Do not generalize this exemption to arbitrary unknown tensor operations.
_TENSOR_CONSTRUCTORS = {'arith.constant', 'tt.make_range', 'tt.splat'}


class NativeSemanticContexts:
    """Stable control regions and reduction coupling, not source-name guessing."""
    def __init__(self, catalog):
        self.operations = catalog['operations']
        self.by_id = {op.get('id', '@anonymous' + str(i)): op for i, op in enumerate(self.operations)}
        self.definitions = {port['value_id']: op for op in self.operations for port in op['results'] if port.get('value_id')}
        self.arguments = {a['index']: tuple(sorted(set(a.get('source_names', ())))) for a in catalog['arguments']}
        self.uses = defaultdict(list); self.flow = defaultdict(set)
        for op in self.operations:
            for i, port in enumerate(op['operands']):
                if port.get('value_id'): self.uses[port['value_id']].append((op, i))
        self.has_control_dataflow = 'control_dataflow' in catalog
        for source, target in catalog.get('control_dataflow', ()):
            self.flow[source].add(target)
        self.ordinals = {}; counts = Counter()
        for op in self.operations:
            if op['name'] not in {'scf.for', 'scf.while', 'scf.if'}: continue
            key = op.get('parent_id'), op.get('parent_region'), op.get('parent_block'), op['name']
            self.ordinals[op['id']] = counts[key]; counts[key] += 1

    def path(self, op):
        path = []; seen = set(); child = op
        while child.get('parent_id'):
            parent_id = child['parent_id']
            if parent_id in seen: raise ValueError('Cyclic native region ancestry')
            seen.add(parent_id)
            if parent_id not in self.by_id: raise ValueError('Native region ancestry is incomplete')
            parent = self.by_id[parent_id]
            if parent['name'] in {'scf.for', 'scf.while', 'scf.if'}:
                if 'parent_region' not in child or 'parent_block' not in child or 'attributes' not in parent:
                    raise ValueError('Native control-region semantic evidence is unavailable')
                path.append([parent['name'], self.ordinals[parent_id], child['parent_region'],
                             child['parent_block'], parent['attributes']])
            child = parent
        return list(reversed(path))

    def true_mask(self, value, seen=None):
        seen = set(seen or ())
        if value in seen: return False
        seen.add(value); op = self.definitions.get(value)
        if not op: return False
        if op['name'] == 'arith.constant':
            attr = op.get('attributes', {}).get('value')
            return isinstance(attr, str) and (attr == 'true' or attr.startswith('dense<true>'))
        if op['name'] in {'ttg.convert_layout', 'tt.broadcast', 'tt.expand_dims', 'tt.splat'} and op['operands']:
            return self.true_mask(op['operands'][0].get('value_id'), seen)
        return False

    def mask(self, op):
        ports = [op['operands' if r['side'] == 'operand' else 'results'][r['index']]
                 for r in op.get('semantic_roles', {}).get('mask', ())]
        return 'unmasked' if not ports or all(self.true_mask(p.get('value_id')) for p in ports) else 'masked'

    def address_roots(self, op):
        values = set()
        roles = op.get('semantic_roles', {})
        for ref in (*roles.get('address', ()), *roles.get('offsets', ())):
            port = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
            for index in port.get('source_roots', ()):
                names = self.arguments.get(index)
                if not names: raise ValueError('Address root has no native ABI provenance')
                values.add(names)
        return sorted(values)

    def demands(self, op):
        """First semantic consumers, through real SSA and directed SCF channels.

        This distinguishes variance-tail reads from output-tail reads even when
        address, shape, mask and enclosing region coincide. Layout equality
        links must NOT be used as bidirectional value dependence.
        """
        starts = [op['operands' if r['side'] == 'operand' else 'results'][r['index']].get('value_id')
                  for r in op.get('semantic_roles', {}).get('load-value', ())]
        if not starts: return []
        if any(not value for value in starts): raise ValueError('Native SSA identity is unavailable')
        queue = deque(starts); seen = set(); demands = set()
        while queue:
            value = queue.popleft()
            if value in seen: continue
            seen.add(value); queue.extend(self.flow.get(value, ()))
            for user, index in self.uses.get(value, ()):
                if user['kind'] in {'soft-memory', 'reduction-input'}:
                    roles = sorted(role for role, refs in user.get('semantic_roles', {}).items()
                                   if any(r['side'] == 'operand' and r['index'] == index for r in refs))
                    if not roles: raise ValueError('Native memory/collective consumer role is unavailable')
                    port = user['operands'][index]
                    demands.add(json.dumps([user['kind'], roles, port.get('shape'),
                        port.get('element_type', port['type']), self.address_roots(user),
                        self.path(user), self.reduction(user)], sort_keys=True))
                elif user['name'].startswith('scf.'):
                    if not self.has_control_dataflow:
                        raise ValueError('Native directed control dataflow is unavailable')
                    # Exact per-field edges were exported by the native SCF
                    # interface. Do not connect all operands/results by rank.
                    continue
                elif user['kind'] == 'transfer':
                    queue.extend(p['value_id'] for p in user['results'] if p.get('value_id'))
                elif user['name'] == 'tt.return':
                    demands.add(json.dumps(['kernel-return', index, user['operands'][index]['type']]))
                else:
                    raise ValueError('Unsupported value-use boundary: ' + user['name'])
        return sorted(demands)

    def reduction(self, op):
        if op['kind'] != 'reduction-input': return None
        attrs = op.get('attributes')
        if attrs is None or 'axis' not in attrs:
            raise ValueError('Native reduction-axis evidence is unavailable')
        body = [item for item in self.operations if item.get('parent_id') == op['id']]
        definitions = {port['value_id']: [i, n] for i, item in enumerate(body)
                       for n, port in enumerate(item['results']) if port.get('value_id')}
        def value(port):
            name = port.get('value_id', '')
            if name in definitions: return ['result', *definitions[name]]
            prefix = op['id'] + '.region'
            if name.startswith(prefix) and '.arg' in name:
                return ['argument', name[len(op['id']):]]
            raise ValueError('Reduction combiner captures an unbound external value')
        coupling = [[item['name'], item.get('attributes', {}),
                     [[p['type'], value(p)] for p in item['operands']],
                     [p['type'] for p in item['results']]] for item in body]
        return [attrs['axis'], coupling]


def signature(catalog):
    semantic = NativeSemanticContexts(catalog)
    for op in catalog['operations']:
        if op['name'] == 'tt.elementwise_inline_asm':
            raise ValueError('Inline assembly requires physical-thread-sensitive correspondence')
        if op['kind'] == 'boundary' and any(p.get('tensor') or p.get('type', '').startswith('!ttg.memdesc')
                for p in op['operands'] + op['results']) and op['name'] not in (
                    {'scf.for','scf.if','scf.while','scf.yield','scf.condition'} | _TENSOR_CONSTRUCTORS):
            raise ValueError('Unsupported tensor-bearing boundary: ' + op['name'])
        if op['kind'] not in {'soft-memory','reduction-input'} and any(
                role in op.get('semantic_roles', {}) for role in ('load-value','store-value')):
            raise ValueError('Unsupported memory-layout anchor: ' + op['name'])
        if op['kind'] in {'coupled-compute', 'constrained-collective', 'hard-atomic'}:
            raise ValueError('Simple comparator cannot establish this coupled anchor correspondence')
        if any(k in op.get('semantic_roles', {}) for k in ('shared-source', 'shared-destination')):
            raise ValueError('Simple comparator cannot establish shared-memory correspondence')
        if op['kind'] in {'soft-memory', 'reduction-input'}:
            for port in op['operands'] + op['results']:
                if port.get('tensor') and (len(port.get('shape', [])) != 1 or
                        port.get('encoding_kind') not in {'blocked', 'linear'}):
                    raise ValueError('Simple comparator requires plain rank-1 anchor ownership')
    anchors = Counter(); skeletons = Counter()
    for op in catalog['operations']:
        if op['kind'] not in {'soft-memory', 'reduction-input'}: continue
        extra = [semantic.path(op), semantic.mask(op), semantic.reduction(op), semantic.demands(op)]
        for text, count in catalog_anchors(dict(catalog, operations=[op]), trace_roots=True).items():
            record = json.loads(text); physical = json.loads(record[0])
            anchors[json.dumps([record, extra], sort_keys=True)] += count
            skeletons[json.dumps([physical[:3], record[1:], extra], sort_keys=True)] += count
    if any(n != 1 for n in skeletons.values()):
        raise ValueError('Ambiguous repeated semantic anchor; explicit correspondence is required')
    arguments = {a['index']: tuple(sorted(set(a.get('source_names', ())))) for a in catalog['arguments']}
    scalars = Counter()
    for op in catalog['operations']:
        roles = op.get('semantic_roles', {})
        addresses = []
        for ref in (*roles.get('address', ()), *roles.get('offsets', ())):
            port = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
            addresses.extend(arguments[i] for i in port.get('source_roots', ()))
        for role in ('load-value', 'store-value'):
            for ref in roles.get(role, ()):
                port = op['operands' if ref['side'] == 'operand' else 'results'][ref['index']]
                if not port.get('tensor'):
                    scalars[json.dumps([role, port['type'], sorted(set(addresses)),
                        semantic.path(op), semantic.mask(op)], sort_keys=True)] += 1
    return {'target': catalog['target'], 'wave_size': catalog['wave_size'],
            'num_warps': catalog['num_warps'], 'anchors': sorted(anchors.items()),
            'scalar_memory_effects': sorted(scalars.items())}


def main():
    try:
        from emit_candidate_ttgir import NoModelImports
    except ImportError:
        class NoModelImports:
            def find_spec(self, fullname, path=None, target=None):
                if any(x in fullname for x in ('cost_model_ttgir','.model_adapter','.model_worker','.persistent_model')):
                    raise RuntimeError('Comparator attempted to import a model: '+fullname)
    sys.meta_path.insert(0, NoModelImports())
    os.environ['HIP_VISIBLE_DEVICES'] = ''; os.environ['ROCR_VISIBLE_DEVICES'] = ''
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--collection', required=True, type=Path)
    p.add_argument('--references', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    frozen = json.loads((a.collection / 'status.json').read_text())
    if frozen['status'] != 'complete' or not frozen.get('policy_complete', frozen['enumeration_exhausted']) or frozen['reference_labels_read']:
        raise ValueError('The reference-free complete candidate pool must already be frozen')
    from triton._C.libtriton import hcu, ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    from triton.backends.hcu.layout_search.compiler import file_sha256
    backend = HIPBackend(GPUTarget('hip', 'gfx936', 64))
    context = ir.context(); ir.load_dialects(context); backend.load_dialects(context)
    variants = json.loads((a.collection / 'variants.json').read_text())
    candidate_signatures = {}; unsupported = {}
    for variant, record in variants.items():
        if record['status'] != 'accepted': continue
        try:
            final = Path(record['final_ttgir'])
            if file_sha256(final) != record['final_ttgir_sha256']:
                raise ValueError('Candidate final TTGIR changed')
            module = ir.parse_mlir_module(str(final), context); module.context = context
            if not module.verify(): raise ValueError('Candidate final TTGIR failed verification')
            candidate_signatures[variant] = signature(json.loads(hcu.layout.analyze(module, 1)))
        except ValueError as error: unsupported[variant] = str(error)
    plans = []
    for path in sorted((a.collection / 'candidates/operator-plans').glob('*.json')):
        plans.append((path.stem, json.loads(path.read_text())['plan']['assignments']))
    # Manual evidence is opened only after freezing and inspecting the producer.
    raw = json.loads(a.references.read_text()); results = []
    for ref in raw['references']:
        expected = {}; error = None; grids = {}
        try:
            for call, identity_path in ref['calls'].items():
                identity = json.loads(Path(identity_path).read_text())
                if identity['schema'] != 'official-layout-reference-ttgir.v1' or not identity['triton'].startswith('/work/upstream/src/python/'):
                    raise ValueError('Reference compiler identity is not official')
                final = Path(identity['final_ttgir'])
                if file_sha256(final) != identity['final_ttgir_sha256']:
                    raise ValueError('Official reference TTGIR changed')
                module = ir.parse_mlir_module(str(final), context); module.context = context
                if not module.verify(): raise ValueError('Official reference TTGIR failed verification')
                expected[call] = signature(json.loads(hcu.layout.analyze(module, 1)))
                grids[call] = identity['launch_metadata']['grid']
        except (ValueError, KeyError) as failure: error = str(failure)
        hits = []
        if error is None:
            graph = json.loads((a.collection / 'input.json').read_text())['graph']
            actual_grid = {call['id']: call['grid'] for call in graph['calls']}
            if set(actual_grid) != set(expected): error = 'Reference does not cover the complete operator invocation region'
            elif any(tuple(grids[call]) + (1,) * (3-len(grids[call])) != tuple(actual_grid[call]) for call in expected):
                error = 'Reference and candidate call grids differ'
            else:
                for plan_id, assignments in plans:
                    if set(call for call, _ in assignments) != set(expected): continue
                    if all(candidate_signatures.get(variant) == expected[call] for call, variant in assignments): hits.append(plan_id)
        if not hits and unsupported and error is None:
            error = 'Some final candidate correspondence is unsupported; absence cannot establish a miss'
        results.append({'reference_id': ref['id'], 'reference_class': ref['reference_class'],
            'median_us': ref.get('median_us'), 'role': ref.get('role'),
            'operator_hit': bool(hits) if error is None else None, 'candidate_ids': hits,
            'verification_error': error, 'correctness_evidence': ref.get('correctness_evidence'),
            'semantic_fidelity_evidence': ref.get('semantic_fidelity_evidence')})
    result = {'schema': 'simple-operator-final-ttgir-coverage.v1', 'scope': raw['scope'],
        'graph_id': frozen['graph_id'], 'raw_operator_plans': frozen['raw_operator_plans'],
        'exact_final_ir_operator_plans': frozen['exact_final_ir_operator_plans'],
        'results': results, 'unsupported_candidate_variants': unsupported,
        'comparator_scope': 'unambiguous rank-1 anchors with native control regions, directed SSA consumer roles, reduction axes/combiners, scalar memory effects and topology',
        'full_corpus_acceptance': False, 'model_called': False, 'gpu_execution': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k not in {'results', 'unsupported_candidate_variants'}}))
    print(json.dumps([{'reference_id': r['reference_id'], 'hit': r['operator_hit'], 'hits': len(r['candidate_ids']),
                       'error': r['verification_error']} for r in results]))
    return any(r['verification_error'] for r in results)


if __name__ == '__main__': raise SystemExit(main())
