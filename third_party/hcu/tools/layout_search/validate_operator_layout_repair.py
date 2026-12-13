"""Freeze, bind and check a complete operator using an archived host fixture.

Capture/run require the caller's GPU lock. Preparation is CPU-only: the real
call graph and source policy freeze the complete pool before references are
opened. Only one selected complete plan is continued to ISA and executed.
There is no timing, performance model, operator-specific generation rule or
per-call winner product in this tool.
"""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def context():
    from triton._C.libtriton import ir
    from triton.backends.compiler import GPUTarget
    from triton.backends.hcu.compiler import HIPBackend
    ctx = ir.context(); ir.load_dialects(ctx)
    HIPBackend(GPUTarget('hip', 'gfx936', 64)).load_dialects(ctx)
    return ctx


def read_catalog(path, ctx):
    from triton._C.libtriton import ir, hcu
    module = ir.parse_mlir_module(str(path), ctx); module.context = ctx
    if not module.verify(): raise ValueError('Invalid archived/source/final IR')
    return json.loads(hcu.layout.analyze(module, 1))


def read_arguments(path, ctx):
    from triton._C.libtriton import ir, hcu
    module = ir.parse_mlir_module(str(path), ctx); module.context = ctx
    if not module.verify(): raise ValueError('Invalid source IR for ABI binding')
    return json.loads(hcu.layout.arguments(module))


def fixture(request):
    record = request['fixture']; path = Path(record['path'])
    if sha(path) != record['sha256']: raise ValueError('Archived fixture adapter changed')
    spec = importlib.util.spec_from_file_location('frozen_operator_fixture', path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    for source in record.get('original_sources', ()):
        if sha(source['path']) != source['sha256']: raise ValueError('Original host/kernel source changed')
    return module


def bind_actual(request, module):
    import torch
    from triton.backends.hcu.layout_search.contracts import TensorSpec, KernelCall, FixedEffect, OperatorGraph
    from triton.backends.hcu.layout_search.frontend import bind_frontend_abi
    from triton.backends.hcu.layout_search.host import dtype_name
    if torch.cuda.device_count() != 1: raise ValueError('Expected the private single-device container')
    if torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] != 'gfx936':
        raise ValueError('Expected gfx936')
    data = module.make(request['case'])
    ledger = module.calls(data, request['case'])
    if [row['id'] for row in ledger] != list(request['sources']):
        raise ValueError('Actual call order differs from the declared complete invocation')
    storage = {}; tensors = {}; controls = {}; calls = []
    def tensor(value):
        handle = value.untyped_storage()._cdata
        allocation = storage.setdefault(handle, 'storage' + str(len(storage)))
        key = allocation, tuple(value.shape), tuple(value.stride()), value.storage_offset(), dtype_name(value.dtype)
        if key not in tensors:
            tensors[key] = TensorSpec('tensor' + str(len(tensors)), key[1], key[4], key[2], allocation,
                                      key[3], alignment=math.gcd(16, value.data_ptr()))
        return tensors[key]
    ctx = context()
    for row in ledger:
        source = request['sources'][row['id']]
        abi = read_arguments(source['ttir'], ctx)
        values = {name: tensor(value) if isinstance(value, torch.Tensor) else value
                  for name, value in row['values'].items()}
        bindings, scalar_controls, used = bind_frontend_abi(abi, values, callsite=row['id'])
        for control in scalar_controls: controls[control.name] = control
        for name in ('num_warps', 'num_stages', 'waves_per_eu'):
            if name in row.get('launch', {}) and row['launch'][name] != source['options'].get(name, row['launch'][name]):
                raise ValueError('Archived launch options differ: ' + name)
        grid = tuple(row['grid']) + (1,) * (3 - len(row['grid']))
        expected_grid = tuple(source['grid']) + (1,) * (3 - len(source['grid']))
        if grid != expected_grid: raise ValueError('Actual grid differs from the frozen source specialization')
        calls.append(KernelCall(row['id'], sha(source['ttir']), tuple(t.name for t in used), grid,
                                'archived complete host invocation:' + request['scope'], arguments=bindings))
    effects = []
    for item in module.fixed_effects(data, request['case']):
        effects.append(FixedEffect(item['id'], item['semantic'],
            tuple(tensor(value).name for value in item.get('reads', ())),
            tuple(tensor(value).name for value in item.get('writes', ())), request['fixture']['sha256']))
    graph = OperatorGraph(request['scope'] + ':' + request['fixture']['sha256'], tuple(calls), tuple(effects),
                          tuple(e.id for e in effects) + tuple(c.id for c in calls),
                          tuple(tensors.values()), tuple(controls.values()))
    return graph, data, ledger


def capture(request, output):
    if (output / 'capture.json').exists(): raise ValueError('Capture is immutable; use a fresh output directory')
    graph, _, ledger = bind_actual(request, fixture(request))
    write(output / 'capture.json', dict(graph=asdict(graph), graph_id=graph.id,
        fixture_sha256=request['fixture']['sha256'], source_sha256={k:sha(v['ttir']) for k,v in request['sources'].items()},
        actual_gpu_tensor_metadata=True, kernels_executed=False,
        call_count=len(ledger), ordered_calls=[row['id'] for row in ledger]))


def estimated_signatures(collection):
    """Order a frozen pool by native port evidence; never certify a hit."""
    from compare_layout_witness import signatures
    spaces = {space.baseline['module_fingerprint']: space
              for values in collection.spaces.values() for space, _, _ in values}
    evidence = {}
    for fingerprint, space in spaces.items():
        maps = {}
        for op in space.catalog['operations']:
            for p in (*op['operands'], *op['results']):
                if not p.get('tensor'): continue
                for q in (p, *p.get('candidates', ())):
                    if 'physical' in q: maps[(tuple(p['shape']), q['encoding'])] = q['physical']
        for q in space.catalog.get('experience_requests', ()):
            op, side, index, encoding = q['request']; p = space.graph.port(op, side, index)
            if q.get('physical') is not None: maps[(tuple(p['shape']), encoding)] = q['physical']
        evidence[fingerprint] = maps
    result = {}
    for ident, variant in collection.variants.items():
        spec = variant.specification; space = spaces.get(spec['module_fingerprint'])
        if space is None: continue
        choices = {op['id']: op for op in spec['operations']}
        cat = dict(space.catalog, operations=[]); maps = evidence[spec['module_fingerprint']]
        for op in space.catalog['operations']:
            out = dict(op)
            for role in ('operands', 'results'):
                out[role] = []
                for i, p in enumerate(op[role]):
                    q = dict(p); selected = choices.get(op['id'], {}).get(role, [None] * len(op[role]))[i]
                    if p.get('tensor') and selected:
                        q['encoding'] = selected; mapping = maps.get((tuple(p['shape']), selected))
                        if mapping is not None: q['physical'] = mapping
                        elif selected != p['encoding']: q.pop('physical', None)
                    out[role].append(q)
            cat['operations'].append(out)
        try: result[ident] = signatures(cat)
        except (KeyError, ValueError): pass
    return result


class FrozenCollection:
    """Observe an immutable generated pool; only requested lowering may run."""
    def __init__(self, graph, directory):
        from types import SimpleNamespace
        from triton.backends.hcu.layout_search.candidates import CandidateWorkers
        from triton.backends.hcu.layout_search.serde import kernel_plan_from_dict
        from triton.backends.hcu.layout_search.candidate_records import unpack_candidate_record
        from triton.backends.hcu.layout_search.contracts import OperatorPlan
        from triton.backends.hcu.layout_search.propagation import GraphIndex
        import time
        self.directory = Path(directory); self.variants = {}; self.spaces = {}
        self.report = json.loads((self.directory / 'report.json').read_text())
        if not self.report['discovery_complete'] or not self.report.get('policy_complete', self.report['enumeration_exhausted']):
            raise ValueError('Existing complete candidate pool was not frozen')
        choice_cache = {}
        for p in (self.directory / 'plans').glob('*.json'):
            record = unpack_candidate_record(json.loads(p.read_text()))
            plan = kernel_plan_from_dict(record['plan'], choice_cache=choice_cache)
            if plan.id != p.stem: raise ValueError('Frozen kernel identity changed')
            self.variants[plan.id] = SimpleNamespace(plan=plan, **{k:record.get(k) for k in (
                'source', 'options', 'specification', 'original_pipeline', 'late_pipeline', 'structural_mode', 'source_stage',
                'native_verification')})
        self.plans = []
        for p in (self.directory / 'operator-plans').glob('*.json'):
            record = json.loads(p.read_text())['plan']
            plan = OperatorPlan(record['graph_id'], tuple(tuple(x) for x in record['assignments']))
            if plan.id != p.stem: raise ValueError('Frozen operator identity changed')
            plan.validate(graph, {k:v.plan for k,v in self.variants.items()}); self.plans.append(plan)
        originals = [plan for plan in self.plans if all(self.variants[i].original_pipeline for _,i in plan.assignments)]
        if len(originals) != 1: raise ValueError('Frozen pool lacks its unique original invocation')
        self.plans = originals + [p for p in self.plans if p != originals[0]]
        for p in (self.directory / 'workers').glob('task-*/response.json'):
            record = json.loads(p.read_text()); cat = record.get('catalog')
            if cat is not None:
                self.spaces[cat['module_fingerprint']] = [(SimpleNamespace(
                    baseline={'module_fingerprint':cat['module_fingerprint']}, catalog=cat,
                    graph=GraphIndex(cat)), None, None)]
        self.workers = CandidateWorkers(time.monotonic() + 21600, self.directory.parent / 'frozen-observer-workers')

    def __enter__(self): return self
    def __exit__(self, *unused): self.workers.close()
    def iter_operator_plans(self): return iter(self.plans)

    def _lower(self, plan, phase):
        from triton.backends.hcu.layout_search.runtime import read_verified_variant
        if hasattr(plan, 'assignments'):
            variants = {ident:self._lower(self.variants[ident].plan, phase)
                        for ident in dict.fromkeys(i for _,i in plan.assignments)}
            return dict(status='accepted' if all(v['status']=='accepted' for v in variants.values()) else 'rejected',
                        variants=variants, plan_id=plan.id)
        p = self.directory / 'checks' / (plan.id + '-' + phase + '.json')
        if p.exists():
            result = json.loads(p.read_text())
            if result['status'] == 'accepted':
                read_verified_variant(result['artifact_directory'], stage=result.get('artifact_stage', 'ttgir' if phase=='lower-ttgir' else 'isa'))
            return result
        v = self.variants[plan.id]
        request = dict(schema='hcu-candidate-worker.v1', phase=phase, source=v.source,
            source_sha256=sha(v.source), options=v.options, specification=v.specification, plan=asdict(plan),
            original_pipeline=v.original_pipeline, late_pipeline=v.late_pipeline,
            structural_mode=v.structural_mode, source_stage=v.source_stage or 'ttir',
            artifact_root=str(self.directory / 'artifacts'))
        try:
            result = dict(self.workers.run(request), status='accepted', plan_id=plan.id)
            if v.native_verification is not None and sha(
                    Path(result['artifact_directory']) / 'materialized.ttgir') != \
                    v.native_verification['materialized_sha256']:
                raise ValueError('Frozen observer changed the verified native materialization')
            if v.native_verification is not None and v.native_verification.get('canonical_sha256') and sha(
                    Path(result['artifact_directory']) / 'final.ttgir') != \
                    v.native_verification['canonical_sha256']:
                raise ValueError('Frozen observer changed the verified final candidate')
        except Exception as error: result = dict(status='rejected', plan_id=plan.id, reason=str(error))
        write(p, result); return result

    def lower_ttgir_for_model(self, plan): return self._lower(plan, 'lower-ttgir')
    def lower(self, plan): return self._lower(plan, 'lower')


def prepare(request, output, *, existing=False):
    from triton._C import libtriton
    from triton.backends.hcu.layout_search import CandidateLimits, KernelSource, generate_layout_candidates
    from triton.backends.hcu.layout_search.serde import operator_graph_from_dict
    from compare_layout_witness import signatures, compare
    captured = json.loads((output / 'capture.json').read_text())
    graph = operator_graph_from_dict(captured['graph'])
    if captured['fixture_sha256'] != request['fixture']['sha256']: raise ValueError('Capture identity changed')
    sources = {key:KernelSource(Path(value['ttir']), value['options'], value.get('source_stage', 'ttir'))
               for key,value in request['sources'].items()}
    if any(sha(source.ttir) != captured['source_sha256'][key] for key,source in sources.items()):
        raise ValueError('Captured source changed')
    limits = CandidateLimits(wall_time_seconds=21600)
    producer = FrozenCollection(graph, output / 'candidates') if existing else \
        generate_layout_candidates(graph, sources, output / 'candidates', limits)
    with producer as collection:
        plans = list(collection.iter_operator_plans())
        if not collection.report['discovery_complete'] or not collection.report.get('policy_complete'):
            raise ValueError('Complete operator source pool is incomplete')
        if not existing:
            write(output / 'pool-freeze.json', dict(complete_operator_candidates=len(plans),
                kernel_candidates=len(collection.variants), policy_complete=True,
                enumeration_exhausted=collection.report['enumeration_exhausted'],
                reference_access_started=False, graph_id=graph.id, model_called=False))
        # Reference access starts here, after the complete independent pool.
        ctx = context(); targets = {}
        for call, record in request['references'].items():
            if sha(record['path']) != record['sha256']: raise ValueError('Reference changed')
            cat = read_catalog(record['path'], ctx)
            write(output / 'references' / (call + '.json'), cat); targets[call] = signatures(cat)
        if set(targets) != set(sources): raise ValueError('Every call needs its archived reference')
        if not any(target['physical'] for target in targets.values()):
            raise ValueError('This invocation has no non-unit tensor layout contract to compare')
        estimates = estimated_signatures(collection)
        def key(plan):
            score = 0; mismatch = 0; nonoriginal_scalar_calls = 0
            for call, ident in plan.assignments:
                v = collection.variants[ident]
                mismatch += v.options['num_warps'] != targets[call]['num_warps']
                nonoriginal_scalar_calls += not targets[call]['physical'] and not v.original_pipeline
                if ident in estimates: score += compare(targets[call], estimates[ident])['matched']
            return mismatch, nonoriginal_scalar_calls, -score, plan.id
        cache = {}; tried = 0; selected = None; best = {}
        for plan in sorted(plans, key=key):
            comparisons = {}; artifacts = {}; valid = True; tried += 1
            for call, ident in plan.assignments:
                if ident not in cache:
                    lower = collection.lower_ttgir_for_model(collection.variants[ident].plan)
                    cat = read_catalog(Path(lower['artifact_directory']) / 'final.ttgir', ctx) if lower['status'] == 'accepted' else None
                    cache[ident] = lower, signatures(cat) if cat is not None else None
                    if cat is not None: write(output / 'final-catalogs' / (ident + '.json'), cat)
                lower, actual = cache[ident]
                if actual is None: valid = False; break
                comparison = compare(targets[call], actual)
                # Within a nontrivial complete operator, a mandatory scalar
                # auxiliary can have no layout choice after strict all-unit
                # coordinate projection. Preserve its exact original variant;
                # it still executes and passes the full routing/effect oracle.
                # Standalone empty-layout comparisons remain non-comparable.
                vacuous = (not targets[call]['physical'] and not actual['physical'] and
                           not targets[call]['unsupported'] and not actual['unsupported'] and
                           comparison['same_topology'] and collection.variants[ident].original_pipeline)
                comparison['layout_vacuous_original_call'] = vacuous
                comparison['required_layout_contracts_satisfied'] = comparison['layout_match'] or vacuous
                if call not in best or (comparison['required_layout_contracts_satisfied'], comparison['matched']) > \
                        (best[call]['required_layout_contracts_satisfied'], best[call]['matched']):
                    best[call] = dict(comparison, plan_id=ident)
                    write(output / 'coverage-progress.json', best)
                if not comparison['required_layout_contracts_satisfied']: valid = False; break
                comparisons[call] = comparison; artifacts[call] = lower
            if not valid: continue
            # Continue only this emitted complete plan to ISA/link.
            binary = collection.lower(plan)
            if binary['status'] != 'accepted': continue
            for call, ident in plan.assignments:
                linked = binary['variants'][ident]
                final = Path(linked['artifact_directory']) / 'final.ttgir'
                previous = Path(artifacts[call]['artifact_directory']) / 'final.ttgir'
                if sha(final) != sha(previous): raise ValueError('ISA continuation changed final TTGIR')
                artifacts[call] = dict(linked, final_ttgir_sha256=sha(final))
            selected = dict(operator_plan=asdict(plan), operator_plan_id=plan.id, graph_id=graph.id,
                complete_operator_candidates=len(plans), kernel_candidates=len(collection.variants),
                tried_operator_candidates=tried, lowered_kernel_candidates=len(cache),
                emitted_in_frozen_complete_pool=True, calls=artifacts, comparisons=comparisons,
                native_sha256=sha(libtriton.__file__), model_called=False, gpu_execution=False,
                candidates_generated=not existing, continued_frozen_pool=existing,
                validator_sha256=sha(__file__))
            break
        if selected is None: raise ValueError('Frozen complete pool has no final-IR matching operator witness')
        original = plans[0]
        if not all(collection.variants[ident].original_pipeline for _, ident in original.assignments):
            raise ValueError('The mandatory complete original pipeline is missing')
        original_binary = collection.lower(original)
        if original_binary['status'] != 'accepted': raise ValueError('Original complete invocation did not lower')
        selected['original_operator_plan_id'] = original.id
        selected['original_calls'] = {call:dict(original_binary['variants'][ident],
            final_ttgir_sha256=sha(Path(original_binary['variants'][ident]['artifact_directory']) / 'final.ttgir'))
            for call,ident in original.assignments}
        write(output / 'prepared.json', selected)


def run(request, output):
    import torch
    from triton._C import libtriton
    from triton.backends.hcu.layout_search.runtime import exported_variant_abi, bind_exported_arguments, load_selected_variant
    selected = json.loads((output / 'prepared.json').read_text())
    if sha(libtriton.__file__) != selected['native_sha256']: raise ValueError('Native compiler changed')
    if selected.get('validator_sha256') and selected['validator_sha256'] != sha(__file__):
        raise ValueError('Frozen observer changed before numerical validation')
    module = fixture(request)
    def execute(artifacts):
        graph, data, ledger = bind_actual(request, module)
        if graph.id != selected['graph_id']: raise ValueError('Actual call/ABI/storage graph changed after capture')
        readonly = module.readonly(data, request['case'])
        before = {name:value.clone() for name,value in readonly.items()}
        executed = []
        for row in ledger:
            artifact = artifacts[row['id']]; directory = Path(artifact['artifact_directory'])
            if sha(directory / 'final.ttgir') != artifact['final_ttgir_sha256']:
                raise ValueError('Frozen final IR changed')
            abi = exported_variant_abi(directory)
            args = bind_exported_arguments(abi, row['values'])
            load_selected_variant(directory)[tuple(row['grid']) + (1,) * (3 - len(row['grid']))](*args)
            executed.append(row['id'])
        torch.cuda.synchronize()
        numerical = module.check(data, request['case'])
        for name,value in readonly.items():
            torch.testing.assert_close(value.contiguous().view(torch.uint8),
                                       before[name].contiguous().view(torch.uint8), atol=0, rtol=0)
        return data, executed, numerical, list(readonly)
    original_data, original_executed, original_numerical, _ = execute(selected['original_calls'])
    original_intermediates = {name:value.clone() for name,value in module.intermediates(original_data, request['case']).items()}
    del original_data
    data, executed, numerical, readonly = execute(selected['calls'])
    module.compare_intermediates(module.intermediates(data, request['case']), original_intermediates)
    write(output / 'gpu.json', dict(selected, status='passed', gpu_execution=True,
        numerical=numerical, executed_calls=executed, readonly_inputs=readonly,
        original_numerical=original_numerical, original_executed_calls=original_executed,
        original_intermediates_checked=list(original_intermediates),
        complete_operator_certificate=True, original_fixture_sha256=request['fixture']['sha256'],
        full_call_graph_and_storage_bindings_checked=True, performance_timing=False,
        certificate_scope='one captured complete invocation, final layouts and original numerical oracle'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--phase', choices=('capture', 'prepare', 'observe', 'run'), required=True)
    args = parser.parse_args()
    from emit_candidate_ttgir import NoModelImports
    sys.meta_path.insert(0, NoModelImports())
    request = json.loads(args.request.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == 'observe': prepare(request, args.output, existing=True)
    else: {'capture':capture, 'prepare':prepare, 'run':run}[args.phase](request, args.output)
    print(json.dumps(dict(scope=request['scope'], phase=args.phase, status='complete')), flush=True)


if __name__ == '__main__':
    main()
