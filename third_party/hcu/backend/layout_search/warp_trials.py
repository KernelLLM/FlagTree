"""Ordinary JIT warp configurations for operators without an official model score."""
from dataclasses import asdict
import time
from statistics import median

from .artifacts import executable_observations, read_verified_variant
from .benchmark import _TimedGraph, _external_event_recorder, _measure_interleaved
from .budget import check_deadline
from .compiler import verified_binary_path
from .contracts import ContractError, OperatorPlan, UnsupportedScope
from .frontend import _export_specialization, official_specialization
from .outcome import WinnerBundle
from .selection import Choice


def _ordinary_bundle(reference, compiled, warps, deadline):
    import triton

    extraction = reference.extraction
    root = reference.bundle.report_path.parent / 'ordinary-warps' / str(warps)
    artifacts, binaries, unique = {}, {}, {}
    for call, export in zip(extraction.graph.calls, extraction.exports):
        check_deadline(deadline)
        original = compiled[call.id]
        artifact = reference.bundle.artifacts[call.id]
        if original.metadata.num_warps != warps:
            if original.hash not in unique:
                options = dict(original.options.__dict__, num_warps=warps)
                kernel = triton.compile(original.src, target=original.metadata.target, options=options)
                _, parsed = official_specialization(kernel)
                if kernel.metadata.num_warps != warps or parsed != options:
                    raise UnsupportedScope('Ordinary compilation changed the requested launch options')
                directory = root / call.id
                directory.mkdir(parents=True)
                _export_specialization(kernel, parsed, directory, reference=export)
                unique[original.hash] = read_verified_variant(directory / 'official')
            artifact = unique[original.hash]
        artifacts[call.id] = artifact
        binaries[artifact.id] = verified_binary_path(artifact.directory, artifact.id)
    plan = OperatorPlan(extraction.graph.id, tuple((call.id, artifacts[call.id].id) for call in extraction.graph.calls))
    return WinnerBundle(extraction.graph.id, Choice(plan.id, 'selected_warps', f'Ordinary JIT num_warps={warps}'),
                        artifacts, reference.bundle.report_path, binaries)


def measure_ordinary_warps(reference, compiled, snapshot, fixture, config, deadline):
    import torch
    from .operator import PreparedOperator
    from .benchmark_state import NumericalError

    warps = (1, 2, 4, 8)
    started = time.monotonic()
    rows = {w: dict(num_warps=w, status='untried') for w in warps}
    result = dict(schema='hcu-ordinary-warps.v1', config=asdict(config), decision_policy='minimum_p50',
                  winner='main', validation='not_run', status='unavailable', trials=list(rows.values()))
    compile_deadline = started + 0.75 * (deadline - started)
    graphs, prepared = {}, {}
    current = torch.cuda.current_stream()
    stream = torch.cuda.Stream()
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        try:
            stamp = _external_event_recorder()
            for w, row in rows.items():
                if time.monotonic() >= compile_deadline:
                    row['reason'] = 'Warp compilation budget exhausted'
                    continue
                try:
                    bundle = _ordinary_bundle(reference, compiled, w, compile_deadline)
                    observed = executable_observations(bundle)
                    row['variants'] = observed['variants']
                    row['calls'] = {call: {'variant': key, 'num_warps': observed['variants'][key]['num_warps'],
                                           'hsaco_sha256': observed['variants'][key]['hsaco_sha256']}
                                    for call, key in observed['calls'].items()}
                    contender = PreparedOperator(reference.function, reference.input_specs, reference.extraction, bundle)
                    contender._allow_load_fallback = False
                    contender._load(fallback=False)
                    graph = _TimedGraph(lambda: contender(**snapshot.inputs), snapshot, stream, stamp)
                    graphs[w] = graph
                    snapshot.restore()
                    graph.replay()
                    stream.synchronize()
                    graph.elapsed_us()
                    snapshot.compare(tolerances=fixture.tolerances)
                    prepared[w] = contender
                    row['status'] = 'verified'
                    row['plan_id'] = bundle.choice.plan_id
                except Exception as error:
                    row.update(status='numerical_failure' if isinstance(error, NumericalError) else 'failed',
                               reason=str(error), error_type=type(error).__name__)
                    stream.synchronize()
                    if w in graphs:
                        graphs.pop(w).reset()
                    snapshot.unchanged()
                finally:
                    snapshot.restore()
            if not graphs:
                raise ContractError('No executable warp configuration passed validation')
            samples, blocks = _measure_interleaved(graphs, snapshot.replay_restorer(), config, deadline=deadline)
            snapshot.unchanged()
            for w, values in samples.items():
                rows[w].update(status='measured', p50_us=median(values), samples_us=values)
            if any(row['status'] == 'untried' or row.get('error_type') == 'TimeoutError' for row in rows.values()):
                result.update(status='partial', validation='passed', blocks=blocks, deployment='original_host',
                              reason='Warp budget expired before a complete comparison')
                return reference, result
            original = {k.metadata.num_warps for k in compiled.values()}
            winner = min(samples, key=lambda w: (rows[w]['p50_us'], original != {w}, w))
            result.update(status='measured', validation='passed', winner=winner, measured_fastest=winner, blocks=blocks,
                          deployment='bound_calls', reason='Minimum measured whole-operator P50')
            return prepared[winner], result
        except Exception as error:
            result.update(reason=str(error), error_type=type(error).__name__, deployment='original_host')
            return reference, result
        finally:
            result['elapsed_seconds'] = time.monotonic() - started
            stream.synchronize()
            for graph in graphs.values():
                graph.reset()
            snapshot.restore()
            stream.synchronize()
