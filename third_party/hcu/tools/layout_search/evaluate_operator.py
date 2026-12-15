#!/usr/bin/env python3
"""Evaluate a model-selected operator or explicitly test every exhaustive plan.

A fixture's make(case) returns function, inputs and named outputs, with optional
writable scratch regions, check(), compare(actual, expected) and tolerances.
All device allocations (including scratch) must be exposed in inputs/outputs.
Use output views, or (view, boolean_mask), to declare exactly the valid writes.
No tensor, source, launch grid or specialization is reconstructed from archives.

The CLI isolates cases in serial child processes, preserving logs and exit
receipts even after a GPU crash or timeout. Call under the usual GPU lock.
"""
from __future__ import annotations

import argparse
from concurrent.futures import TimeoutError as FuturesTimeoutError
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import signal
from statistics import median
import subprocess
import sys
import time
import traceback
import uuid


from triton.backends.hcu.layout_search.benchmark_state import (
    AdapterError, NumericalError, StorageSnapshot, assert_tensor_close, region, storage_bytes, tensors,
)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, default=str) + '\n')
    temporary.replace(path)


def check_topk(values, indices, *, k=None, start=0, end=None, sorted=False,
               rtol=0, atol=0, selected_values=None):
    """Validate Top-K values, index bounds and uniqueness; ties may use any index.

    Indices are relative to each row's [start,end) interval. Set sorted=True
    only when the original operator promises descending output order. A stricter
    stable-index tie contract belongs in the fixture's original check().
    """
    import torch
    if values.ndim != 2 or indices.ndim != 2 or indices.shape[0] != values.shape[0]:
        raise AdapterError('Top-K expects row matrices')
    if indices.dtype not in (torch.int32, torch.int64):
        raise NumericalError('Top-K indices must be int32/int64')
    k = indices.shape[1] if k is None else k
    if indices.shape[1] != k:
        raise NumericalError('Wrong number of Top-K indices')
    if selected_values is not None and selected_values.shape != indices.shape:
        raise NumericalError('Top-K value/index output shapes differ')
    def bound(value, row):
        if isinstance(value, torch.Tensor):
            return int(value) if value.ndim == 0 else int(value[row])
        return int(value[row]) if isinstance(value, (tuple, list)) else int(value)
    for row in range(values.shape[0]):
        lo = bound(start, row)
        hi = values.shape[1] if end is None else bound(end, row)
        if not 0 <= lo <= hi <= values.shape[1] or not 0 <= k <= hi - lo:
            raise AdapterError('Invalid Top-K input interval/k')
        chosen = indices[row].to(device=values.device, dtype=torch.int64)
        if not bool(((chosen >= 0) & (chosen < hi - lo)).all()) or chosen.unique().numel() != k:
            raise NumericalError('Top-K indices are out of range or duplicated')
        scores = values[row, lo + chosen]
        expected = values[row, lo:hi].topk(k, sorted=True).values
        if not sorted:
            scores = scores.sort(descending=True).values
        try:
            torch.testing.assert_close(scores, expected, rtol=rtol, atol=atol, equal_nan=True)
            if selected_values is not None:
                torch.testing.assert_close(selected_values[row], values[row, lo + chosen],
                                           rtol=rtol, atol=atol, equal_nan=True)
        except AssertionError as error:
            raise NumericalError('Top-K selected values/order are wrong: ' + str(error)) from error


def check_moe_alignment(topk_ids,sorted_token_ids,expert_ids,*,block_size,num_experts,total_tokens_post_pad=None):
    """Original MoE contract: expert grouping is stable, order within it is not.

    The repository's test_moe_align_block_size groups token multisets by
    expert. Check the same contract directly against input routing IDs, including
    complete coverage, padding and expert-block ownership.
    """
    import torch
    routing=topk_ids.detach().cpu().reshape(-1).long()
    tokens=sorted_token_ids.detach().cpu().reshape(-1).long()
    experts=expert_ids.detach().cpu().reshape(-1).long()
    if block_size<1 or num_experts<1 or bool(((routing<0)|(routing>=num_experts)).any()):
        raise AdapterError('Invalid MoE routing domain')
    counts=torch.bincount(routing,minlength=num_experts)
    padded=((counts+block_size-1)//block_size)*block_size
    length=int(padded.sum());blocks=length//block_size;sentinel=routing.numel()
    if length>tokens.numel() or blocks>experts.numel():
        raise NumericalError('MoE output capacity is insufficient')
    if total_tokens_post_pad is not None and int(total_tokens_post_pad.detach().cpu().reshape(-1)[0])!=length:
        raise NumericalError('MoE padded token count is incorrect')
    expected_experts=torch.repeat_interleave(torch.arange(num_experts),padded//block_size)
    if not torch.equal(experts[:blocks],expected_experts):
        raise NumericalError('MoE block-to-expert mapping is incorrect')
    offset=0
    for expert in range(num_experts):
        span=int(padded[expert]);values=tokens[offset:offset+span]
        valid=values[values<sentinel]
        expected=(routing==expert).nonzero().reshape(-1)
        if not torch.equal(valid.sort().values,expected):
            raise NumericalError('MoE token multiset differs for expert '+str(expert))
        if bool((values[values>=sentinel]!=sentinel).any()):
            raise NumericalError('MoE padding sentinel is incorrect')
        offset+=span
    if bool((tokens[length:]!=sentinel).any()):
        raise NumericalError('MoE output tail was modified')


def failure_category(error, stage):
    chain = []
    while error is not None and id(error) not in {id(e) for e in chain}:
        chain.append(error)
        error = error.__cause__ or error.__context__
    if any(isinstance(e, (TimeoutError, FuturesTimeoutError, subprocess.TimeoutExpired)) for e in chain):
        return 'timeout'
    if any(isinstance(e, AdapterError) for e in chain):
        return 'adapter_error'
    if any(isinstance(e, NumericalError) for e in chain):
        return 'numerical_error'
    if any(isinstance(e, (NameError, UnboundLocalError)) for e in chain):
        return 'adapter_error'
    if any(type(e).__name__ in ('CompilationError', 'CompileTimeAssertionFailure', 'PTXASError') for e in chain):
        return 'compile_error'
    if any(isinstance(e, AssertionError) for e in chain):
        return 'numerical_error' if 'check' in stage or 'validation' in stage else 'adapter_error'
    if stage in ('fixture', 'preflight') or any(type(e).__name__ in ('ContractError', 'UnsupportedScope') for e in chain):
        return 'adapter_error'
    if stage in ('official_capture', 'selected_execution') and any(
            isinstance(e, (TypeError, ValueError, KeyError, IndexError)) for e in chain):
        return 'adapter_error'
    if stage == 'search':
        return 'compile_error'
    return 'gpu_runtime_error'


def evaluate(function, inputs, outputs, directory, *, writable=None, check=None,
             compare=None, tolerances=None, limits=None, model=None,
             compile_mode='cost-model', timing=True, benchmark=None):
    """Diagnostic validation of a model result, or all executable layouts."""
    from triton.backends.hcu.layout_search import _require_enabled
    _require_enabled()
    import torch
    from triton.backends.hcu.layout_search.jit_capture import JITHostExtractor
    from triton.backends.hcu.layout_search.operator import PreparedOperator, search_captured_operator
    from triton.backends.hcu.layout_search.search import SearchLimits
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    result = dict(schema='hcu-selected-operator-evaluation.v1', status='running', compile_mode=compile_mode,
                  selection=None, validation='not_run', graph_validation='not_run', timing='not_run',
                  failures=[], candidate_gpu_execution_during_search=False)
    stage = 'preflight'
    def progress(name):
        nonlocal stage
        stage = name
        result.update(stage=stage, elapsed_seconds=time.monotonic() - started)
        write(directory / 'result.json', result)
    def semantic_check():
        if check is not None:
            try:
                if check() is False:
                    raise NumericalError('Original operator checker returned False')
            except AdapterError:
                raise
            except (AssertionError, ValueError) as error:
                raise NumericalError('Original operator checker failed: ' + str(error)) from error
    try:
        progress(stage)
        if compile_mode == 'all-candidates' and timing and benchmark is None:
            raise AdapterError('Exhaustive timing requires explicit warmup and sample counts')
        binding = inspect.signature(function).bind(**inputs)
        binding.apply_defaults()
        inputs = dict(binding.arguments)
        source = Path(inspect.getsourcefile(function))
        result['host_source'] = dict(path=str(source), function=function.__qualname__,
                                    sha256=hashlib.sha256(source.read_bytes()).hexdigest())
        snapshot = StorageSnapshot(inputs, outputs, writable)
        snapshot.save(directory)
        limits = limits or SearchLimits()
        deadline = time.monotonic() + limits.wall_time_seconds
        progress('official_capture')
        extractor = JITHostExtractor(directory / 'frontend', deadline=deadline)
        capture_error=None
        try: extraction=extractor.extract(function,inputs)
        except Exception as error:
            if not extractor.original_completed: raise
            extraction=None;capture_error=error
        # All scratch allocations must be declared so their padding and aliases
        # receive the same protection as public inputs and outputs.
        if any(value.untyped_storage()._cdata not in snapshot.storages for value in extractor.registry.objects):
            raise AdapterError('Expose every device allocation in fixture inputs, outputs or writable scratch')
        progress('official_check')
        try:
            snapshot.reference()
            semantic_check()
        except NumericalError as error:
            raise AdapterError('Official invocation violates the fixture output/write contract: ' + str(error)) from error
        snapshot.save(directory)
        # Restore only outside the search. Search never receives live tensors,
        # output data or the numerical checker.
        snapshot.restore()
        progress('search')
        if extraction is None:
            from triton.backends.hcu.layout_search.operator import ordinary_host_bundle
            from triton.backends.hcu.layout_search.outcome import terminal_report
            path = directory/'search/report.json'
            with terminal_report(path) as report:
                bundle = ordinary_host_bundle(path, capture_error, report)
        else:
            bundle=search_captured_operator(extraction,directory/'search',limits=limits,model=model,
                                            compile_mode=compile_mode,deadline=deadline)
        result['selection'] = dict(status=bundle.choice.status, plan_id=bundle.choice.plan_id,
                                   graph_id=bundle.graph_id)
        prepared = PreparedOperator(function, extractor.input_specs, extraction, bundle)
        if compile_mode == 'all-candidates':
            from triton.backends.hcu.layout_search.benchmark import measure_graphs, replay_graph
            progress('exhaustive_testing')
            if not bundle.candidate_binaries:
                raise AdapterError('No finalized exhaustive plans: ' + bundle.choice.reason)
            result['candidates'] = rows = {}
            parent = torch.cuda.current_stream()
            stream = torch.cuda.Stream()
            stream.wait_stream(parent)
            with torch.cuda.stream(stream):
                for plan_id in bundle.candidate_binaries:
                    row = rows[plan_id] = {'validation': 'not_run'}
                    try:
                        candidate = prepared.candidate(plan_id)
                        snapshot.restore()
                        if timing:
                            candidate._load(fallback=False)
                            graph = replay_graph(lambda: candidate(**inputs), snapshot, stream)
                            snapshot.restore()
                            graph.replay()
                        else:
                            candidate(**inputs)
                        stream.synchronize()
                        snapshot.compare(tolerances=tolerances, compare=compare)
                        semantic_check()
                        row['validation'] = 'passed'
                        if timing:
                            samples = measure_graphs({'candidate': graph}, snapshot.restore, benchmark)['candidate']
                            row['timing'] = dict(samples_us=samples, median_us=median(samples),
                                                 warmups=benchmark.warmup_runs, samples=benchmark.sample_runs)
                    except Exception as error:
                        failure = dict(plan_id=plan_id, category=failure_category(error, stage),
                                       error_type=type(error).__name__, reason=str(error))
                        row['failure'] = failure
                        result['failures'].append(failure)
                    progress('exhaustive_testing')
                snapshot.restore()
                stream.synchronize()
            result['status'] = result['validation'] = 'failed' if result['failures'] else 'passed'
            progress('complete')
            return result
        snapshot.restore()
        progress('selected_execution')
        prepared(**inputs)
        torch.cuda.synchronize()
        progress('selected_validation')
        snapshot.compare(tolerances=tolerances, compare=compare)
        semantic_check()
        result['validation'] = 'passed'
        if timing:
            warmups = benchmark.warmup_runs if benchmark else 3
            count = benchmark.sample_runs if benchmark else 5
            progress('timing_setup')
            for _ in range(warmups):
                snapshot.restore()
                prepared(**inputs)
            torch.cuda.synchronize()
            snapshot.restore()
            from triton.backends.hcu.module_lifetime import capture_graph
            graph = capture_graph(lambda: prepared(**inputs))
            torch.cuda.synchronize()
            # Validate the graph actually used for every formal sample. Direct
            # launch validation alone cannot certify capture/replay conditions.
            snapshot.restore()
            progress('graph_execution')
            graph.replay()
            torch.cuda.synchronize()
            progress('graph_validation')
            snapshot.compare(tolerances=tolerances, compare=compare)
            semantic_check()
            result['graph_validation'] = 'passed'
            progress('timing')
            samples = []
            for _ in range(count):
                snapshot.restore()
                begin = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                torch.cuda._sleep(2_000_000)
                begin.record()
                graph.replay()
                end.record()
                end.synchronize()
                samples.append(begin.elapsed_time(end) * 1000)
            result['timing'] = dict(samples_us=samples, median_us=median(samples), warmups=warmups,
                samples=count, execution='validated complete operator CUDA graph replay',
                reset='all original storage bytes outside events', guard_cycles=2_000_000)
        result['status'] = 'passed'
        progress('complete')
        return result
    except Exception as error:
        result['status'] = 'failed'
        category = failure_category(error, stage)
        if category == 'numerical_error':
            result['validation'] = 'failed'
            if stage == 'graph_validation':
                result['graph_validation'] = 'failed'
        result['failures'].append(dict(category=category, stage=stage, error_type=type(error).__name__,
                                       message=str(error), traceback=traceback.format_exc()))
        progress(stage)
        if category == 'numerical_error':
            # Already copied to CPU by the failed check: no more GPU work after
            # failure, and the failure receipt is durable before artifact I/O.
            torch.save(dict(outputs=snapshot.actual, corrupted_storage=snapshot.corrupted_storage),
                       directory / 'numerical-failure.pt')
        raise


def load_fixture(path, case):
    path = Path(path).resolve()
    name = 'operator_fixture_' + hashlib.sha256(str(path).encode()).hexdigest()
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module.make(case)


def reap_case(token):
    """Reap this case's workers even when they own independent process groups."""
    marker = ('HCU_OPERATOR_EVALUATION_CASE=' + token).encode()
    reaped = []
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            if marker not in (path / 'environ').read_bytes().split(b'\0'):
                continue
            # Pin identity before signaling; a reused PID must never be killed.
            descriptor = os.pidfd_open(int(path.name))
            try:
                if marker in (path / 'environ').read_bytes().split(b'\0'):
                    signal.pidfd_send_signal(descriptor, signal.SIGKILL)
                    reaped.append(int(path.name))
            finally:
                os.close(descriptor)
        except (OSError, ProcessLookupError):
            pass
    return reaped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixture', type=Path, required=True)
    parser.add_argument('--case', action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--search-seconds', type=int, default=1800)
    parser.add_argument('--timeout', type=float, default=2100)
    parser.add_argument('--no-timing', action='store_true')
    parser.add_argument('--warmup-runs', type=int)
    parser.add_argument('--sample-runs', type=int)
    parser.add_argument('--compile-mode', choices=('cost-model', 'all-candidates'), default='cost-model',
                        help='cost-model selects one plan; all-candidates lowers and finalizes every complete plan')
    parser.add_argument('--worker', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    from triton.backends.hcu.layout_search import _require_enabled
    _require_enabled()
    if args.search_seconds <= 0 or args.timeout <= 0:
        parser.error('Search and case time limits must be positive')
    benchmark = None
    if args.warmup_runs is not None or args.sample_runs is not None:
        from triton.backends.hcu.layout_search import BenchmarkConfig
        try:
            benchmark = BenchmarkConfig(args.warmup_runs, args.sample_runs)
        except ValueError as error:
            parser.error(str(error))
    if args.compile_mode == 'all-candidates' and not args.no_timing and benchmark is None:
        parser.error('Specify --warmup-runs and --sample-runs for exhaustive timing, or --no-timing')
    if args.worker:
        try:
            from triton.backends.hcu.layout_search.search import SearchLimits
            data = load_fixture(args.fixture, args.case[0])
            outcome = evaluate(**data, directory=args.output, limits=SearchLimits(wall_time_seconds=args.search_seconds),
                               compile_mode=args.compile_mode, timing=not args.no_timing, benchmark=benchmark)
            return 0 if outcome['status'] == 'passed' else 1
        except Exception as error:
            if not (args.output / 'result.json').exists():
                write(args.output / 'result.json', dict(status='failed', stage='fixture', validation='not_run',
                    failures=[dict(category=failure_category(error, 'fixture'), traceback=traceback.format_exc())]))
            traceback.print_exc()
            return 1
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, case in enumerate(args.case):
        directory = args.output / ('case-%03d' % index)
        log_path = args.output / ('case-%03d.log' % index)
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker',
                   '--fixture', str(args.fixture.resolve()), '--case', case, '--output', str(directory),
                   '--search-seconds', str(args.search_seconds)]
        command.extend(['--compile-mode', args.compile_mode])
        if benchmark is not None:
            command.extend(['--warmup-runs', str(benchmark.warmup_runs), '--sample-runs', str(benchmark.sample_runs)])
        if args.no_timing:
            command.append('--no-timing')
        timed_out = False
        token = uuid.uuid4().hex
        with log_path.open('wb') as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                env=dict(os.environ, HCU_OPERATOR_EVALUATION_CASE=token))
            try:
                process.wait(timeout=args.timeout)
            except subprocess.TimeoutExpired:
                timed_out = True
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        reaped = reap_case(token)
        result_path = directory / 'result.json'
        result = json.loads(result_path.read_text()) if result_path.exists() else dict(
            status='failed', stage='fixture', validation='not_run', failures=[])
        termination = dict(exit_code=process.returncode, timed_out=timed_out,
                           signal=-process.returncode if process.returncode < 0 else None,
                           reaped_case_workers=reaped, log=str(log_path))
        if timed_out or process.returncode < 0:
            category = 'timeout' if timed_out else ('gpu_runtime_error' if result['stage'] in (
                'official_capture', 'selected_execution', 'graph_execution', 'timing_setup', 'timing') else 'process_error')
            result['failures'].append(dict(category=category, stage=result['stage'], termination=termination))
        result.update(termination=termination, case=case)
        if process.returncode != 0:
            result['status'] = 'failed'
        write(result_path, result)
        rows.append(result)
        write(args.output / 'summary.json', rows)
        print(json.dumps(dict(case=case, status=result['status'], termination=termination)), flush=True)
    return int(any(row['status'] != 'passed' for row in rows))


if __name__ == '__main__':
    # Fixtures import these helpers too; exception classes must have one identity.
    sys.modules['evaluate_operator'] = sys.modules[__name__]
    raise SystemExit(main())
