"""Synchronous first-call HCU operator preparation and atomic deployment."""
import ast
from contextlib import ExitStack
from dataclasses import replace
import fcntl
from functools import lru_cache
import inspect
import json
import logging
import os
from pathlib import Path
import tempfile
import textwrap
import time
from types import ModuleType

from triton import knobs
from triton.runtime._layout_region import LayoutTuneError, require_marker
from triton.runtime.driver import driver
from triton.runtime.jit import JITFunction

from .automatic_fixture import AutomaticFixture
from .candidates import CANDIDATE_POLICY, CandidateLimits
from .contracts import ContractError, identity
from .frontend import TensorRegistry
from .operator import check_source_guards, prepare_operator, start_search_workers
from .outcome import dispatch_mode
from .prepared_cache import deployment_identity, load_prepared_operator_isolated, save_prepared_operator
from .recording import write_record


_LOG = logging.getLogger(__name__)
_SAFE_CALLS = {'int', 'float', 'bool', 'len', 'min', 'max', 'range', 'tuple', 'list', 'dict', 'abs'}
_METADATA = {'numel', 'size', 'stride', 'dim', 'element_size', 'storage_offset', 'is_contiguous',
             'view', 'reshape', 'flatten', 'transpose', 'permute', 'narrow', 'unsqueeze', 'squeeze',
             'new_empty', 'new_empty_strided', 'item'}


@lru_cache(maxsize=128)
def _operator_definition(source):
    return ast.parse(source).body[0]


def _operator_source(function):
    try:
        source = textwrap.dedent(inspect.getsource(function))
        definition = _operator_definition(source)
    except (OSError, TypeError, SyntaxError) as error:
        raise LayoutTuneError("HCU tuning requires an inspectable Python operator") from error
    closure = inspect.getclosurevars(function)
    bindings = {**closure.globals, **closure.nonlocals}
    dependencies = {}
    for name, value in bindings.items():
        if isinstance(value, JITFunction):
            dependencies[name] = (value.cache_key, getattr(value, '_hcu_layout_tune', False))
        elif isinstance(value, ModuleType):
            dependencies[name] = value.__name__
        elif getattr(value, '_hcu_layout_operator', False):
            dependencies[name] = value.__qualname__
        elif value is None or type(value) in (str, int, float, bool, tuple):
            dependencies[name] = value
        else:
            raise LayoutTuneError(f"Cannot isolate external binding {name}")
    for statement in definition.body:
        if isinstance(statement, (ast.If, ast.Return, ast.For, ast.While, ast.Match)):
            break
        call = getattr(statement, 'value', None)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript):
            name = call.func.value
            if isinstance(name, ast.Name) and isinstance(bindings.get(name.id), JITFunction):
                kernel = bindings[name.id]
                if not getattr(kernel, '_hcu_layout_tune', False):
                    raise LayoutTuneError(f"{function.__qualname__}: unmarked kernel {kernel.__name__} "
                                          f"at source line {call.lineno}")
    # A Python host may allocate and make views. Reject mutation and opaque
    # calls before it can reach a global object, stream or random generator.
    for statement in definition.body:
        for node in ast.walk(statement):
            if isinstance(node, (ast.Global, ast.Nonlocal, ast.Delete, ast.With, ast.Try,
                                 ast.Yield, ast.YieldFrom, ast.AsyncFunctionDef, ast.Import, ast.ImportFrom)):
                raise LayoutTuneError(f"Unsupported host effect at line {node.lineno}")
            if isinstance(node, (ast.Attribute, ast.Subscript)) and isinstance(node.ctx, ast.Store):
                raise LayoutTuneError(f"Cannot isolate host writes at line {node.lineno}")
            if not isinstance(node, ast.Call):
                continue
            callee = node.func
            if isinstance(callee, ast.Subscript):
                if not isinstance(callee.value, ast.Name) or not isinstance(bindings.get(callee.value.id), JITFunction):
                    raise LayoutTuneError(f"Unsupported indirect launch at line {node.lineno}")
                continue
            if isinstance(callee, ast.Name) and getattr(bindings.get(callee.id), '_hcu_layout_operator', False):
                continue
            if isinstance(callee, ast.Name) and callee.id in _SAFE_CALLS and callee.id not in bindings:
                continue
            if isinstance(callee, ast.Attribute):
                owner = bindings.get(callee.value.id) if isinstance(callee.value, ast.Name) else None
                if owner is None and callee.attr in _METADATA:
                    continue
                if isinstance(owner, ModuleType) and callee.attr in {
                    'torch': {'empty', 'empty_like', 'empty_strided'},
                    'triton': {'cdiv', 'next_power_of_2'},
                    'math': {'ceil', 'floor', 'prod'},
                }.get(owner.__name__, ()):
                    continue
            raise LayoutTuneError(f"Unsupported host call at line {node.lineno}")
    return source, dependencies


def _input_fields(function, arguments):
    source, dependencies = _operator_source(function)
    registry = TensorRegistry()
    specs = registry.convert(arguments)
    sizes = [v.untyped_storage().nbytes() for v in registry.objects]
    return source, dependencies, specs, sizes


def _input_key(function, fields):
    return identity((CANDIDATE_POLICY, deployment_identity(), driver.active.get_current_device(),
                     function.__module__, function.__qualname__, *fields))


def _publish(prepared, temporary, destination, report):
    """Publish only the sealed frontend and the binary closure of the winner."""
    report_path = prepared.bundle.report_path
    pool = report.get('candidate_pool', {})
    lowering = report.get('lowering', {})
    summary = {
        'policy': CANDIDATE_POLICY,
        'baseline': report.get('baseline_preflight', {}).get('reference_available'),
        'proposals': pool.get('raw_operator_proposals'),
        'admission': pool.get('structure_admission', {}),
        'variants': pool.get('local_variants'),
        'mappings': len(pool.get('plans', ())),
        'worker_limits': {'verification': report.get('verification_jobs'),
                          'scoring': report.get('scoring_jobs'),
                          'winner_codegen': report.get('lowering_jobs')},
        'joint_trials': pool.get('search_domain', {}).get('joint_trials', {}),
        'scored': lowering.get('model_candidate_count'),
        'batches': report.get('scoring_batches', ()),
        'continued': len(report.get('isa_materialization', {}).get('materialized_for_selection', ())),
        'benchmark': {k: v for k, v in report.get('benchmark', {}).items()
                      if k in ('status', 'validation', 'winner', 'reason', 'median_us')},
        'rejections': pool.get('rejection_counts', {}),
        'input_facts': report.get('input_facts'),
        'choice': prepared.bundle.choice.status,
        'reason': prepared.bundle.choice.reason,
        'timings_seconds': report.get('timings_seconds', {}),
    }
    if 'trials' in report.get('benchmark', {}):
        summary['benchmark']['trials'] = [
            {k: row[k] for k in ('num_warps', 'status', 'p50_us', 'reason') if k in row}
            for row in report['benchmark']['trials']]
    _LOG.info("HCU layout %s", summary)
    write_record(report_path, summary)
    manifest = save_prepared_operator(prepared)
    record = json.loads(manifest.read_text())
    staging = temporary / "published"
    for relative in (*record['files'], "prepared.json"):
        path = staging / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        os.link(manifest.parent / relative, path)
    stale = temporary / "stale"
    if destination.exists():
        destination.rename(stale)
    try:
        staging.rename(destination)
    except OSError:
        if stale.exists():
            stale.rename(destination)
        raise

    def published(path):
        return destination / path.resolve().relative_to(manifest.parent)

    artifacts = {call: replace(artifact, directory=destination / record['artifacts'][call])
                 for call, artifact in prepared.bundle.artifacts.items()}
    prepared.bundle = replace(prepared.bundle, report_path=destination / 'search/report.json',
                              artifacts=artifacts, binaries={a.id: a.directory / 'kernel.hsaco'
                                                             for a in artifacts.values()})
    sources = {name: replace(source, ttir=published(source.ttir))
               for name, source in prepared.extraction.sources.items()}
    exports = tuple(replace(export, source=sources[export.call.id],
                            occurrence_record=published(export.occurrence_record))
                    for export in prepared.extraction.exports)
    prepared.extraction = replace(prepared.extraction, sources=sources, exports=exports)


def _prepare(function, arguments, root, key, workers):
    destination = root / key
    if (destination / 'prepared.json').is_file():
        try:
            fixture = AutomaticFixture(arguments)
            prepared = load_prepared_operator_isolated(function, arguments, destination, fixture=fixture)
            if dispatch_mode(prepared.bundle.choice) == 'bound_calls':
                prepared._load()
            _LOG.info("HCU layout disk hit %s", key)
            return prepared
        except LayoutTuneError:
            raise
        except (ValueError, OSError, KeyError, TypeError, RuntimeError) as error:
            _LOG.info("HCU layout cache miss %s", error)
    with tempfile.TemporaryDirectory(prefix='prepare-', dir=root) as work:
        temporary = Path(work)
        report = {}
        model, pool = workers
        prepared = prepare_operator(function, arguments, temporary / 'search-run', report=report,
                                    model=model, native_pool=pool)
        if prepared.extraction is None:
            _LOG.info("HCU layout official fallback %s", prepared.bundle.choice.reason)
            return prepared
        if dispatch_mode(prepared.bundle.choice) == 'bound_calls':
            prepared._load()
        try:
            _publish(prepared, temporary, destination, report)
        except (OSError, ContractError) as error:
            _LOG.warning("HCU layout cache publication failed: %s", error)
        return prepared


def _memory_hit(cache, key):
    prepared = cache.get(key)
    if prepared is None:
        return None
    try:
        check_source_guards(prepared.extraction, source_cache=prepared._source_guard_cache)
        for index, kernel in enumerate(prepared.extraction.jit_functions, 1):
            require_marker(kernel, index)
    except ContractError:
        return None
    _LOG.info("HCU layout memory hit %s", key)
    return prepared


def _resolve(function, arguments, cache, resources):
    fields = _input_fields(function, arguments)
    workers = None, None
    if not cache:
        # Only the creator of a new cache root knows that no disk hit is
        # possible before computing the full compiler and model fingerprint.
        # Other callers use the ordinary per-key lock and reload path.
        root = Path(knobs.cache.dir) / 'hcu-layout-v13'
        try:
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            pass
        else:
            logs = resources.enter_context(tempfile.TemporaryDirectory(prefix='startup-', dir=root))
            workers = start_search_workers(resources, Path(logs), time.monotonic() + CandidateLimits().wall_time_seconds)
    key = _input_key(function, fields)
    # A loaded deployment owns its handles. The interprocess lock protects
    # preparation and disk publication, never a launch on the caller's stream.
    prepared = _memory_hit(cache, key)
    if prepared is not None:
        return prepared
    root = Path(knobs.cache.dir) / 'hcu-layout-v13'
    root.mkdir(parents=True, exist_ok=True)
    with (root / (key + '.lock')).open('a+b') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prepared = _memory_hit(cache, key)
        if prepared is None:
            cache.pop(key, None)
            prepared = _prepare(function, arguments, root, key, workers)
            if prepared.extraction is not None:
                cache[key] = prepared
                if len(cache) > 32:
                    cache.popitem(last=False)
    return prepared


def call_operator(function, args, kwargs, cache):
    target = driver.active.get_current_target()
    if (target.backend, target.arch, target.warp_size) != ('hip', 'gfx936', 64):
        raise LayoutTuneError("HCU layout tuning requires gfx936 and Wave64")
    bound = inspect.signature(function).bind(*args, **kwargs)
    bound.apply_defaults()
    with ExitStack() as resources:
        prepared = _resolve(function, dict(bound.arguments), cache, resources)
    # No fallback or retry is legal after entering the real function.
    return prepared(*args, **kwargs)
