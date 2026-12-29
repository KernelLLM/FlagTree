"""Verified, private-input reload of a whole-operator deployment."""
from __future__ import annotations
from dataclasses import asdict
import inspect
import json
from pathlib import Path
import textwrap
from .compiler import file_sha256, _file_identity
from .contracts import (_require_enabled, ArgumentBinding, ContractError, ControlBinding, ControlOrigin,
                         KernelCall, TensorSpec, UnsupportedScope, identity)
from .frontend import FrontendExport, TensorRegistry, invocation_identity, official_specialization
from .jit_capture import JITHostExtractor, entry_source_identity
from .outcome import dispatch_mode
from .search import KernelSource, WinnerBundle, _write_json
from .serde import operator_graph_from_dict
from .selection import Choice


def deployment_identity():
    """CPU-only build/implementation identity; never queries a device."""
    from triton.runtime.cache import triton_key
    from triton._C.libtriton import get_cache_invalidating_env_vars
    from .compiler import pipeline_identity
    from .resources import model_identity
    return identity({'model': model_identity(), 'validation': 'isolated-storage.v13', 'triton': triton_key(), 'pipeline': pipeline_identity(),
        'environment': dict(get_cache_invalidating_env_vars())})


def _inside(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ContractError('Unsafe prepared artifact reference')
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root):
        raise ContractError('Prepared artifact escapes its bundle')
    return resolved


def _binary(directory, variant):
    path = directory / 'kernel.hsaco'
    record = json.loads((directory / 'binary-manifest.json').read_text())
    if record.get('variant_id') != variant or not path.is_file() or not path.stat().st_size:
        raise ContractError('Prepared operator has no committed binary')
    if file_sha256(path) != record.get('sha256'):
        raise ContractError('Prepared binary content changed')
    return path


class CachedFrontendExporter:
    """Compare actual official JIT specializations with frozen frontend exports."""
    def __init__(self, directory):
        self.directory = Path(directory).resolve()

    def __call__(self, kernel, values, grid, directory, *, callsite, options,
                 compiled_kernel, tensor_registry):
        path = _inside(self.directory, callsite)
        occurrence_record = path / 'frontend.json'
        record = json.loads(occurrence_record.read_text())
        if record.get('schema') != 'hcu-frontend-export.v2':
            raise ContractError('Unknown cached frontend schema')
        jit_identity, _ = official_specialization(compiled_kernel, options)
        descriptions = {name: tensor_registry.convert(value) for name, value in values.items()}
        if record.get('jit_identity') != jit_identity or record.get('invocation_identity') != invocation_identity(
                kernel, descriptions, grid, options, jit_identity=jit_identity):
            raise ContractError('Prepared JIT source/dependencies or invocation metadata changed')
        data = dict(record['call'])
        data['buffers'] = tuple(data['buffers']); data['grid'] = tuple(data['grid'])
        data['arguments'] = tuple(ArgumentBinding(**item) for item in data['arguments'])
        call = KernelCall(**data)
        if call.id != callsite or call.grid != tuple(grid) + (1,) * (3 - len(grid)):
            raise ContractError('Cached frontend occurrence/grid changed')
        owner = record.get('specialization_callsite', callsite)
        source_dir = _inside(self.directory, owner)
        if owner != callsite:
            shared = json.loads((source_dir / 'frontend.json').read_text())
            fields = ('schema', 'options', 'arguments', 'frontend_identity', 'jit_identity')
            if any(shared.get(field) != record[field] for field in fields) or \
                    shared.get('specialization_callsite', owner) != owner or \
                    shared['call']['id'] != owner or shared['call']['specialization'] != call.specialization:
                raise ContractError('Cached frontend specialization reference changed')
        ttir = _inside(self.directory, f'{owner}/kernel.ttir')
        if _file_identity(ttir) != call.specialization:
            raise ContractError('Cached frontend TTIR content changed')
        tensors = tuple(TensorSpec(**dict(item, shape=tuple(item['shape']), strides=tuple(item['strides'])))
                        for item in record['tensors'])
        controls = tuple(ControlBinding(**dict(item, origin=ControlOrigin(item['origin'])))
                         for item in record['controls'])
        return FrontendExport(call, KernelSource(ttir, record['options']), controls, tensors,
                              tuple(record['arguments']), record['frontend_identity'], jit_identity, occurrence_record)


def save_prepared_operator(prepared):
    """Seal a successfully committed prepare directory for explicit reload."""
    _require_enabled()
    if prepared.bundle.choice.status=='fallback_host_scope':
        raise UnsupportedScope('An ordinary host fallback has no frozen layout deployment')
    from .artifacts import read_verified_variant
    root = prepared.bundle.report_path.parent.parent.resolve()
    destination = root / 'prepared.json'
    if destination.exists():
        raise ContractError('Prepared deployment manifests are immutable')
    if prepared.bundle.graph_id != prepared.extraction.graph.id:
        raise ContractError('Cannot seal a foreign prepared operator')
    files = {}
    def include(path):
        relative = path.resolve().relative_to(root).as_posix()
        checked = _inside(root, relative)
        if relative not in files:
            files[relative] = file_sha256(checked)
    include(prepared.bundle.report_path)
    include(prepared.bundle.report_path.parent / 'input.json')
    for export in prepared.extraction.exports:
        include(export.source.ttir)
        frontend = export.occurrence_record or export.source.ttir.parent / 'frontend.json'
        frontend_record = json.loads(frontend.read_text())
        if frontend_record.get('schema') != 'hcu-frontend-export.v2' or not export.jit_identity:
            raise ContractError('Frontend predates official JIT specialization capture')
        include(frontend)
    artifacts = {}
    if set(prepared.bundle.artifacts) != {call.id for call in prepared.extraction.graph.calls}:
        raise ContractError('Prepared artifacts must cover the complete operator')
    for call, artifact in prepared.bundle.artifacts.items():
        directory = artifact.directory.resolve()
        checked = read_verified_variant(directory)
        if checked.id != artifact.id: raise ContractError('Prepared variant identity changed')
        binary = _binary(directory, artifact.id)
        include(directory / 'manifest.json'); include(directory / 'binary-manifest.json'); include(binary)
        for name in json.loads((directory / 'manifest.json').read_text())['files']:
            include(directory / name)
        artifacts[call] = directory.relative_to(root).as_posix()
    from .candidates import CANDIDATE_POLICY
    record = {'schema': 'hcu-prepared-operator.v13', 'policy': CANDIDATE_POLICY, 'graph_id': prepared.extraction.graph.id,
        'input_identity': identity(prepared.input_specs), 'deployment_identity': deployment_identity(),
        'selection': asdict(prepared.bundle.choice), 'deployment': dispatch_mode(prepared.bundle.choice), 'artifacts': artifacts, 'files': files,
        'candidate_gpu_execution': False}
    # Hash the persisted JSON form: Choice contains tuples, JSON has lists.
    record = json.loads(json.dumps(record))
    record['manifest_identity'] = identity(record)
    _write_json(destination, record)
    return destination


def read_prepared_bundle(directory):
    """Verify the persisted deployment. Callers must still verify the invocation."""
    from .candidates import CANDIDATE_POLICY
    _require_enabled()
    from .artifacts import read_verified_variant
    root = Path(directory).resolve()
    record = json.loads((root / 'prepared.json').read_text())
    claimed = record.pop('manifest_identity', None)
    if (record.get('schema') != 'hcu-prepared-operator.v13' or record.get('policy') != CANDIDATE_POLICY
            or set(record) != {'schema', 'policy', 'graph_id', 'input_identity', 'deployment_identity',
                               'selection', 'deployment', 'artifacts', 'files', 'candidate_gpu_execution'}
            or claimed != identity(record)):
        raise ContractError('Invalid prepared deployment manifest')
    if record['deployment_identity'] != deployment_identity():
        raise ContractError('Prepared compiler/implementation/environment changed')
    for relative, digest in record['files'].items():
        if file_sha256(_inside(root, relative)) != digest:
            raise ContractError('Prepared artifact content changed: ' + relative)
    if 'search/input.json' not in record['files']:
        raise ContractError('Prepared host graph is not sealed')
    graph_path = _inside(root, 'search/input.json')
    graph = operator_graph_from_dict(json.loads(graph_path.read_text())['graph'])
    if graph.id != record['graph_id']:
        raise ContractError('Prepared host graph changed')
    if set(record['artifacts']) != {call.id for call in graph.calls}:
        raise ContractError('Prepared winner does not cover the complete graph')
    artifacts = {}; binaries = {}; artifacts_by_path = {}
    for call in graph.calls:
        directory = _inside(root, record['artifacts'][call.id])
        artifact = artifacts_by_path.get(directory)
        if artifact is None:
            artifact = artifacts_by_path[directory] = read_verified_variant(directory)
            binaries[artifact.id] = _binary(directory, artifact.id)
        if artifact.metadata.get('layout_search_source_sha256') != call.specialization:
            raise ContractError('Prepared artifact belongs to another source specialization')
        artifacts[call.id] = artifact
    selection = dict(record['selection'])
    selection['unjudged_layouts'] = tuple(selection['unjudged_layouts'])
    bundle = WinnerBundle(graph.id, Choice(**selection), artifacts,
                          root / 'search/report.json', binaries)

    if record.get('deployment', dispatch_mode(bundle.choice)) != dispatch_mode(bundle.choice):
        raise ContractError('Saved dispatch mode disagrees with selected artifacts')
    return record, graph, bundle


def load_prepared_operator_isolated(function, input_specs, directory, *, fixture):
    """Validate the actual call graph exclusively on private storage."""
    from .operator import PreparedOperator, check_source_guards
    root = Path(directory).resolve()
    record, graph, bundle = read_prepared_bundle(root)
    bound = inspect.signature(function).bind(**input_specs)
    bound.apply_defaults()
    production = dict(bound.arguments)
    specs = TensorRegistry().convert(production)
    if record['input_identity'] != identity(specs):
        raise ContractError('Prepared operator input contract changed')
    if graph.entry_identity != entry_source_identity(function, textwrap.dedent(inspect.getsource(function))):
        raise ContractError('Prepared host source/graph changed')
    from .benchmark_state import AdapterError, require_disjoint_storages, tensors
    actual = fixture.inputs
    try:
        require_disjoint_storages((v for _, v in tensors(actual)), (v for _, v in tensors(production)),
                                  purpose='Isolated validation inputs')
    except AdapterError as error:
        raise ContractError(str(error)) from error
    if identity(TensorRegistry().convert(actual)) != record['input_identity']:
        raise ContractError('Isolated validation input contract changed')
    extractor = JITHostExtractor(root / 'frontend', exporter=CachedFrontendExporter(root / 'frontend'),
                                 fixture=fixture)
    extraction = extractor.extract(function, actual)
    if getattr(extraction, 'unmodeled_host_ops', ()):
        raise ContractError('Prepared host now executes effects outside its layout graph')
    if extraction.graph.id != graph.id:
        raise ContractError('Prepared host source/graph changed')
    check_source_guards(extraction)
    return PreparedOperator(function, specs, extraction, bundle)
