"""Freeze trusted source initializers once and bind them to TTGIR requests.

The compiler never reads input tensor payloads for this purpose. The producer
must prove the initial integer buffer values for the captured operator graph;
ABI checking and invalidation after storage writes remain in the cost model.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Callable

from .budget import check_deadline
from .contracts import ContractError, OperatorGraph
from .stage_cache import read_stable, sha


InputFactsProvider = Callable[[OperatorGraph, Path], str | Path | None]


@dataclass(frozen=True)
class FrozenInitializers:
    """One content identity and one read closure for the entire search."""

    graph_id: str
    path: Path
    digest: str
    dependencies: tuple[tuple[str, str], ...]

    def attach(self, request, graph_id, *, deadline=None):
        if graph_id != self.graph_id:
            raise ContractError('Source initializer facts belong to another graph')
        paths = dict(self.dependencies)
        paths[str(self.path)] = self.digest
        contract = request['read_contract']
        for path, expected in paths.items():
            if deadline is not None:
                check_deadline(deadline)
            if path in contract and contract[path] != expected:
                raise ContractError('Source initializer proof conflicts with a declared caller artifact')
            if sha(read_stable(path)) != expected:
                raise ContractError('Frozen source initializer proof changed: ' + path)
        contract.update(paths)
        request['input_facts'] = str(self.path)


def _freeze_source_initializers(graph_id, source, directory, *, deadline=None):
    if deadline is not None:
        check_deadline(deadline)
    try:
        data = read_stable(Path(source))
        facts = json.loads(data)
        if (facts['schema'] != 'source-initializer-facts.v1' or facts['compiler_graph_id'] != graph_id
                or any(facts[key] is not False for key in ('tensor_payload_read', 'gpu_execution', 'operator_timings_used'))
                or not isinstance(facts['buffers'], dict) or not facts['buffers']):
            raise ContractError('Source initializer facts are not valid for this compiler graph')
        producer = facts['producer']
        paths = {}
        for proof in (producer, *producer.get('dependencies', ())):
            if deadline is not None:
                check_deadline(deadline)
            path = Path(proof['path'])
            if not path.is_absolute() or sha(read_stable(path)) != proof['sha256']:
                raise ContractError('Source initializer producer proof changed: ' + str(path))
            paths[str(path.resolve())] = proof['sha256']
    except (KeyError, TypeError, AttributeError, OSError, json.JSONDecodeError) as exc:
        raise ContractError('Invalid source initializer proof artifact') from exc

    path = Path(directory).resolve() / 'input-facts.json'
    with path.open('xb') as stream:
        stream.write(data)
    return FrozenInitializers(graph_id, path, sha(data), tuple(paths.items()))


def resolve_input_facts(graph: OperatorGraph, directory: Path, *, source=None,
                        provider: InputFactsProvider | None = None, deadline=None) -> FrozenInitializers | None:
    """Run the caller's trusted metadata constructor after graph capture."""
    if provider is not None:
        if source is not None:
            raise ContractError('Supply either input_facts or input_facts_provider')
        if deadline is not None:
            check_deadline(deadline)
        proof_dir = Path(directory) / 'input-source'
        proof_dir.mkdir(mode=0o700)
        source = provider(graph, proof_dir)
    if deadline is not None:
        check_deadline(deadline)
    if source is None:
        return None
    return _freeze_source_initializers(graph.id, source, directory, deadline=deadline)


def attach_source_initializers(request, source, directory, *, deadline=None):
    if request.get('schema') != 'ttgir-request.v1' or 'input_facts' in request:
        raise ContractError('Source initializer evidence needs a fresh TTGIR-only request')
    try:
        graph_id = request['instance']['provenance']['compiler_graph_id']
    except (KeyError, TypeError) as exc:
        raise ContractError('Missing compiler graph identity for source initializers') from exc
    if not isinstance(source, FrozenInitializers):
        source = _freeze_source_initializers(graph_id, source, directory, deadline=deadline)
    source.attach(request, graph_id, deadline=deadline)
