"""Attach an existing, trusted source-initializer proof to a TTGIR request.

The compiler never reads input tensor payloads for this purpose. The producer
must prove the initial integer buffer values for the captured operator graph;
ABI checking and invalidation after storage writes remain in the cost model.
"""

import json
from pathlib import Path

from .budget import check_deadline
from .contracts import ContractError
from .stage_cache import read_stable, sha


def attach_source_initializers(request, source, directory, *, deadline=None):
    if request.get('schema') != 'ttgir-request.v1' or 'input_facts' in request:
        raise ContractError('Source initializer evidence needs a fresh TTGIR-only request')
    if deadline is not None:
        check_deadline(deadline)
    try:
        data = read_stable(Path(source))
        facts = json.loads(data)
        graph_id = request['instance']['provenance']['compiler_graph_id']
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
    paths[str(path)] = sha(data)
    contract = request['read_contract']
    if any(key in contract and contract[key] != digest for key, digest in paths.items()):
        raise ContractError('Source initializer proof conflicts with a declared caller artifact')
    with path.open('xb') as stream:
        stream.write(data)
    contract.update(paths)
    request['input_facts'] = str(path)
