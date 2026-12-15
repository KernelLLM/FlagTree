"""Profile complete per-snapshot construction from an archived native closure.

This is a diagnostic replay, not an end-to-end construction benchmark: native
discovery has already happened. No references, model or GPU are accessed.
"""
import argparse
import cProfile
from dataclasses import asdict
import importlib
import importlib.util
import json
from pathlib import Path
import pstats
import sys
import time
from types import SimpleNamespace


def replay(args):
    package = '_hcu_frozen_candidate_profile'
    location = args.package.resolve()
    definition = importlib.util.spec_from_file_location(
        package, location / '__init__.py', submodule_search_locations=[str(location)])
    module = importlib.util.module_from_spec(definition)
    sys.modules[package] = module
    definition.loader.exec_module(module)
    propagation = importlib.import_module(package + '.propagation')
    create_space = importlib.import_module(package + '.heuristic_space').candidate_space_from_catalog
    domains = importlib.import_module(package + '.domains')
    candidates = importlib.import_module(package + '.candidates')
    contracts = importlib.import_module(package + '.contracts')
    unpack_discovery = importlib.import_module(package + '.discovery_records').unpack_discovery
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    profile = cProfile.Profile()
    records = []
    for response in args.responses:
        request = json.loads((response.parent / 'request.json').read_text())
        raw = unpack_discovery(json.loads(response.read_text()))
        if request.get('candidate_policy') != candidates.CANDIDATE_POLICY:
            raise ValueError('Capture a new discovery response with the current rule registry')
        if raw.get('reuse_shared_closure'):
            raise ValueError('Profile the underlying late discovery response for a shared recipe')
        if request['phase'] != 'discover' or raw['closure']['truncated']:
            raise ValueError('A complete frozen discovery response is required')
        frozen = raw['closure']
        closure = propagation.LayoutClosure(
            {(e['operation'], e['side'], e['index']): e['encodings'] for e in frozen['port_domains']},
            tuple(frozen['local_configurations']), False, frozen['requests'], frozen['unsupported_boundaries'])

        def outside(*unused):
            raise ValueError('Request outside the immutable archived closure')

        memo = propagation.InferenceMemo(outside)
        memo.cache = {tuple(key): frozen['local_configurations'][index]
                      for key, index in raw['inference_requests']}
        context = SimpleNamespace(source_identity=request['source_sha256'], catalog=raw['catalog'],
                                  options=SimpleNamespace(num_warps=request['options']['num_warps']),
                                  compilation_identity=raw['compilation_identity'])
        started = time.perf_counter()
        profile.enable()
        space = create_space(raw['catalog'], closure, memo, late_pipeline=request.get('late_pipeline', False))
        inventory = []
        record_directory = output / response.parent.name
        if args.write_plans:
            record_directory.mkdir()
        for spec, family in space.iter_specifications():
            plan = domains._typed_plan(context, spec)
            key = space.physical.specification_identity(spec) if hasattr(
                space.physical, 'specification_identity') else contracts.identity(spec)
            inventory.append(dict(plan_id=plan.id, specification_id=key, family=family))
            if args.write_plans:
                if hasattr(candidates, 'pack_candidate_record'):
                    record = candidates.pack_candidate_record(plan, spec, family=family)
                    candidates.write_record(record_directory / (plan.id + '.json'), record, compact=True)
                else:
                    candidates.write_record(record_directory / (plan.id + '.json'),
                                            dict(plan=asdict(plan), specification=spec, family=family))
        profile.disable()
        elapsed = time.perf_counter() - started
        for item in inventory:
            item['recipes'] = sorted(space.recipe_aliases[item['specification_id']])
        records.append(dict(response=str(response), request=dict(
            num_warps=request['options']['num_warps'], late_pipeline=request.get('late_pipeline', False),
            structural_mode=request.get('structural_mode', 'identity')),
            elapsed_seconds=elapsed, complete_snapshot_candidates=len(inventory),
            statistics=space.statistics, inventory=inventory))
    profile.dump_stats(str(output / 'construction.pstats'))
    with (output / 'profile.txt').open('w') as stream:
        pstats.Stats(profile, stream=stream).strip_dirs().sort_stats('cumulative').print_stats(40)
    (output / 'replay.json').write_text(json.dumps(dict(
        scope='archived native closure replay; excludes discovery',
        model_called=False, gpu_execution=False, records=records), indent=2) + '\n')
    print(json.dumps(dict(output=str(output), records=[dict(
        response=r['response'], seconds=r['elapsed_seconds'], candidates=r['complete_snapshot_candidates'])
        for r in records])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--package', type=Path, required=True)
    parser.add_argument('--responses', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--write-plans', action='store_true')
    replay(parser.parse_args())
