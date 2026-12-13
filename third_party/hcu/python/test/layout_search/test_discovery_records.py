import importlib
import json

from _support import PACKAGE_NAME, load_package

load_package()
records = importlib.import_module(PACKAGE_NAME + '.discovery_records')


def test_compact_discovery_retains_wire_order_and_extensions():
    encoding = '#ttg.blocked<' + 'a' * 120 + '>'
    key = ['op12', 'iter_arg', 2, encoding]
    relation = {'schema': 'hcu-local-layout-config.v1',
                'configurations': [{'id': 'op12', 'operands': [encoding, None], 'results': [encoding]}],
                'block_arguments': {'op12.region0.block0.arg2': encoding},
                'equivalent_requests': [key], 'extension': {'retain': True}}
    response = {'closure': {'local_configurations': [relation], 'truncated': True,
                            'port_domains': [{'operation': 'op12', 'side': 'operand', 'index': 1,
                                              'encodings': {encoding: 'baseline', 'a': 'propagated'}}]},
                'inference_requests': [[key, 0]], 'inference_rejections': [[key, 'unsupported']]}
    old_wire = json.dumps(response, sort_keys=True)
    new_wire = json.dumps(records.pack_discovery(response), sort_keys=True)
    expanded = records.unpack_discovery(json.loads(new_wire))
    assert json.dumps(expanded, sort_keys=True) == old_wire
    assert list(expanded['closure']['port_domains'][0]['encodings']) == sorted((encoding, 'a'))
    assert len(new_wire) < len(old_wire)
