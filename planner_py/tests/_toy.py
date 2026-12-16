"""测试用的最小内核族与清单。"""
from planner_py._js import is_safe_int

ZERO = {'readUs': 0, 'computeUs': 0, 'networkUs': 0, 'crossRegionUs': 0, 'sharedUs': 0,
        'coldUs': 0, 'uplinkUs': 0, 'dispatchUs': 0, 'combineUs': 0}
TOY_CONFIG = {'experts': 1, 'topE': 1, 'heads': 1, 'headDim': 1, 'ropeDim': 0, 'hidden': 1, 'indexTopk': 1}


def cores_legal(config, ctx):
    if not isinstance(config, dict):
        return '内核配置须为对象：{ cores }'
    if not is_safe_int(config.get('cores')) or config['cores'] < 1:
        return '每序列内核核数须为正整数'
    if config['cores'] > ctx['K']:
        return '每序列内核核数须不超过节点核数'
    return None


def manifest(tensors, ops, config=None):
    return {'context': 1, 'config': dict(config or TOY_CONFIG),
            'input': {'id': 'in', 'tensors': [], 'ops': []}, 'layers': [],
            'output': {'id': 'out', 'tensors': tensors, 'ops': ops}, 'dependencies': [], 'limits': []}


def toy_op(id_='toy', weights=(), scope='all'):
    return {'id': id_, 'kind': 'toy', 'scope': scope, 'weights': list(weights), 'deps': [], 'edges': [],
            'inputBytes': 0, 'outputBytes': 0, 'flops': 0, 'access': []}


def tensor(id_, scope='dense'):
    return {'id': id_, 'shape': [8], 'dtype': 'fp8', 'bytes': 8, 'scope': scope, 'copies': 1,
            'axes': ['output'], 'dims': {'output': 8}, 'grain': {'output': 1}, 'source': 'test'}
