"""内核族自选核区间（对应 test-kernel-spans.mjs）。"""
import unittest

from planner_py._js import is_safe_int
from planner_py.graphcost import evaluate_graph
from planner_py.kernels import register_kernel_family, unregister_kernel_family
from planner_py.params import default_config
from planner_py.tests._toy import ZERO, manifest, tensor, toy_op

captured = []


def _legal(config, ctx):
    if not isinstance(config, dict):
        return '内核配置须为对象：{ cores }'
    if not is_safe_int(config.get('cores')) or config['cores'] < 1:
        return '每序列内核核数须为正整数'
    offset = config.get('offset')
    offset = 0 if offset is None else offset
    if not is_safe_int(offset) or offset < 0:
        return '偏移须为非负整数'
    if config['cores'] + offset > ctx['K']:
        return '核区间超出节点核数'
    return None


def _spans(config, ctx):
    c, pattern = config['cores'], config.get('pattern')
    if pattern == 'swap':
        return [{'start': 4, 'end': 4 + c}, {'start': 0, 'end': c}]
    if pattern == 'overlap':
        return [{'start': 0, 'end': c}, {'start': 1, 'end': 1 + c}]
    if pattern == 'narrow':
        return [{'start': 0, 'end': c - 1}]
    if pattern == 'single':
        return [{'start': 0, 'end': c}]
    if config.get('offset') is not None:
        return [{'start': config['offset'], 'end': config['offset'] + c}]
    return None


def _price(args):
    shares = args['weightShares']
    captured.append({'ranges': [{'start': r['start'], 'end': r['end']} for r in args['ranges']],
                     'shares': [{'local': list(s['local']), 'remote': list(s['remote'])} for s in shares]
                     if shares else None})
    return dict(ZERO, duration=args['record']['active'])


def setUpModule():
    register_kernel_family({
        'name': 'mover',
        'claims': lambda op: op['kind'] == 'toy',
        'prepare': lambda op, config, ctx: {'cores': config['cores'], 'active': config['cores']},
        'legal': _legal,
        'seeds': lambda plan, ctx: {'cores': 2},
        'grid': lambda plan, ctx: [],
        'fit': lambda plan, config, ctx: True,
        'order': lambda config: config['cores'],
        'cores': lambda config: config['cores'],
        'activeCores': lambda record: record['active'],
        'scratch': lambda record: [64] * record['cores'],
        'spans': _spans,
        'price': _price,
    })


def tearDownModule():
    unregister_kernel_family('mover')


cfg = default_config({'K': 8, 'N': 2, 'coresPerRegion': 2, 'coreMem': 3e9})
m = manifest([tensor('tw')], [toy_op(weights=['tw'])])
base = {'W': 1, 'sync': 'strict', 'placements': {'output/tw': {'scope': 'routed', 'axis': 'output'}}}


def run(p):
    return evaluate_graph(cfg, m, p, detail=True)


class KernelSpansTest(unittest.TestCase):
    def test_default_packing(self):
        r = run(dict(base, ctx=[1, 1], kernels={'mover': {'cores': 2}}))
        self.assertTrue(r['feasible'])
        self.assertEqual(r['layout']['kernels']['mover'], [{'start': 0, 'end': 2}, {'start': 4, 'end': 6}])
        op = next(o for o in r['globals'][-1]['ops'] if o['id'] == 'toy')
        self.assertEqual(op['coreRanges'], [[0, 2], [4, 6]])

    def test_spans_move_ranges(self):
        r = run(dict(base, ctx=[1, 1], kernels={'mover': {'cores': 2, 'pattern': 'swap'}}))
        self.assertTrue(r['feasible'])
        self.assertEqual(r['layout']['kernels']['mover'], [{'start': 4, 'end': 6}, {'start': 0, 'end': 2}])
        op = next(o for o in r['globals'][-1]['ops'] if o['id'] == 'toy')
        self.assertEqual(op['coreRanges'], [[4, 6], [0, 2]])
        self.assertEqual(r['tpot'], 2)

    def test_null_spans_keep_default(self):
        r = run(dict(base, ctx=[1], kernels={'mover': {'cores': 2, 'pattern': None}}))
        self.assertEqual(r['layout']['kernels']['mover'], [{'start': 0, 'end': 2}])

    def test_invalid_spans_rejected(self):
        with self.assertRaisesRegex(ValueError, r'内核族 mover 的 spans\(\).*重叠'):
            run(dict(base, ctx=[1, 1], kernels={'mover': {'cores': 2, 'pattern': 'overlap'}}))
        with self.assertRaisesRegex(ValueError, r'宽度须为 cores\(config\) = 2'):
            run(dict(base, ctx=[1], kernels={'mover': {'cores': 2, 'pattern': 'narrow'}}))
        with self.assertRaisesRegex(ValueError, '期望 2 段'):
            run(dict(base, ctx=[1, 1], kernels={'mover': {'cores': 2, 'pattern': 'single'}}))

    def test_weight_shares(self):
        captured.clear()
        near = run(dict(base, ctx=[1], kernels={'mover': {'cores': 2, 'offset': 0}}))
        self.assertEqual(captured[-1]['ranges'], [{'start': 0, 'end': 2}])
        self.assertEqual(captured[-1]['shares'], [{'local': [2, 2], 'remote': [0, 0]}])
        self.assertEqual(near['capacity']['kernelScratchBytes'], 64)
        captured.clear()
        run(dict(base, ctx=[1], kernels={'mover': {'cores': 2, 'offset': 4}}))
        self.assertEqual(captured[-1]['ranges'], [{'start': 4, 'end': 6}])
        self.assertEqual(captured[-1]['shares'], [{'local': [0, 0], 'remote': [2, 2]}])


if __name__ == '__main__':
    unittest.main()
