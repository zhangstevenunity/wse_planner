"""内核族自选权重切片（对应 test-kernel-weights.mjs）。"""
import unittest

from planner_py.graphcost import evaluate_graph
from planner_py.kernels import register_kernel_family, unregister_kernel_family
from planner_py.params import default_config
from planner_py.tests._toy import ZERO, cores_legal, manifest, tensor, toy_op

captured = []
RULES = {
    'shared': {'tw': {'scope': 'shared', 'axis': 'output'}},
    'routed': {'tw': {'scope': 'routed', 'axis': 'output'}},
    'same': {'tw': {'scope': 'all', 'axis': 'output'}},
    'input': {'tw': {'scope': 'all', 'axis': 'input'}},
    'ghost': {'ghost': {'scope': 'all', 'axis': 'output'}},
    'host': {'th': {'scope': 'host', 'axis': 'none'}},
    'array': [1],
    'bady': {'tw': {'scope': 1, 'axis': 2}},
}


def _price(args):
    shares = args['weightShares']
    captured.append({'id': args['op']['id'], 'ranges': [{'start': r['start'], 'end': r['end']} for r in args['ranges']],
                     'shares': [{'local': list(s['local']), 'remote': list(s['remote'])} for s in shares]
                     if shares else None})
    return dict(ZERO, duration=2)


def _register(name):
    register_kernel_family({
        'name': name,
        'claims': lambda op: op['kind'] == 'toy',
        'prepare': lambda op, config, ctx: {'cores': config['cores'], 'active': config['cores']},
        'legal': cores_legal,
        'seeds': lambda plan, ctx: {'cores': 2},
        'grid': lambda plan, ctx: [],
        'fit': lambda plan, config, ctx: True,
        'order': lambda config: config['cores'],
        'cores': lambda config: config['cores'],
        'activeCores': lambda record: record['active'],
        'scratch': lambda record: [64] * record['cores'],
        'slices': lambda config, ctx: RULES.get(config.get('pin')),
        'price': _price,
    })


def setUpModule():
    _register('pinner')
    _register('rival')


def tearDownModule():
    unregister_kernel_family('pinner')
    unregister_kernel_family('rival')


cfg = default_config({'K': 8, 'N': 2, 'coresPerRegion': 2, 'coreMem': 3e9})
m = manifest([tensor('tw'), tensor('th', scope='host')], [toy_op(weights=['tw']), toy_op('hosty', ['th'])])
base = {'ctx': [1, 1], 'W': 1, 'sync': 'strict'}


def run(p):
    return evaluate_graph(cfg, m, p, detail=True)


def find(r, id_):
    return next(t for t in r['placements'] if t['block'] == 'output' and t['id'] == id_)


def shares_of(id_):
    return [c for c in captured if c['id'] == id_][-1]['shares']


class KernelWeightsTest(unittest.TestCase):
    def test_without_slices(self):
        r = run(dict(base, kernels={'pinner': {'cores': 2}}))
        self.assertTrue(r['feasible'])
        e = find(r, 'tw')
        self.assertEqual((e['scope'], e['axis']), ('all', 'output'))
        self.assertNotIn('pinnedBy', e)
        self.assertEqual(r['capacity']['peakWeightBytes'], 1)
        self.assertNotIn('kernelWeightBytes', r['capacity'])
        self.assertEqual(r['capacity']['nodeWeightBytes'], 8)

    def test_slices_drive_placement(self):
        r = run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'shared'}}))
        self.assertTrue(r['feasible'])
        e = find(r, 'tw')
        self.assertEqual((e['scope'], e['axis'], e['pinnedBy']), ('shared', 'output', 'pinner'))
        self.assertEqual(r['capacity']['peakWeightBytes'], 2)
        self.assertEqual(r['capacity']['kernelWeightBytes'], 2)
        self.assertEqual(r['capacity']['nodeWeightBytes'], 8)
        self.assertEqual(shares_of('toy'), [{'local': [0, 0], 'remote': [2, 2]}, {'local': [2, 2], 'remote': [0, 0]}])

    def test_pin_wins_over_plan(self):
        pinned = run(dict(base, placements={'output/tw': {'scope': 'routed', 'axis': 'output'}},
                          kernels={'pinner': {'cores': 2, 'pin': 'shared'}}))
        self.assertEqual(find(pinned, 'tw')['scope'], 'shared')
        same = run(dict(base, placements={'output/tw': {'scope': 'routed', 'axis': 'output'}},
                        kernels={'pinner': {'cores': 2, 'pin': 'same'}}))
        self.assertEqual(find(same, 'tw')['scope'], 'all')

    def test_identical_pin_not_double_counted(self):
        r = run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'same'}}))
        self.assertEqual(find(r, 'tw')['pinnedBy'], 'pinner')
        self.assertEqual(r['capacity']['peakWeightBytes'], 1)
        self.assertEqual(r['capacity']['kernelWeightBytes'], 1)

    def test_host_pin(self):
        r = run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'host'}}))
        self.assertTrue(r['feasible'])
        e = find(r, 'th')
        self.assertEqual((e['scope'], e['pinnedBy']), ('host', 'pinner'))
        self.assertEqual(r['capacity']['hostWeightBytes'], 4)
        self.assertNotIn('kernelWeightBytes', r['capacity'])
        self.assertEqual(r['capacity']['peakWeightBytes'], 1)

    def test_unsupported_rules(self):
        with self.assertRaisesRegex(ValueError, r'内核族 pinner 的 slices\(\).*不支持此切分'):
            run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'input'}}))
        with self.assertRaisesRegex(ValueError, r'内核族 pinner 的 slices\(\) 指定了该族未认领的权重 ghost'):
            run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'ghost'}}))

    def test_conflicting_families(self):
        with self.assertRaisesRegex(ValueError, r'内核族 pinner 与 rival 对权重 tw 的 slices\(\) 切分不一致'):
            run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'shared'}, 'rival': {'cores': 2, 'pin': 'routed'}}))

    def test_malformed_and_duplicates(self):
        with self.assertRaisesRegex(ValueError, r'内核族 pinner 的 slices\(\) 须返回'):
            run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'array'}}))
        with self.assertRaisesRegex(ValueError, r'内核族 pinner 的 slices\(\) 为权重 tw 给出的切分须为'):
            run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'bady'}}))
        same = run(dict(base, kernels={'pinner': {'cores': 2, 'pin': 'shared'}, 'rival': {'cores': 2, 'pin': 'shared'}}))
        self.assertTrue(same['feasible'])
        self.assertEqual(find(same, 'tw')['pinnedBy'], 'pinner')
        self.assertEqual(same['capacity']['kernelWeightBytes'], 2)


if __name__ == '__main__':
    unittest.main()
