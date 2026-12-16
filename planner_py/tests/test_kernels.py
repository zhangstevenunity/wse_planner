"""内核族注册表（对应 test-kernels.mjs）。"""
import unittest

from planner_py.graphcost import evaluate_graph
from planner_py.kernels import register_kernel_family, resolve_plan_kernels, unregister_kernel_family
from planner_py.params import default_config
from planner_py.tests._toy import ZERO, cores_legal, manifest, toy_op


def setUpModule():
    register_kernel_family({
        'name': 'toy',
        'claims': lambda op: op['kind'] == 'toy',
        'prepare': lambda op, config, ctx: {'cores': config['cores'], 'active': config['cores']},
        'legal': cores_legal,
        'seeds': lambda plan, ctx: {'cores': 1},
        'grid': lambda plan, ctx: [{'cores': i + 1} for i in range(ctx['K'])],
        'fit': lambda plan, config, ctx: config['cores'] <= ctx['K'],
        'order': lambda config: config['cores'],
        'cores': lambda config: config['cores'],
        'activeCores': lambda record: record['active'],
        'scratch': lambda record: [100 * record['cores']] * record['cores'],
        'price': lambda args: dict(ZERO, duration=args['record']['active']),
    })


def tearDownModule():
    unregister_kernel_family('toy')


cfg = default_config({'K': 2, 'N': 2, 'coresPerRegion': 2, 'coreMem': 3e9})
m = manifest([], [toy_op(scope='sequence')])
plan = {'ctx': [1], 'W': 1, 'sync': 'strict', 'kernels': {'toy': {'cores': 2}}}


def run(p):
    return evaluate_graph(cfg, m, p, detail=True)


class KernelsTest(unittest.TestCase):
    def test_family_drives_layout_pricing_and_scratch(self):
        r = run(plan)
        self.assertTrue(r['feasible'])
        self.assertEqual(r['tpot'], 2)
        self.assertEqual(r['plan']['kernels'], {'toy': {'cores': 2}})
        self.assertEqual(r['layout']['kernels']['toy'], [{'start': 0, 'end': 2}])
        self.assertEqual(r['capacity']['kernelScratchBytes'], 200)
        op = next(o for o in r['globals'][-1]['ops'] if o['id'] == 'toy')
        self.assertEqual(op['duration'], 2)
        self.assertEqual(op['coreRanges'], [[0, 2]])
        one = run(dict(plan, kernels={'toy': {'cores': 1}}))
        self.assertEqual(one['tpot'], 1)
        self.assertEqual(one['capacity']['kernelScratchBytes'], 100)
        self.assertEqual(one['layout']['kernels']['toy'], [{'start': 0, 'end': 1}])
        plain = run({'ctx': [1], 'W': 1, 'sync': 'strict'})
        self.assertTrue(plain['feasible'])
        self.assertNotIn('kernelScratchBytes', plain['capacity'])
        self.assertNotIn('kernels', plain['layout'])

    def test_config_errors(self):
        self.assertFalse(run(dict(plan, kernels={'ghost': {}}))['feasible'])
        self.assertRegex(run(dict(plan, kernels={'ghost': {}}))['reasons'][0], '未知的内核族 ghost')
        over = run(dict(plan, kernels={'toy': {'cores': 3}}))
        self.assertFalse(over['feasible'])
        self.assertRegex(over['reasons'][0], '不超过节点核数')
        self.assertFalse(run(dict(plan, kernels={'toy': {'cores': 0}}))['feasible'])
        self.assertFalse(run(dict(plan, kernels={'toy': True}))['feasible'])
        array = run(dict(plan, kernels=[]))
        self.assertFalse(array['feasible'])
        self.assertRegex(array['reasons'][0], r'plan\.kernels')

    def test_alias_and_guards(self):
        self.assertEqual(resolve_plan_kernels({'attention': {'cores': 1}}),
                         {'kernels': {'sparse_attention': {'cores': 1}}, 'reason': None})
        self.assertEqual(resolve_plan_kernels({'kernels': {'sparse_attention': {'cores': 2}},
                                               'attention': {'cores': 1}})['kernels']['sparse_attention'], {'cores': 2})
        self.assertEqual(resolve_plan_kernels({})['kernels'], {})
        self.assertIn('plan.kernels', resolve_plan_kernels({'kernels': None})['reason'])
        with self.assertRaisesRegex(TypeError, '非空字符串 name'):
            register_kernel_family({})
        with self.assertRaisesRegex(TypeError, r'broken 缺少 claims\(\)'):
            register_kernel_family({'name': 'broken'})


if __name__ == '__main__':
    unittest.main()
