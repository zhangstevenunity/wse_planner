"""dsv41 C1 压缩器族（对应 test-dsv41.mjs）。"""
import math
import unittest

from planner_py.graphcost import evaluate_graph
from planner_py.kernels import families_in, kernel_family, register_kernel_family, unregister_kernel_family
from planner_py.graphsolve import solve_graph_batches
from planner_py.dsv41 import DSV41_C1_COMPRESSOR, register_dsv41_c1_compressor
from planner_py.manifest import build_manifest
from planner_py.params import default_config
from planner_py.tests._toy import ZERO, manifest as toy_manifest, tensor, toy_op

name = DSV41_C1_COMPRESSOR['name']
K = 144
family = None


def setUpModule():
    global family
    register_dsv41_c1_compressor()
    family = kernel_family(name)
    base = {'claims': lambda o: o['kind'] == 'toy', 'prepare': lambda op, config, ctx: {'cores': 2, 'active': 2},
            'legal': lambda config, ctx: None, 'seeds': lambda plan, ctx: {'cores': 2},
            'grid': lambda plan, ctx: [], 'fit': lambda plan, config, ctx: True,
            'order': lambda c: c['cores'], 'cores': lambda c: c['cores'], 'activeCores': lambda r: r['active'],
            'scratch': lambda r: [64] * r['cores'], 'price': lambda args: dict(ZERO, duration=1)}
    register_kernel_family(dict(base, name='kernel_slicer',
                                slices=lambda config, ctx: {'tw': {'scope': 'kernel', 'axis': 'input'}}))
    register_kernel_family(dict(base, name='bad_sharer', spanPolicy='shared',
                                spans=lambda config, ctx: [{'start': i, 'end': i + 2} for i, _ in enumerate(ctx['homes'])]))


def tearDownModule():
    for n in (name, 'kernel_slicer', 'bad_sharer'):
        unregister_kernel_family(n)


cfg = default_config({'N': 4, 'K': 128, 'coresPerRegion': 32})
weight = {'id': 'c1a_compressor_wkv', 'shape': [5120, 512], 'dtype': 'bf16', 'bytes': 5120 * 512 * 2,
          'scope': 'dense', 'copies': 1, 'axes': ['output', 'input'], 'dims': {'output': 512, 'input': 5120},
          'grain': {'output': 1, 'input': 1}, 'source': 'dsv41'}
op = {'id': 'c1a_compressor_wkv', 'kind': 'matmul', 'scope': 'dense', 'weights': [weight['id']],
      'deps': [], 'edges': [], 'inputBytes': 10240, 'outputBytes': 1024, 'flops': 2 * 5120 * 512, 'access': []}
m = toy_manifest([weight], [op], {'experts': 1, 'topE': 1, 'heads': 1, 'headDim': 1, 'ropeDim': 0,
                                  'hidden': 5120, 'indexTopk': 1})


def run(ctx, kernels=None):
    kernels = kernels or {name: {'cores': 80, 'pes': 4, 'chunkCols': 32}}
    return evaluate_graph(cfg, m, {'ctx': ctx, 'W': 1, 'sync': 'strict', 'kernels': kernels}, detail=True)


class Dsv41C1Test(unittest.TestCase):
    def test_declarative_seeds(self):
        self.assertIsNotNone(family)
        self.assertEqual(family['spanPolicy'], 'shared')
        self.assertEqual(family['seeds']({}, {'K': K}), {'cores': 80, 'pes': 4, 'chunkCols': 32})
        self.assertEqual(family['cores']({'cores': 80, 'pes': 4, 'chunkCols': 32}), 80)
        grid = family['grid']({}, {'K': K})
        self.assertEqual(len(grid), 4 * 2 * 3)
        legal = [c for c in grid if not family['legal'](c, {'K': K}) and family['fit']({}, c, {'K': K})]
        self.assertTrue(4 < len(legal) < len(grid))

    def test_legal_rejects(self):
        legal = family['legal']
        self.assertRegex(legal({'cores': 0, 'pes': 4, 'chunkCols': 32}, {'K': K}), '核数须为正整数')
        self.assertRegex(legal({'cores': 90, 'pes': 4, 'chunkCols': 32}, {'K': K}), 'hidden')
        self.assertRegex(legal({'cores': 200, 'pes': 4, 'chunkCols': 32}, {'K': K}), '节点核数')
        self.assertRegex(legal({'cores': 80, 'pes': 3, 'chunkCols': 32}, {'K': K}), 'pes')
        self.assertRegex(legal({'cores': 80, 'pes': 4, 'chunkCols': 48}, {'K': K}), 'chunkCols')
        self.assertRegex(legal({'cores': 128, 'pes': 4, 'chunkCols': 16}, {'K': K}), 'kAlign')
        self.assertRegex(legal({'cores': 64, 'pes': 2, 'chunkCols': 16}, {'K': K}), '归约块')
        good = {'cores': 64, 'pes': 4, 'chunkCols': 16}
        self.assertIsNone(legal(good, {'K': 64}))
        self.assertRegex(legal(good, {'K': 32}), '节点核数')

    def test_shared_span(self):
        r = run([1, 1])
        self.assertTrue(r['feasible'], r['reasons'])
        self.assertEqual(r['layout']['kernels'][name], [{'start': 0, 'end': 80}, {'start': 0, 'end': 80}])

    def test_kernel_slice_pins_weight(self):
        r = run([1, 1])
        p = next(x for x in r['placements'] if x['block'] == 'output' and x['id'] == weight['id'])
        self.assertEqual((p['scope'], p['axis'], p['pinnedBy']), ('kernel', 'input', name))
        self.assertEqual(p['shards'], [[{'start': 0, 'end': 80, 'axisStart': 0, 'indicesPerCore': 64,
                                         'bytesPerCore': 65536}]])
        self.assertEqual(r['capacity']['kernelWeightBytes'], 65536)
        self.assertEqual(r['capacity']['nodeWeightBytes'], weight['bytes'])
        self.assertEqual(r['capacity']['peakWeightBytes'], 65536)

    def test_tile_price(self):
        shard_k, chunk_bytes = 5120 / 80, 32 * 4
        read_us = 512 * shard_k * 2 / cfg['memRate']
        compute_us = 2 * 8 * 512 * shard_k / cfg['flops']
        input_us = 8 * shard_k * 2 / cfg['nocRate']
        chunks_per_pe = 8 * (512 / 4) / 32
        rounds = math.ceil(chunks_per_pe / min(chunks_per_pe, 80))
        sum_us = rounds * 80 * chunk_bytes / cfg['nocRate']
        copy_us = 512 * 4 / cfg['nocRate']
        expected = input_us + max(read_us, compute_us, sum_us) + copy_us
        one = next(o for o in run([1, 1])['globals'][-1]['ops'] if o['id'] == op['id'])
        self.assertLess(abs(one['duration'] - expected), 1e-12)
        two = next(o for o in run([1] * 9)['globals'][-1]['ops'] if o['id'] == op['id'])
        self.assertLess(abs(two['duration'] - 2 * expected), 1e-12)

    def test_kernel_scope_needs_shared_policy(self):
        toy_cfg = default_config({'K': 8, 'N': 2, 'coresPerRegion': 2, 'coreMem': 3e9})
        tm = toy_manifest([tensor('tw')], [toy_op(weights=['tw'])])
        with self.assertRaisesRegex(ValueError, "未声明 spanPolicy|spanPolicy: 'shared'"):
            evaluate_graph(toy_cfg, tm, {'ctx': [1], 'W': 1, 'sync': 'strict', 'kernels': {'kernel_slicer': {'cores': 2}}})
        with self.assertRaisesRegex(ValueError, '同一段区间'):
            evaluate_graph(toy_cfg, tm, {'ctx': [1, 1], 'W': 1, 'sync': 'strict', 'kernels': {'bad_sharer': {'cores': 2}}})

    def test_solver_tunes_declared_space(self):
        result = solve_graph_batches(cfg, m, [{'ctx': [1, 1]}],
                                     {'maxEvaluations': 32, 'scheduleTrials': 0, 'kernelRefineEvaluations': 6})[0]
        self.assertTrue(result['best'], result.get('reasons'))
        chosen = result['best']['plan']['kernels'][name]
        self.assertIsNone(family['legal'](chosen, {'K': cfg['K']}))
        stat = result['search']['kernels']
        self.assertEqual(stat['families'], [name])
        self.assertTrue(any(g['families'].get(name, 0) > 0 for g in stat['grids']))
        self.assertTrue(result['stages']['kernelReference']['feasible'])
        self.assertLessEqual(result['stages']['kernelTuned']['tpot'], result['stages']['kernelReference']['tpot'] + 1e-9)
        self.assertTrue(result['stages']['kernelRefined']['feasible'])

    def test_real_manifest_claims_l20(self):
        real = build_manifest(131072)
        claims = families_in(real)[name]
        self.assertEqual(len(claims['ops']), 1)
        self.assertEqual(claims['ops'][0]['op']['id'], 'c1a_compressor_wkv')
        r = evaluate_graph(default_config({'net': 'pypto'}), real,
                           {'ctx': [real['context']] * 4, 'W': 1, 'sync': 'strict',
                            'kernels': {name: family['seeds']({}, {'K': 144})}}, detail=True)
        self.assertTrue(r['feasible'], r['reasons'])
        p = next(x for x in r['placements'] if x['block'] == 'L20' and x['id'] == 'c1a_compressor_wkv')
        self.assertEqual((p['scope'], p['pinnedBy']), ('kernel', name))
        self.assertEqual(r['capacity']['kernelWeightBytes'], 512 * 64 * 2)


if __name__ == '__main__':
    unittest.main()
