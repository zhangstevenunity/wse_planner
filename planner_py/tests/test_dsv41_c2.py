"""dsv41 C2 压缩器族（对应 test-dsv41-c2.mjs）。"""
import math
import unittest

from planner_py.graphcost import evaluate_graph
from planner_py.kernels import families_in, kernel_family, unregister_kernel_family
from planner_py.graphsolve import solve_graph_batches
from planner_py.dsv41 import DSV41_C2_COMPRESSOR, register_dsv41_c2_compressor
from planner_py.manifest import build_manifest
from planner_py.params import default_config
from planner_py.tests._toy import manifest as toy_manifest

name = DSV41_C2_COMPRESSOR['name']
K = 144
family = None


def setUpModule():
    global family
    register_dsv41_c2_compressor()
    family = kernel_family(name)


def tearDownModule():
    unregister_kernel_family(name)


cfg = default_config({'N': 4, 'K': 128, 'coresPerRegion': 32})


def weight(id_):
    return {'id': id_, 'shape': [5120, 512], 'dtype': 'bf16', 'bytes': 5120 * 512 * 2, 'scope': 'dense', 'copies': 1,
            'axes': ['output', 'input'], 'dims': {'output': 512, 'input': 5120}, 'grain': {'output': 1, 'input': 1},
            'source': 'dsv41'}


def matmul(id_):
    return {'id': id_, 'kind': 'matmul', 'scope': 'dense', 'weights': [id_], 'deps': [], 'edges': [],
            'inputBytes': 10240, 'outputBytes': 2048, 'flops': 2 * 5120 * 512, 'access': []}


IDS = ['compressor_wkv', 'compressor_wgate']
m = toy_manifest([weight(i) for i in IDS], [matmul(i) for i in IDS],
                 {'experts': 1, 'topE': 1, 'heads': 1, 'headDim': 1, 'ropeDim': 0, 'hidden': 5120, 'indexTopk': 1})


def run(ctx, kernels=None):
    kernels = kernels or {name: {'cores': 80, 'pes': 4, 'chunkCols': 32}}
    return evaluate_graph(cfg, m, {'ctx': ctx, 'W': 1, 'sync': 'strict', 'kernels': kernels}, detail=True)


class Dsv41C2Test(unittest.TestCase):
    def test_declarative_seeds(self):
        self.assertEqual(family['spanPolicy'], 'shared')
        self.assertEqual(family['seeds']({}, {'K': K}), {'cores': 80, 'pes': 4, 'chunkCols': 32})
        grid = family['grid']({}, {'K': K})
        self.assertEqual(len(grid), 24)
        legal = [c for c in grid if not family['legal'](c, {'K': K}) and family['fit']({}, c, {'K': K})]
        self.assertEqual([f"{c['cores']}/{c['pes']}/{c['chunkCols']}" for c in legal],
                         ['64/2/64', '64/4/32', '64/4/64', '80/2/64', '80/4/32', '80/4/64'])

    def test_legal_rejects(self):
        legal = family['legal']
        self.assertRegex(legal({'cores': 0, 'pes': 4, 'chunkCols': 32}, {'K': K}), '核数须为正整数')
        self.assertRegex(legal({'cores': 90, 'pes': 4, 'chunkCols': 32}, {'K': K}), 'hidden')
        self.assertRegex(legal({'cores': 200, 'pes': 4, 'chunkCols': 32}, {'K': K}), '节点核数')
        self.assertRegex(legal({'cores': 80, 'pes': 3, 'chunkCols': 32}, {'K': K}), 'pes')
        self.assertRegex(legal({'cores': 80, 'pes': 4, 'chunkCols': 48}, {'K': K}), 'chunkCols')
        self.assertRegex(legal({'cores': 128, 'pes': 4, 'chunkCols': 16}, {'K': K}), 'kAlign')
        self.assertRegex(legal({'cores': 64, 'pes': 2, 'chunkCols': 32}, {'K': K}), '归约块')
        self.assertRegex(legal({'cores': 80, 'pes': 4, 'chunkCols': 16}, {'K': K}), '归约块')
        good = {'cores': 64, 'pes': 4, 'chunkCols': 64}
        self.assertIsNone(legal(good, {'K': 64}))
        self.assertRegex(legal(good, {'K': 32}), '节点核数')

    def test_shared_span_and_pins(self):
        r = run([1, 1])
        self.assertTrue(r['feasible'], r['reasons'])
        self.assertEqual(r['layout']['kernels'][name], [{'start': 0, 'end': 80}, {'start': 0, 'end': 80}])
        for id_ in IDS:
            p = next(x for x in r['placements'] if x['block'] == 'output' and x['id'] == id_)
            self.assertEqual((p['scope'], p['axis'], p['pinnedBy']), ('kernel', 'input', name))
            self.assertEqual(p['shards'], [[{'start': 0, 'end': 80, 'axisStart': 0, 'indicesPerCore': 64,
                                             'bytesPerCore': 65536}]])
        self.assertEqual(r['capacity']['kernelWeightBytes'], 2 * 65536)
        self.assertEqual(r['capacity']['nodeWeightBytes'], 2 * 5120 * 512 * 2)
        self.assertEqual(r['capacity']['peakWeightBytes'], 2 * 65536)

    def test_fused_price(self):
        shard_k, chunk_bytes = 5120 / 80, 32 * 4
        read_us = 512 * shard_k * 2 / cfg['memRate']
        compute_us = 2 * 8 * 512 * shard_k / cfg['flops']
        input_us = 8 * shard_k * 2 / cfg['nocRate']
        chunks = 8 * (512 / 4) / 32
        rounds = math.ceil(chunks / min(chunks, 80))
        sum_us = rounds * 80 * chunk_bytes / cfg['nocRate']
        per_op = input_us / 2 + max(read_us, compute_us, sum_us / 2)
        one = run([1, 1])['globals'][-1]['ops']
        for id_ in IDS:
            o = next(x for x in one if x['id'] == id_)
            self.assertLess(abs(o['duration'] - per_op), 1e-12)
        pair = sum(next(x for x in one if x['id'] == i)['duration'] for i in IDS)
        self.assertLess(abs(pair - (input_us + max(2 * read_us, 2 * compute_us, sum_us))), 1e-12)
        for seqs, batches in ((5, 2), (9, 3)):
            o = next(x for x in run([1] * seqs)['globals'][-1]['ops'] if x['id'] == 'compressor_wkv')
            self.assertLess(abs(o['duration'] - batches * per_op), 1e-12)

    def test_solver_tunes_fused_family(self):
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

    def test_real_manifest_claims_c2a(self):
        real = build_manifest(131072)
        claims = families_in(real)[name]
        self.assertEqual([x['block']['id'] for x in claims['ops']], [2, 2, 8, 8, 14, 14])
        self.assertEqual([x['op']['id'] for x in claims['ops']], IDS * 3)
        r = evaluate_graph(default_config({'net': 'pypto'}), real,
                           {'ctx': [real['context']] * 4, 'W': 1, 'sync': 'strict',
                            'kernels': {name: family['seeds']({}, {'K': 144})}}, detail=True)
        self.assertTrue(r['feasible'], r['reasons'])
        pinned = [p for p in r['placements'] if p['block'] == 'L2' and p['scope'] == 'kernel']
        self.assertEqual([[p['id'], p['scope'], p['pinnedBy']] for p in pinned],
                         [['compressor_wkv', 'kernel', name], ['compressor_wgate', 'kernel', name]])
        self.assertEqual(r['capacity']['kernelWeightBytes'], 6 * 512 * 64 * 2)


if __name__ == '__main__':
    unittest.main()
