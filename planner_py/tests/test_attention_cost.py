"""可调 attention 的计价与容量（对应 test-attention-cost.mjs）。"""
import unittest

from planner_py.graphcost import evaluate_graph
from planner_py.manifest import build_manifest
from planner_py.params import default_config

manifest = build_manifest()
cfg = default_config({'net': 'pypto', 'coreMem': 300e6})
base = {'ctx': [manifest['context']] * 16, 'groups': [9] * 16, 'W': 2, 'sync': 'relaxed'}


def kernels(cores, block_rows):
    return {'sparse_attention': {'cores': cores, 'blockRows': block_rows}}


def run(plan, m=manifest):
    return evaluate_graph(cfg, m, plan, detail=True)


def rows(r, layer):
    return [o for o in r['layers'][layer]['ops'] if o['kind'] == 'sparse_attention']


class AttentionCostTest(unittest.TestCase):
    def test_loans_respect_wave_capacity(self):
        legacy = run(base)
        tuned = run(dict(base, kernels=kernels(18, 16)))
        alias = run(dict(base, attention={'cores': 18, 'blockRows': 16}))
        self.assertTrue(tuned['feasible'] and legacy['feasible'])
        self.assertEqual(alias['tpot'], tuned['tpot'])
        self.assertEqual(alias['capacity'], tuned['capacity'])
        self.assertEqual(alias['layout'], tuned['layout'])
        self.assertNotIn('attention', alias['plan'])
        self.assertEqual(alias['plan']['kernels'], kernels(18, 16))
        self.assertNotIn('kernelScratchBytes', legacy['capacity'])
        self.assertNotIn('kernels', legacy['layout'])
        self.assertEqual(tuned['layout']['groups'], legacy['layout']['groups'])
        groups = tuned['layout']['kernels']['sparse_attention']
        self.assertEqual(groups[:8], groups[8:])
        self.assertEqual(groups[0], {'start': 0, 'end': 18})
        self.assertEqual(groups[7], {'start': 126, 'end': 144})
        for o in rows(tuned, 20):
            k = o['kernel']
            self.assertEqual(k['activeCores'], 18)
            self.assertEqual([e - s for s, e in o['coreRanges']], [18] * 8)
            self.assertTrue(k['cacheNoCBytes'] > 0 and k['reductionBytes'] > 0)
            self.assertEqual(o['duration'], k['inputUs'] + k['queryRopeUs'] + k['scanUs'] + k['mergeUs'] + k['postUs'])
        for o in rows(tuned, 0):
            self.assertEqual(o['kernel']['activeCores'], 8)
            self.assertEqual([e - s for s, e in o['coreRanges']], [8] * 8)
        scratch = rows(tuned, 20)[0]['kernel']['scratchBytes']
        self.assertGreater(scratch, 0)
        self.assertEqual(tuned['capacity']['kernelScratchBytes'], scratch)
        for i in range(cfg['K']):
            self.assertEqual(tuned['capacity']['perCore'][i] - legacy['capacity']['perCore'][i], scratch)
        self.assertEqual(tuned['capacity']['peakCoreBytes'] - legacy['capacity']['peakCoreBytes'], scratch)
        self.assertFalse(run(dict(base, kernels=kernels(19, 16)))['feasible'])
        self.assertFalse(run(dict(base, kernels=kernels(1, 0)))['feasible'])
        self.assertFalse(run(dict(base, kernels=kernels(0, 32)))['feasible'])
        self.assertFalse(run(dict(base, kernels=[]))['feasible'])
        ghost = run(dict(base, kernels={'ghost': {}}))
        self.assertFalse(ghost['feasible'])
        self.assertRegex(ghost['reasons'][0], '未知的内核族 ghost')

    def test_raw_q_rotation_surrounds_scan(self):
        heads, rope_dim = manifest['config']['heads'], manifest['config']['ropeDim']
        rope_flops, traffic_bytes = 3 * heads * rope_dim, 4 * rope_dim * (heads + 1)
        rope_us = max(rope_flops / cfg['flops'], traffic_bytes / cfg['memRate'])
        reference = run(base)
        by_tiles = [run(dict(base, kernels=kernels(9, br))) for br in (16, 32)]
        for layer in (0, 2):
            for o in rows(reference, layer):
                prep = o['queryRope']
                self.assertEqual(prep['queryRopeTrafficBytes'], traffic_bytes)
                self.assertEqual(prep['queryRopeUs'], rope_us)
                self.assertEqual(prep['postUs'], rope_flops / cfg['flops'])
                self.assertEqual(o['duration'], prep['inputUs'] + prep['queryRopeUs'] + prep['scanUs'] + prep['postUs'])
            for r in by_tiles:
                for o in rows(r, layer):
                    k = o['kernel']
                    self.assertGreater(k['inputUs'], 0)
                    self.assertEqual(k['queryRopeTrafficBytes'], traffic_bytes)
                    self.assertEqual(k['queryRopeUs'], rope_us)
                    self.assertEqual(k['postUs'], rope_flops / cfg['flops'])
                    self.assertEqual(o['duration'], k['inputUs'] + k['queryRopeUs'] + k['scanUs'] + k['mergeUs'] + k['postUs'])
        self.assertGreater(rows(by_tiles[0], 2)[0]['kernel']['maxBlocks'], rows(by_tiles[1], 0)[0]['kernel']['maxBlocks'])

    def test_short_windows_and_scratch(self):
        small = build_manifest(1)
        plan = dict(base, ctx=[1] * 16, kernels=kernels(3, 32))
        r = run(plan, small)
        self.assertTrue(r['feasible'])
        self.assertEqual(r['layout']['kernels']['sparse_attention'][:2], [{'start': 0, 'end': 3}, {'start': 9, 'end': 12}])
        for o in rows(r, 0):
            k = o['kernel']
            self.assertEqual(k['activeCores'], 1)
            self.assertEqual(k['maxRows'], 1)
            self.assertEqual(k['reductionBytes'], 0)
            self.assertEqual(k['cacheNoCBytes'], 0)
            self.assertTrue(all(e == s + 1 for s, e in o['coreRanges']))
        legacy = run(dict(base, ctx=plan['ctx']), small)
        self.assertGreater(r['capacity']['peakCoreBytes'], legacy['capacity']['peakCoreBytes'])
        capacity = dict(cfg, coreMem=legacy['capacity']['peakCoreBytes'])
        full = evaluate_graph(capacity, small, plan)
        self.assertTrue(full['capacity']['indexSpill'] > legacy['capacity']['indexSpill'] or not full['feasible'])


if __name__ == '__main__':
    unittest.main()
