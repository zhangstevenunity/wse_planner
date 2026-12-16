"""内核搜索覆盖声明的网格（对应 test-attention-search.mjs）。"""
import json
import unittest

from planner_py.attention_kernel import ATTENTION_BLOCK_ROWS
from planner_py.graphcost import evaluate_graph
from planner_py.graphsolve import solve_graph
from planner_py.manifest import build_manifest
from planner_py.params import default_config


class AttentionSearchTest(unittest.TestCase):
    def test_kernel_search_covers_grid(self):
        cfg = default_config({'K': 12, 'coresPerRegion': 3, 'coreMem': 3e9})
        manifest = build_manifest(256)
        scenario = {'ctx': [256] * 4, 'groups': [3, 3, 3, 3]}
        options = {'maxEvaluations': 1, 'maxWaves': 2, 'scheduleTrials': 0}
        previous = solve_graph(cfg, manifest, scenario, dict(options, attentionTuning=False))
        tuned = solve_graph(cfg, manifest, scenario, options)
        self.assertTrue(tuned['feasible'])
        self.assertEqual(tuned['stages']['scheduled']['tpot'], previous['best']['tpot'])
        self.assertEqual(tuned['stages']['scheduled']['peakCoreBytes'], previous['best']['capacity']['peakCoreBytes'])
        self.assertNotIn('kernels', previous['best']['plan'])
        stat = tuned['search']['kernels']
        self.assertEqual(stat['families'], ['sparse_attention'])
        self.assertEqual(stat['screen'], 'aggregate')
        self.assertGreaterEqual(stat['candidates'], 36)
        self.assertEqual({g['W'] for g in stat['grids']}, {1, 2})
        self.assertTrue(all(g['families']['sparse_attention'] == (3 if g['W'] == 1 else 6) * len(ATTENTION_BLOCK_ROWS)
                            for g in stat['grids']))
        self.assertEqual(tuned['stages']['kernelReference']['plan']['kernels']['sparse_attention'],
                         {'cores': 3, 'blockRows': 32})
        self.assertLessEqual(tuned['best']['tpot'], tuned['stages']['kernelReference']['tpot'])
        for cores in range(1, 4):
            for br in ATTENTION_BLOCK_ROWS:
                r = evaluate_graph(cfg, manifest, dict(previous['best']['plan'],
                                                       kernels={'sparse_attention': {'cores': cores, 'blockRows': br}}))
                if r['feasible']:
                    self.assertLessEqual(tuned['best']['tpot'], r['tpot'])
        for grid in [g for g in stat['grids'] if g['W'] == 2]:
            for cores in range(4, 7):
                for br in ATTENTION_BLOCK_ROWS:
                    r = evaluate_graph(cfg, manifest, dict(previous['best']['plan'], W=2, sync='relaxed',
                                                           slotMode=grid['slotMode'],
                                                           kernels={'sparse_attention': {'cores': cores, 'blockRows': br}}))
                    self.assertTrue(r['feasible'])
                    self.assertLessEqual(tuned['best']['tpot'], r['tpot'])
        self.assertGreater(stat['placementRecheck']['evaluations'], 0)
        self.assertLessEqual(tuned['stages']['kernelRefined']['tpot'], tuned['stages']['kernelTuned']['tpot'])
        replay = evaluate_graph(cfg, manifest, json.loads(json.dumps(tuned['best']['plan'])))
        self.assertEqual(replay['tpot'], tuned['best']['tpot'])
        self.assertEqual(replay['capacity']['peakCoreBytes'], tuned['best']['capacity']['peakCoreBytes'])


if __name__ == '__main__':
    unittest.main()
