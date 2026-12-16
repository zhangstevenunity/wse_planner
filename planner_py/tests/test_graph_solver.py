"""通用 DAG 求解器（对应 test-graph-solver.mjs）。"""
import copy
import json
import math
import unittest

from planner_py.params import default_config
from planner_py.manifest import build_manifest
from planner_py.graphcost import tensor_domains, evaluate_graph
from planner_py.graphsolve import solve_graph
from planner_py.graphattention import parallel_attention_work
from planner_py.attention_kernel import attention_work

cfg = default_config({'K': 8, 'coresPerRegion': 4, 'coreMem': 4e9})
fast = {'maxEvaluations': 24, 'maxWaves': 2, 'scheduleTrials': 0, 'kernelRefineEvaluations': 4}


def empty(id_):
    return {'id': id_, 'ops': [], 'tensors': []}


def graph():
    t = {'id': 'weight', 'bytes': 512, 'shape': [16, 16], 'dtype': 'bf16', 'scope': 'dense',
         'axes': ['output', 'input'], 'dims': {'input': 16, 'output': 16}, 'grain': {'input': 4, 'output': 1}}
    op = {'id': 'project', 'kind': 'matmul', 'scope': 'dense', 'weights': [t['id']], 'edges': [],
          'flops': 512, 'inputBytes': 32, 'outputBytes': 32, 'access': []}
    return {'context': 1, 'config': {'experts': 1, 'topE': 1}, 'dependencies': [],
            'input': empty('input'), 'layers': [{'id': 0, 'ops': [op], 'tensors': [t], 'cacheBytes': {'window': 80}}],
            'output': empty('output')}


def roundtrip(plan):
    return json.loads(json.dumps(plan))


class GraphSolverTest(unittest.TestCase):
    def test_annotations_restrict_placement(self):
        m = graph()
        layer = m['layers'][0]
        layer['tensors'][0]['scopes'] = ['shared', 'routed']
        layer['ops'][0]['split'] = {'axes': ['input'], 'scopes': ['all', 'shared']}
        original = copy.deepcopy(m)
        only = {'scope': 'shared', 'axis': 'input'}
        self.assertEqual(tensor_domains(m), [{'id': 'weight', 'choices': [only]}])
        r = solve_graph(cfg, m, {'ctx': [1, 1, 1, 1]}, fast)
        self.assertTrue(r['feasible'])
        self.assertEqual(r['best']['placements'][0]['axis'], 'input')
        self.assertEqual(r['best']['placements'][0]['scope'], 'shared')
        self.assertEqual(r['search']['groupCounts'], [4, 2])
        self.assertEqual(m, original)
        invalid = {'ctx': [1], 'placements': {'weight': {'scope': 'all', 'axis': 'input'}}}
        self.assertFalse(evaluate_graph(cfg, m, invalid)['feasible'])

    def test_invalid_annotations_fail_before_search(self):
        def drop(key, where):
            return lambda l: l[where][0].pop(key)
        edits = [
            (drop('axes', 'tensors'), 'scope/axes'),
            (lambda l: l['tensors'][0]['grain'].__setitem__('input', 0), 'grain'),
            (lambda l: l['tensors'][0].__setitem__('bytes', math.nan), 'bytes'),
            (drop('scope', 'ops'), 'scope'),
            (lambda l: l['ops'][0].__setitem__('flops', -1), 'flops'),
            (lambda l: l['ops'][0].__setitem__('split', {'axes': ['head_dim']}), '合法切分'),
            (lambda l: l['ops'][0]['edges'].append({'from': 'project', 'bytes': 0}), '上游'),
        ]
        for edit, reason in edits:
            m = graph()
            edit(m['layers'][0])
            with self.assertRaisesRegex(Exception, reason):
                solve_graph(cfg, m, {'ctx': [1]}, fast)
        m = graph()
        m['dependencies'].append({'from': 'L0/project', 'to': 'L0/project', 'bytes': 0})
        with self.assertRaisesRegex(Exception, '上游'):
            tensor_domains(m)

    def test_independent_layer_coordinates(self):
        m = graph()
        m['layers'].append(dict(copy.deepcopy(m['layers'][0]), id=1))
        m['layers'][1]['ops'][0]['split'] = {'axes': ['input']}
        self.assertEqual([d['id'] for d in tensor_domains(m)], ['L0/weight', 'L1/weight'])
        r = solve_graph(cfg, m, {'ctx': [1]}, fast)
        self.assertTrue(r['feasible'])
        self.assertEqual(r['best']['placements'][-1]['axis'], 'input')
        self.assertFalse(evaluate_graph(cfg, m, {'ctx': [1], 'placements': {
            'weight': {'scope': 'all', 'axis': 'output'}}})['feasible'])

    def test_reused_homes(self):
        m = graph()
        plan = {'ctx': [1] * 5, 'W': 2, 'sync': 'relaxed', 'groupMode': 'wave-shared', 'groups': [3, 3, 2]}
        r = evaluate_graph(cfg, m, plan, detail=True)
        self.assertTrue(r['feasible'])
        self.assertEqual(r['layout']['groupCount'], 3)
        self.assertEqual([g['start'] for g in r['layout']['groups']], [0, 3, 0, 3, 6])
        self.assertEqual(sum(r['capacity']['perCore']), 8 * cfg['reserveMem'] + 512 + 5 * 80)
        self.assertFalse(evaluate_graph(cfg, m, dict(plan, groups=[4, 4]))['feasible'])
        too_many = {'ctx': [1] * 10}
        self.assertFalse(solve_graph(cfg, m, too_many, dict(fast, maxWaves=1))['feasible'])
        solved = solve_graph(cfg, m, too_many, fast)
        self.assertTrue(solved['feasible'])
        self.assertEqual(solved['best']['plan']['W'], 2)
        self.assertEqual(solved['best']['layout']['groupCount'], 5)
        self.assertEqual(evaluate_graph(cfg, m, roundtrip(solved['best']['plan']))['tpot'], solved['best']['tpot'])

    def test_head_and_dimension_shards(self):
        shape = {'windowRows': 9, 'compressedRows': 10, 'blockRows': 4, 'cores': 12,
                 'heads': 8, 'headDim': 16, 'queryRopeDim': 4}
        baseline, original = attention_work(**shape), parallel_attention_work(shape)
        for key in ('activeCores', 'reductionBytes', 'mergeRounds', 'scratchBytes', 'localFlops'):
            self.assertEqual(original[key], baseline[key])
        heads = parallel_attention_work(dict(shape, headParts=2))
        self.assertEqual(heads['qkReductionBytes'], 0)
        self.assertEqual(heads['localHeads'], 4)
        self.assertEqual(heads['activeCores'], 12)
        self.assertEqual(heads['mergeRounds'], 3)
        r = parallel_attention_work(dict(shape, headParts=2, dimParts=2))
        self.assertEqual(r['activeRows'], 3)
        self.assertEqual(r['localDim'], 8)
        self.assertEqual(r['qkRounds'], 1)
        self.assertEqual(r['qkReductionBytes'], 4 * 4 * 8)
        self.assertEqual([[w['headStart'], w['dimStart'], w['ropeDim']] for w in r['workers'][:4]],
                         [[0, 0, 0], [0, 8, 4], [4, 0, 0], [4, 8, 4]])
        self.assertEqual(r['rowReductionBytes'], 2 * (4 * 4 * 10 + 2 * 4 * 8))
        self.assertEqual(r['gatherBytes'], 2 * 4 * 8 * 3)
        self.assertEqual(r['reductionBytes'], r['rowReductionBytes'] + r['qkReductionBytes'] + r['gatherBytes'])
        self.assertEqual(r['scratchBytes'], 4 * (4 * 10 + 4 * 9 + 4))
        with self.assertRaisesRegex(ValueError, 'headParts'):
            parallel_attention_work(dict(shape, headParts=3))
        with self.assertRaisesRegex(ValueError, 'cores'):
            parallel_attention_work(dict(shape, dimParts=8))

    def test_real_fa_prices_cross_region_qk(self):
        m = build_manifest(160)

        def run(head_parts, dim_parts, cores_per_region=4):
            return evaluate_graph(dict(cfg, coresPerRegion=cores_per_region), m, {
                'ctx': [160], 'kernels': {'sparse_attention': {'cores': 8, 'blockRows': 16,
                                                               'headParts': head_parts, 'dimParts': dim_parts}}},
                detail=True)

        def attention(r):
            return next(o for o in r['layers'][2]['ops'] if o['id'] == 'attention')
        row, head = attention(run(1, 1)), attention(run(2, 1))
        mixed = run(2, 2)
        k = attention(mixed)['kernel']
        self.assertEqual(mixed['estimateOnlyKernels'], ['sparse_attention'])
        self.assertEqual(head['kernel']['qkUs'], 0)
        self.assertEqual(head['sharedUs'], 2 * row['sharedUs'])
        self.assertEqual(attention(mixed)['sharedUs'], head['sharedUs'])
        self.assertTrue(head['kernel']['inputBytes'] > k['inputBytes'] > row['kernel']['inputBytes'] / 4)
        self.assertEqual(k['qkRegionUs'], 0)
        self.assertTrue(k['qkUs'] > 0 and k['gatherUs'] > 0)
        self.assertGreater(attention(run(2, 2, 1))['kernel']['qkRegionUs'], 0)
        self.assertFalse(run(3, 1)['feasible'])
        self.assertFalse(run(1, 0)['feasible'])
        self.assertFalse(run(4, 4)['feasible'])

    def test_solver_searches_fa_partitions(self):
        full = build_manifest(8)
        m = dict(full, layers=full['layers'][:1], output=empty('output'),
                 dependencies=[e for e in full['dependencies'] if e['to'].startswith('L0/')])
        scenario = {'ctx': [8, 8]}
        r = solve_graph(cfg, m, scenario, fast)
        rows = solve_graph(cfg, m, scenario, dict(fast, kernelRefinements=False))
        self.assertTrue(r['feasible'] and rows['feasible'])
        self.assertTrue(all(g['refinements']['sparse_attention'] > 0 for g in r['search']['kernels']['grids']))
        self.assertLessEqual(r['best']['tpot'], rows['best']['tpot'])
        self.assertGreater(r['best']['plan']['kernels']['sparse_attention'].get('headParts', 1), 1)
        replay = evaluate_graph(cfg, m, roundtrip(r['best']['plan']))
        self.assertEqual(replay['tpot'], r['best']['tpot'])
        self.assertEqual(replay['capacity']['peakCoreBytes'], r['best']['capacity']['peakCoreBytes'])

    def test_pure_dense_dag(self):
        m = graph()
        m['config'] = {}
        layer = m['layers'][0]
        layer['cacheTensors'] = [{'id': 'window', 'owner': 0, 'tier': 'window', 'bytes': 80}]
        wrong = copy.deepcopy(m)
        wrong['layers'][0]['cacheTensors'][0]['bytes'] += 1
        with self.assertRaisesRegex(Exception, 'cacheBytes.window'):
            tensor_domains(wrong)
        del layer['cacheBytes']
        r = solve_graph(cfg, m, {'ctx': [1, 1]}, fast)
        self.assertTrue(r['feasible'])
        self.assertEqual(r['best']['capacity']['cacheBytes']['window'], 160)
        self.assertEqual([c['scope'] for c in tensor_domains(m)[0]['choices']], ['all', 'all'])

    def test_split_validation(self):
        m = build_manifest(1)

        def run(dim_parts):
            return evaluate_graph(dict(cfg, K=64), m, {'ctx': [1], 'kernels': {
                'sparse_attention': {'cores': 64, 'blockRows': 16, 'dimParts': dim_parts}}})
        self.assertRegex(run(32)['reasons'][0], '量化组')
        self.assertTrue(run(16)['feasible'])
        self.assertTrue(all(c['axis'] in ('input', 'output', 'none') for d in tensor_domains(m) for c in d['choices']))
        self.assertFalse(any(d['id'] == 'attn_sink' for d in tensor_domains(m)))


if __name__ == '__main__':
    unittest.main()
