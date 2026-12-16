"""逐算子图的回归测试（对应 test-graph.mjs）。

JS 版通过 model.evaluate / solve.solve 在 net='pypto' 时转交图求解器，这里直接调用
evaluate_graph / solve_graph（纸面汇总层未移植）。
"""
import copy
import json
import math
import unittest

from planner_py.manifest import build_manifest, upstream as source
from planner_py.params import default_config
from planner_py.graphcost import evaluate_graph
from planner_py.graphsolve import solve_graph, solve_graph_batches
from planner_py.sync import fix_parts, jitter, wait_set

m = build_manifest()
blocks = [m['input'], *m['layers'], m['output']]
config = default_config({'net': 'pypto'})
scenario = {'ctx': [m['context']] * 4}


def named(b):
    return 'L' + str(b['id']) if isinstance(b['id'], int) and not isinstance(b['id'], bool) else b['id']


def tensor(b, id_):
    return next((t for t in b['tensors'] if t['id'] == id_), None)


def op_of(b, id_):
    return next(o for o in b['ops'] if o['id'] == id_)


s4_cuts = {id_: {'scope': scope, 'axis': axis} for id_, scope, axis in [
    ('hc_attn_fn', 'all', 'input'), ('hc_ffn_fn', 'all', 'input'),
    ('q_norm_weight', 'shared', 'output'), ('wq_a', 'shared', 'output'),
    ('index_wq_b', 'shared', 'output'), ('index_weights_proj', 'shared', 'input'),
    ('wkv', 'routed', 'output'),
]}


class GraphTests(unittest.TestCase):
    def test_source_mode_schedule_and_context_boundary(self):
        ids = lambda pred: [l['id'] for l in m['layers'] if pred(l)]
        self.assertEqual(ids(lambda l: l['cacheBytes']['history'] > 0), source['flash']['kv_source_layer_ids'])
        self.assertEqual(ids(lambda l: l['cacheBytes']['index'] > 0), source['flash']['kv_source_layer_ids'])
        self.assertEqual(ids(lambda l: tensor(l, 'index_wq_b')), source['flash']['index_source_layer_ids'])
        self.assertEqual(ids(lambda l: tensor(l, 'engram_payload')), source['flash']['engram_layer_ids'])
        self.assertEqual([l['ratio'] for l in m['layers']], source['flash']['compress_ratios'])
        self.assertEqual(m['layers'][25]['cacheRefs']['indexKeyOwner'], 20)
        self.assertEqual(m['layers'][25]['cacheRefs']['selectionOwner'], 24)
        rows = (131072 // 2) * 3 + 131072
        self.assertEqual(sum(l['cacheBytes']['history'] for l in m['layers']),
                         rows * source['constants']['COMPRESSED_CACHE_BYTES'])
        self.assertEqual(sum(l['cacheBytes']['index'] for l in m['layers']), rows * (64 + 4))
        short = build_manifest(1)
        self.assertIs(op_of(short['layers'][2], 'compressed_publish')['publishes'], False)
        self.assertEqual(op_of(short['layers'][0], 'attention')['windowRows'], 1)
        with self.assertRaises(ValueError):
            build_manifest(source['flash']['max_position_embeddings'] + 1)

    def test_quantized_qkv_abi(self):
        qkv = source['signatures']['qkv_proj_rope.py/qkv_test']
        mc = m['config']
        for layer in m['layers']:
            for id_ in ['wq_a', 'wq_b', 'wkv']:
                for name in [id_, id_ + '_scale']:
                    self.assertEqual(tensor(layer, name)['shape'], qkv[name]['shape'])
                self.assertEqual(tensor(layer, id_ + '_scale')['shardWith'], id_)
            q, head, d = mc['qLora'], mc['headDim'], mc['hidden']
            idx = mc['indexHeads'] * mc['indexDim'] if tensor(layer, 'index_wq_b') else 0
            want = (q + head) * (d + d / 32) + (mc['heads'] * head + idx) * (q + q / 32) + 2 * q
            self.assertEqual(sum(t['bytes'] for t in layer['tensors'] if t.get('packedBank')), want)
            self.assertEqual(tensor(layer, 'routed_w1')['copies'], mc['experts'])
        a, b = source['flash']['engram_num_embeddings']
        self.assertEqual(sum(tensor(m['layers'][i], 'engram_payload')['bytes']
                             + tensor(m['layers'][i], 'engram_scales')['bytes'] for i in (1, 14)), (a + b) * 264)

    def test_weights_reachable_and_edges_ordered(self):
        ops = set()
        for b in blocks:
            name = named(b)
            weights = {t['id'] for t in b['tensors']}
            used = set()
            self.assertEqual(len(weights), len(b['tensors']))
            for o in b['ops']:
                for e in o['edges']:
                    self.assertIn(name + '/' + e['from'], ops)
                    self.assertGreaterEqual(e['bytes'], 0)
                for e in m['dependencies']:
                    if e['to'] == name + '/' + o['id']:
                        self.assertIn(e['from'], ops)
                for w in o['weights']:
                    self.assertIn(w, weights)
                    used.add(w)
                self.assertTrue(math.isfinite(o['flops']) and o['flops'] >= 0)
                self.assertNotIn(name + '/' + o['id'], ops)
                ops.add(name + '/' + o['id'])
            self.assertEqual(len(used), len(weights))
        for e in m['dependencies']:
            self.assertIn(e['to'], ops)

    def test_scheduled_waves_respect_edges_and_replay(self):
        r = solve_graph(config, m, scenario, {'maxEvaluations': 24})
        self.assertTrue(r['feasible'] and r['best']['tpot'] <= r['baseline']['tpot'])
        altered = {**config, 'model': {}}
        again = evaluate_graph(altered, m, r['best']['plan'], True)
        self.assertEqual(again['tpot'], r['best']['tpot'])
        self.assertEqual(again['throughput'], 1e6 * len(scenario['ctx']) / again['tpot'])
        self.assertEqual(len(again['placements']), sum(len(b['tensors']) for b in blocks))
        self.assertEqual(len(again['layers']), len(m['layers']))
        self.assertLessEqual(again['capacity']['peakCoreBytes'], config['coreMem'])
        times = {}
        for b in [*again['globals'], *again['layers']]:
            for o in b['ops']:
                self.assertTrue(o['endUs'] >= o['startUs'] >= 0 and o['endUs'] <= again['tpot'])
                times[f"{o['wave']}:{b['block']}/{o['id']}"] = o
        for w in range(again['plan']['W']):
            def check(a, b):
                self.assertLessEqual(times[f'{w}:{a}']['endUs'], times[f'{w}:{b}']['startUs'] + 1e-9)
            for e in m['dependencies']:
                check(e['from'], e['to'])
            for b in blocks:
                for op in b['ops']:
                    for e in op['edges']:
                        check(named(b) + '/' + e['from'], named(b) + '/' + op['id'])

    def test_impossible_storage_budget(self):
        r = solve_graph({**config, 'coreMem': 1}, m, scenario, {'maxEvaluations': 2})
        self.assertIsNone(r['best'])
        self.assertTrue(r['reasons'] and r['closestInfeasible']['capacity']['excessBytes'] > 0)

    def check_trace(self, result):
        plan = result['plan']
        times, calendars = {}, {}
        tol = 1e-8

        def close(a, b):
            self.assertLessEqual(abs(a - b), tol, f'{a} != {b}')

        def after(start, end):
            self.assertGreaterEqual(start, end - tol, f'{start} < {end}')

        def add_task(row):
            s, e = row['startUs'], row['endUs']
            self.assertTrue(math.isfinite(s) and math.isfinite(e) and s >= 0 and e >= s)
            res = list(row['ports'])
            for lo, hi in row['coreRanges']:
                self.assertTrue(float(lo).is_integer() and float(hi).is_integer() and 0 <= lo < hi <= config['K'])
                res.extend(range(int(lo), int(hi)))
            self.assertEqual(len(set(res)), len(res))
            if e == s:
                return
            for r_ in res:
                calendars.setdefault(r_, []).append(row)

        wave_ends = [0] * plan['W']
        fx = fix_parts(config)
        traces = [result['globals'][0], *result['layers'], result['globals'][1]]
        for i, block in enumerate(traces):
            layer = 0 < i < len(traces) - 1
            self.assertEqual(len(block['ops']), len(blocks[i]['ops']) * plan['W'])
            self.assertEqual(len(block['boundaries']), plan['W'])
            for bd in block['boundaries']:
                wave, head, tail = bd['wave'], bd['head'], bd['tail']
                after(head['startUs'], wave_ends[wave])
                add_task(head)
                add_task(tail)
                self.assertEqual(head['ports'], [])
                self.assertEqual(tail['ports'], [])
                self.assertEqual(tail['coreRanges'], [])
                n_ctx = len(plan['ctx'])
                n = (wave + 1) * n_ctx // plan['W'] - wave * n_ctx // plan['W']
                close(head['endUs'] - head['startUs'], fx['busy'] if layer else 0)
                close(tail['endUs'] - tail['startUs'], fx['net'] + jitter(config, wait_set(config, n)) if layer else 0)
                occupied = sum(hi - lo for lo, hi in head['coreRanges'])
                self.assertEqual(occupied, config['K'] if layer and config['busyScope'] != 'none' else 0)
                after(tail['startUs'], head['endUs'])
                wave_ends[wave] = tail['endUs']
                for op in (o for o in block['ops'] if o['wave'] == wave):
                    id_ = f"{wave}:{block['block']}/{op['id']}"
                    self.assertNotIn(id_, times)
                    times[id_] = op
                    after(op['startUs'], head['endUs'])
                    after(tail['startUs'], op['endUs'])
                    close(op['endUs'] - op['startUs'], op['duration'])
                    self.assertEqual(len(op['coreRanges']) > 0, op['scope'] != 'host')
                    ports = [p for p in ['shared', 'cold', 'dispatch', 'combine'] if (op.get(p + 'Us') or 0) > 0]
                    self.assertEqual(sorted(op['ports']), sorted(ports))
                    add_task(op)
        close(result['tpot'], max(wave_ends))
        for wave in range(plan['W']):
            def edge(a, b):
                after(times[f'{wave}:{b}']['startUs'], times[f'{wave}:{a}']['endUs'])
            for e in m['dependencies']:
                edge(e['from'], e['to'])
            for b in blocks:
                for op in b['ops']:
                    for e in op['edges']:
                        edge(named(b) + '/' + e['from'], named(b) + '/' + op['id'])
        for rows in calendars.values():
            rows.sort(key=lambda r_: r_['startUs'])
            for i in range(1, len(rows)):
                after(rows[i]['startUs'], rows[i - 1]['endUs'])

    def test_replay_layout_and_s16_schedule_improvement(self):
        original = {**scenario, 'groups': [36] * 4, 'placements': s4_cuts, 'slotMode': 'equal',
                    'sync': 'relaxed', 'W': 1}
        s4 = evaluate_graph(config, m, original)
        self.assertEqual(s4['tpot'], 814.2260415999677)
        self.assertEqual(s4['capacity']['peakCoreBytes'], 115852295)
        transferred = {**original, 'ctx': [m['context']] * 16, 'groups': [9] * 16, 'W': 3}
        fixed = evaluate_graph(config, m, transferred)
        self.assertEqual(fixed['tpot'], 1606.7783232070728)
        self.assertEqual(fixed['capacity']['peakCoreBytes'], 117942620)
        self.assertEqual(fixed['capacity']['indexSpill'], 0)
        best = evaluate_graph(config, m, {**transferred, 'schedule': {'policy': 'search', 'trials': 200}}, True)
        self.assertTrue(best['feasible'] and best['tpot'] <= 1596.465650 and best['tpot'] < fixed['tpot'])
        self.assertEqual(best['capacity']['peakCoreBytes'], fixed['capacity']['peakCoreBytes'])
        self.check_trace(best)
        replay_plan = json.loads(json.dumps(best['plan']))
        self.assertEqual(evaluate_graph(config, m, replay_plan)['tpot'], best['tpot'])
        replay = evaluate_graph(config, m, replay_plan, True)
        self.assertEqual(replay['layers'], best['layers'])
        self.assertEqual(replay['globals'], best['globals'])

    def test_batch_donors_transfer_cuts_only(self):
        four = {**scenario, 'groups': [36] * 4}
        sixteen = {'ctx': [m['context']] * 16, 'groups': [9] * 16}
        options = {'maxEvaluations': 1, 'scheduleTrials': 0, 'seedPlans': [{
            'sourceBatchSize': 4,
            'plan': {**four, 'placements': s4_cuts, 'sync': 'strict', 'slotMode': 'equal', 'W': 1}}]}
        small, large = solve_graph_batches(config, m, [four, sixteen], options)
        r_large, r_small = solve_graph_batches(config, m, [sixteen, four], options)
        self.assertEqual(large['stages'], r_large['stages'])
        self.assertEqual(small['stages'], r_small['stages'])
        st = large['stages']
        ind, tr, sch = st['independent'], st['transferred'], st['scheduled']
        self.assertEqual(tr['donorS'], 4)
        self.assertLess(tr['tpot'], ind['tpot'])
        self.assertEqual(tr['plan']['ctx'], sixteen['ctx'])
        self.assertEqual(tr['plan']['groups'], sixteen['groups'])
        self.assertEqual(tr['plan']['W'], 2)
        self.assertEqual(tr['tpot'], sch['tpot'])
        for stage in (ind, tr, sch):
            r = evaluate_graph(config, m, stage['plan'])
            self.assertTrue(r['feasible'])
            self.assertEqual(stage['tpot'], r['tpot'])
            self.assertEqual(stage['peakCoreBytes'], r['capacity']['peakCoreBytes'])
            self.assertEqual(stage['indexSpill'], r['capacity']['indexSpill'])

    def test_solitary_target_and_infeasible_donor(self):
        single, = solve_graph_batches(config, m, [scenario], {'maxEvaluations': 1, 'scheduleTrials': 0})
        self.assertIsNone(single['stages']['transferred']['donorS'])
        self.assertEqual(single['stages']['transferred']['tpot'], single['stages']['independent']['tpot'])
        bad, _ = solve_graph_batches(config, m, [{'ctx': [m['context'] - 1]}, scenario],
                                     {'maxEvaluations': 1, 'scheduleTrials': 0})
        self.assertIsNone(bad['best'])
        for stage in bad['stages'].values():
            self.assertIs(stage['feasible'], False)
            self.assertIsNone(stage['plan'])
            self.assertIsNone(stage['tpot'])

    def test_rejects_invalid_policies_and_donors(self):
        for schedule in [{'policy': 'unknown'}, {'policy': 'search', 'trials': -1},
                         {'policy': 'priority', 'trial': 2, 'seed': -1}]:
            self.assertIs(evaluate_graph(config, m, {**scenario, 'schedule': schedule})['feasible'], False)
        with self.assertRaises(ValueError):  # JS: RangeError
            solve_graph_batches(config, m, [scenario], {'scheduleTrials': -1})
        with self.assertRaises(TypeError):
            solve_graph_batches(config, m, [scenario], {
                'seedPlans': [{'sourceBatchSize': 16, 'plan': {'placements': {'wq_a': {'scope': 'all'}}}}]})


if __name__ == '__main__':
    unittest.main()
