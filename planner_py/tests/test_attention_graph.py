"""RoPE 归属（对应 test-attention-graph.mjs）。"""
import unittest

from planner_py.manifest import build_manifest


class AttentionGraphTest(unittest.TestCase):
    def test_rotations_belong_to_their_producers(self):
        graph = build_manifest()
        c = graph['config']
        heads, head_dim, rope_dim, index_heads, index_dim = (c['heads'], c['headDim'], c['ropeDim'],
                                                            c['indexHeads'], c['indexDim'])
        query_width = heads * head_dim
        rotations = [e for e in graph['dependencies'] if e['from'] == 'input/rope_rows']
        for layer in graph['layers']:
            ops = {op['id']: op for op in layer['ops']}
            attention, window = ops['attention'], ops['window_publish']

            def angle_rows(id_):
                return [[e['ropeRow'], e['bytes']] for e in rotations if e['to'] == 'L' + str(layer['id']) + '/' + id_]
            token_row = [['compressed_token' if layer['ratio'] else 'base_token', 4 * rope_dim]]
            self.assertNotIn('q_rope', ops)
            self.assertEqual(angle_rows('wq_b'), [])
            self.assertEqual(ops['wq_b']['outputBytes'], 2 * query_width)
            self.assertEqual(next(e for e in attention['edges'] if e['from'] == 'wq_b'),
                             {'from': 'wq_b', 'bytes': 2 * query_width})
            self.assertEqual(angle_rows('attention'), token_row)
            self.assertEqual(attention['queryRopeFlops'], 3 * heads * rope_dim)
            self.assertEqual(attention['outputRopeFlops'], 3 * heads * rope_dim)
            self.assertEqual(attention['flops'], (4 * query_width + 5 * heads) *
                             (attention['windowRows'] + attention['compressedRows'])
                             + attention['queryRopeFlops'] + attention['outputRopeFlops'])
            self.assertEqual(window['deps'], ['wkv'])
            self.assertEqual(angle_rows('window_publish'), token_row)
            self.assertEqual(window['flops'], 7 * head_dim + 3 * rope_dim)
            if 'index_query' in ops:
                index = ops['index_query']
                self.assertEqual(index['deps'], ['index_wq_b'])
                self.assertEqual(angle_rows('index_query'), token_row)
                self.assertEqual(index['flops'], 3 * index_heads * (rope_dim + index_dim))
            if 'compressed_publish' in ops:
                cache_row = [['c2a_pair_start', 4 * rope_dim]] if layer['ratio'] == 2 else token_row
                self.assertEqual(angle_rows('compressed_publish'), cache_row)
                self.assertEqual(angle_rows('index_publish'), cache_row)


if __name__ == '__main__':
    unittest.main()
