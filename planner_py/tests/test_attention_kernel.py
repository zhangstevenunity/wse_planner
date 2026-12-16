"""attention-kernel.mjs 数值参考与工作量模型（对应 test-attention-kernel.mjs）。"""
import math
import unittest

from planner_py.attention_kernel import ATTENTION_BLOCK_ROWS, attention_work, run_attention_kernel


def dense_context(x):
    """整行打分再做一次高精度 softmax；与 tile/worker/归约树逻辑完全无关。"""
    hd = x['headDim']
    q, window, compressed = x['query'], x['window'], x['compressed']
    rows = ([list(window[i * hd:(i + 1) * hd]) for i in x['windowIndices'] if i >= 0] +
            [list(compressed[i * hd:(i + 1) * hd]) for i in x['selected'] if i >= 0])
    out = []
    for h in range(len(q) // hd):
        scores = [sum(v * q[h * hd + d] for d, v in enumerate(row)) * x['scale'] for row in rows]
        maximum = max([x['sink'][h]] + scores)
        weights = [math.exp(s - maximum) for s in scores]
        z = sum(weights) + math.exp(x['sink'][h] - maximum)
        for d in range(hd):
            out.append(sum(weights[i] * row[d] for i, row in enumerate(rows)) / z)
    return out


def f32(values):
    from array import array
    return array('f', values)


class AttentionKernelTest(unittest.TestCase):
    def test_block_cyclic_schedule(self):
        work = attention_work(windowRows=9, compressedRows=10, cores=3, blockRows=4, heads=2, headDim=8)
        self.assertEqual([[w['windowRows'], w['compressedRows'], w['blocks']] for w in work['workers']],
                         [[4, 4, 2], [4, 4, 2], [1, 2, 2]])
        self.assertEqual(work['maxRows'], 8)
        self.assertEqual(work['totalBlocks'], 6)
        self.assertEqual(work['scratchBytes'], 4 * (2 * 10 + 4 * 9))
        self.assertLess(work['workers'][2]['scratchBytes'], work['scratchBytes'])
        self.assertEqual(work['mergeRounds'], 2)
        self.assertEqual(work['reductionBytes'], 2 * (4 * 2 * 10 + 2 * 2 * 8))
        tiny = attention_work(windowRows=1, compressedRows=0, cores=9, blockRows=128, heads=2, headDim=8)
        self.assertEqual(tiny['activeCores'], 1)
        self.assertEqual(tiny['reductionBytes'], 0)
        self.assertEqual(tiny['scratchBytes'], 4 * (2 * 10 + 9))

    def test_all_block_sizes_agree_with_dense(self):
        hd, heads = 8, 3
        x = {
            'headDim': hd,
            'query': f32([3 * math.sin(3 * i + 1) for i in range(heads * hd)]),
            'window': f32([math.sin(i * .123) for i in range(141 * hd)]),
            'windowIndices': [(137 - i) if i % 10 else -1 for i in range(123)],
            'compressed': f32([2 * math.cos(i * .21) for i in range(159 * hd)]),
            'selected': [((i + 1) * 7) % 159 if i % 9 else -1 for i in range(151)],
            'sink': [1, 8, -math.inf], 'scale': 1 / math.sqrt(hd),
        }
        want = dense_context(x)
        for cores in (1, 2, 3, 9, 36):
            for block_rows in ATTENTION_BLOCK_ROWS:
                got = run_attention_kernel(x, {'cores': cores, 'blockRows': block_rows})
                for i, w in enumerate(want):
                    self.assertLessEqual(abs(got[i] - w), .004 * abs(w) + 2e-6,
                                         f'cores={cores} blockRows={block_rows} output={i}')

    def test_sink_counted_once(self):
        x = {'query': [1], 'headDim': 1, 'window': [1000, 1000, 1000], 'sink': [1000]}
        for cores in (1, 3, 9):
            self.assertEqual(run_attention_kernel(x, {'cores': cores, 'blockRows': 1})[0], 752)
        self.assertEqual(list(run_attention_kernel(dict(x, windowIndices=[-1, -1]), {'cores': 9, 'blockRows': 2})), [0])
        self.assertEqual(list(run_attention_kernel(dict(x, sink=[-math.inf], window=[]),
                                                   {'cores': 9, 'blockRows': 2})), [0])
        with self.assertRaisesRegex(ValueError, 'index'):
            run_attention_kernel(dict(x, windowIndices=[3]), {'cores': 1, 'blockRows': 1})
        with self.assertRaisesRegex(ValueError, 'cores'):
            run_attention_kernel(x, {'cores': 0, 'blockRows': 1})

    def test_raw_q_rotation(self):
        t = math.sqrt(0.5)
        x = {
            'headDim': 6, 'query': [2, -1, 2, 3, 1, 0, -1, 3, -2, 5, 0, 1],
            'rope': {'cos': [0, t], 'sin': [1, t]}, 'sink': [0, .4], 'scale': .5,
            'window': f32([math.cos(.79 * i) for i in range(9 * 6)]),
            'compressed': f32([math.sin(.55 * i) for i in range(4 * 6)]),
            'selected': [3, 0, 2], 'windowIndices': [8, 5, 3, 1, 0],
        }
        pre = dict(x, rope=None, query=[2, -1, -3, 2, .70703125, .70703125, -1, 3, -5, -2, -.70703125, .70703125])
        expected = dense_context(pre)
        for cores in (1, 3, 6):
            config = {'cores': cores, 'blockRows': 2}
            got = run_attention_kernel(x, config)
            self.assertEqual(list(got), list(run_attention_kernel(pre, config)))
            self.assertNotEqual(list(got), list(run_attention_kernel(dict(x, rope=None), config)))
            for i, e in enumerate(expected):
                self.assertLessEqual(abs(got[i] - e), .004 * abs(e) + 2e-6)
        config = {'cores': 8, 'blockRows': 16}
        sensitive = {'headDim': 2, 'query': [1, 0], 'window': [1, 0], 'scale': 1000,
                     'sink': [707.03125], 'rope': {'cos': [t], 'sin': [t]}}
        self.assertEqual(list(run_attention_kernel(sensitive, config)), [.5, 0])
        with self.assertRaisesRegex(ValueError, 'shape'):
            run_attention_kernel(dict(x, rope={'cos': [0, 1], 'sin': [1]}), config)
        shape = dict(heads=2, headDim=6, windowRows=8, compressedRows=8, **config)
        work = attention_work(**dict(shape, queryRopeDim=4))
        self.assertEqual(work['queryRopeTrafficBytes'], 4 * 4 * (2 + 1))
        self.assertEqual(work['scratchBytes'], attention_work(**shape)['scratchBytes'])
        self.assertEqual(attention_work(**dict(shape, queryRopeDim=4, windowRows=0, compressedRows=0))
                         ['queryRopeTrafficBytes'], 0)


if __name__ == '__main__':
    unittest.main()
