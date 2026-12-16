"""单 token、共享 KV 的稀疏 attention（attention-kernel.mjs 的移植）。

窗口行与选中历史行物理格式不同，各自起新 tile。数值参考与 WSE-lite 代价模型使用同一循环分配。
参考实现消费反量化后的行，返回逆 RoPE/输出量化之前、按 BF16 舍入的上下文。主机耗时不代表设备耗时。
"""
import math
import struct
from array import array

from ._js import is_safe_int, is_finite

ATTENTION_BLOCK_ROWS = (16, 32, 64, 128)


def _integer(value, name, minimum=1):
    if not is_safe_int(value) or value < minimum:
        raise ValueError(f'invalid {name}: {value}')


def each_block(window_rows, compressed_rows, cores, block_rows, visit):
    number = 0
    for pool, count in (('windowRows', window_rows), ('compressedRows', compressed_rows)):
        start = 0
        while start < count:
            visit(pool, start, min(block_rows, count - start), number % cores)
            number += 1
            start += block_rows


def query_rope_traffic(heads, rope_dim):
    """每个头读写一份 BF16 尾部；同一位置共享一行 FP32 角度。"""
    return 4 * rope_dim * (heads + 1)


def attention_work(windowRows, compressedRows, heads, headDim, cores, blockRows, queryRopeDim=0, **_):
    """每位置的工作量（标量运算与字节），覆盖全部头。"""
    _integer(windowRows, 'windowRows', 0)
    _integer(compressedRows, 'compressedRows', 0)
    _integer(heads, 'heads')
    _integer(headDim, 'headDim')
    _integer(cores, 'cores')
    _integer(blockRows, 'blockRows')
    _integer(queryRopeDim, 'queryRopeDim', 0)
    if queryRopeDim % 2 or queryRopeDim > headDim:
        raise ValueError('invalid queryRopeDim for headDim')
    window_blocks = math.ceil(windowRows / blockRows)
    compressed_blocks = math.ceil(compressedRows / blockRows)
    total_blocks = window_blocks + compressed_blocks
    active_cores = max(1, min(cores, total_blocks))
    workers = [{'windowRows': 0, 'compressedRows': 0, 'blocks': 0, 'maxTileRows': 0} for _ in range(active_cores)]

    def visit(pool, start, count, rank):
        w = workers[rank]
        w[pool] += count
        w['blocks'] += 1
        w['maxTileRows'] = max(w['maxTileRows'], count)

    each_block(windowRows, compressedRows, cores, blockRows, visit)
    summary_elements = heads * (headDim + 2)
    merge_rounds = math.ceil(math.log2(active_cores))
    for w in workers:
        rows = w['windowRows'] + w['compressedRows']
        tile_elements = w['maxTileRows'] * (headDim + 1)
        w['scratchBytes'] = 4 * (summary_elements + max(tile_elements, headDim + 2 if merge_rounds else 0))
        w['localFlops'] = heads * (rows * (4 * headDim + 5) + w['blocks'] * (headDim + 3))
        w['localScratchTrafficBytes'] = 4 * (rows * headDim +
                                             heads * (rows * (2 * headDim + 2) + 2 * w['blocks'] * (headDim + 2)))

    def mx(field):
        return max(w[field] for w in workers)

    reduction_bytes = merge_rounds * (4 * summary_elements + 2 * heads * headDim)
    merge_flops = heads * (merge_rounds * (3 * headDim + 8) + headDim + 1)
    query_rope_traffic_bytes = query_rope_traffic(heads, queryRopeDim) if total_blocks else 0
    return {
        'activeCores': active_cores, 'totalBlocks': total_blocks, 'windowBlocks': window_blocks,
        'compressedBlocks': compressed_blocks, 'workers': workers, 'mergeRounds': merge_rounds,
        'maxRows': max(w['windowRows'] + w['compressedRows'] for w in workers),
        'maxBlocks': mx('blocks'), 'maxWindowRows': mx('windowRows'), 'maxCompressedRows': mx('compressedRows'),
        'scratchBytes': mx('scratchBytes'), 'scratchTrafficBytes': mx('localScratchTrafficBytes'),
        'localFlops': mx('localFlops'), 'reductionBytes': reduction_bytes, 'mergeFlops': merge_flops,
        'queryRopeTrafficBytes': query_rope_traffic_bytes,
    }


def fround(x):
    return struct.unpack('>f', struct.pack('>f', x))[0]


def bf16(x):
    bits = struct.unpack('>I', struct.pack('>f', x))[0]
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return struct.unpack('>f', struct.pack('>I', bits & 0xFFFFFFFF))[0]


def _prepare_query(query, head_dim, rope, output, rotate):
    if rope is None:
        return query
    cos, sin = rope.get('cos'), rope.get('sin')
    _integer(len(cos) if cos is not None else None, 'rope cosine pair count')
    if sin is None or len(sin) != len(cos) or 2 * len(cos) > head_dim:
        raise ValueError('invalid query rope row shape')
    for p in range(len(cos)):
        if not is_finite(cos[p]) or not is_finite(sin[p]):
            raise ValueError('invalid query rope angle')
    if not rotate:
        return query
    for i in range(len(query)):
        output[i] = query[i]
    end = head_dim
    while end <= len(query):
        start = end - 2 * len(cos)
        for p in range(len(cos)):
            i = start + 2 * p
            a, b = query[i], query[i + 1]
            cc, s = fround(cos[p]), fround(sin[p])
            output[i] = bf16(a * cc - fround(b * s))
            output[i + 1] = bf16(b * cc + fround(a * s))
        end += head_dim
    return output


def _visible_rows(ids, count):
    if ids is None:
        return list(range(count))
    result = []
    for i in ids:
        if i == -1:
            continue
        if not is_safe_int(i) or i < 0 or i >= count:
            raise ValueError('KV index outside pool')
        result.append(int(i))
    return result


def _consume_head(query, head, head_dim, scale, tile, rows, scores, state):
    base, q = head * (head_dim + 2), head * head_dim
    nxt = state[base]
    for r in range(rows):
        dot = 0.0
        off = r * head_dim
        for d in range(head_dim):
            dot += query[q + d] * tile[off + d]
        scores[r] = dot * scale
        nxt = max(nxt, scores[r])
    correction = math.exp(state[base] - nxt)
    state[base] = nxt
    state[base + 1] *= correction
    for d in range(head_dim):
        state[base + 2 + d] *= correction
    for r in range(rows):
        p = math.exp(scores[r] - nxt)
        state[base + 1] += p
        off = r * head_dim
        for d in range(head_dim):
            state[base + 2 + d] += p * tile[off + d]


def _merge_state(dst, src, heads, head_dim):
    for h in range(heads):
        base = h * (head_dim + 2)
        if src[base + 1] == 0:
            continue
        m = max(dst[base], src[base])
        a, b = math.exp(dst[base] - m), math.exp(src[base] - m)
        dst[base] = m
        for d in range(1, head_dim + 2):
            dst[base + d] = a * dst[base + d] + b * src[base + d]


def run_attention_kernel(x, config):
    """数值参考：query 与两个 KV 池都是按行展平的数组。返回 BF16 上下文（float32 数组）。"""
    query, head_dim, window = x['query'], x['headDim'], x['window']
    window_indices = x.get('windowIndices')
    compressed = x.get('compressed', [])
    selected = x.get('selected', [])
    sink, rope = x.get('sink'), x.get('rope')
    scale = x.get('scale', 1 / math.sqrt(head_dim))
    cores, block_rows = config['cores'], config['blockRows']
    _integer(head_dim, 'headDim')
    heads = len(query) / head_dim
    heads = int(heads) if float(heads).is_integer() else heads
    _integer(heads, 'heads')
    nw = len(window) / head_dim
    nc = len(compressed) / head_dim
    _integer(int(nw) if float(nw).is_integer() else nw, 'window row count', 0)
    _integer(int(nc) if float(nc).is_integer() else nc, 'compressed row count', 0)
    nw, nc = int(nw), int(nc)
    if not is_finite(scale) or (sink and len(sink) != heads):
        raise ValueError('invalid attention scale or sink')
    indices = {'windowRows': _visible_rows(window_indices, nw), 'compressedRows': _visible_rows(selected, nc)}
    shape = {'heads': heads, 'headDim': head_dim, 'cores': cores, 'blockRows': block_rows,
             'windowRows': len(indices['windowRows']), 'compressedRows': len(indices['compressedRows'])}
    work = attention_work(**shape)
    output = array('f', [0.0] * len(query))
    q = _prepare_query(query, head_dim, rope, output, work['totalBlocks'] > 0)
    states = []
    for rank, _ in enumerate(work['workers']):
        state = array('f', [0.0] * (heads * (head_dim + 2)))
        for h in range(heads):
            logit = sink[h] if rank == 0 and sink else -math.inf
            if not is_finite(logit) and logit != -math.inf:
                raise ValueError('invalid sink logit')
            state[h * (head_dim + 2)] = logit
            state[h * (head_dim + 2) + 1] = float(logit != -math.inf)
        states.append(state)
    tile_rows = max(w['maxTileRows'] for w in work['workers'])
    tile = array('f', [0.0] * (tile_rows * head_dim))
    scores = array('f', [0.0] * tile_rows)

    def visit(pool, start, count, rank):
        kv = window if pool == 'windowRows' else compressed
        for r in range(count):
            src = indices[pool][start + r] * head_dim
            for d in range(head_dim):
                tile[r * head_dim + d] = kv[src + d]
        for h in range(heads):
            _consume_head(q, h, head_dim, scale, tile, count, scores, states[rank])

    each_block(shape['windowRows'], shape['compressedRows'], cores, block_rows, visit)
    stride = 1
    while stride < work['activeCores']:
        rank = 0
        while rank + stride < work['activeCores']:
            _merge_state(states[rank], states[rank + stride], heads, head_dim)
            rank += 2 * stride
        stride *= 2
    root = states[0]
    for h in range(heads):
        base = h * (head_dim + 2)
        inverse = 0 if root[base + 1] == 0 else 1 / root[base + 1]
        for d in range(head_dim):
            output[h * head_dim + d] = bf16(inverse * root[base + 2 + d])
    return output
