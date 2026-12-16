"""V4.1-Flash 文本目标模型的解码清单（manifest.mjs 的移植）。

所有大小以字节计，FLOPs 按每个活跃位置计；路由专家条目描述一个专家、一个路由 token。
来源快照读自本目录的 pypto-source.json（与 JS 版 ../planner/ 里的相同）；本目录没有时再读 ../planner/ 里那份。
"""
import json
import math
import os

from ._js import div, is_safe_int, jsum, stringify

_HERE = os.path.dirname(os.path.abspath(__file__))
_SOURCE_CANDIDATES = [os.path.join(_HERE, 'pypto-source.json'),
                      os.path.join(_HERE, '..', 'planner', 'pypto-source.json')]


def _load_upstream():
    for p in _SOURCE_CANDIDATES:
        if os.path.exists(p):
            with open(p, encoding='utf-8') as fh:
                return json.load(fh)
    raise FileNotFoundError('pypto-source.json not found in ' + ', '.join(_SOURCE_CANDIDATES))


upstream = _load_upstream()
f = upstream['flash']
c = upstream['constants']
D = f['hidden_size']
I = f['moe_intermediate_size']
H = f['num_attention_heads']
HD = f['head_dim']
QR = f['q_lora_rank']
Q = H * HD
R = f['qk_rope_head_dim']
G = f['o_groups']
O = f['o_lora_rank']
IH = f['index_n_heads']
ID = f['index_head_dim']
E = f['n_routed_experts']
topE = f['num_experts_per_tok']
HC = f['hc_mult']
NGRAM = f['engram_max_ngram_size']
hashHeads = (NGRAM - 1) * f['engram_n_heads']
V = f['vocab_size']
egDim = f['engram_head_dim']
topK = f['index_topk']
mx = f['weight_block_size'][0]
hcWidth = HC * D
mixes = HC * (HC + 2)
sizes = {'bf16': 2, 'fp32': 4, 'int32': 4, 'int64': 8, 'int16': 2, 'uint8': 1, 'fp8': 1, 'ue8m0': 1}


def fp8(n):
    return n + div(n, mx)


idxRow = div(ID, 2) + div(ID, c['INDEX_CACHE_GROUP'])
compRow = c['COMPRESSED_CACHE_BYTES']
winRow = c['WINDOW_CACHE_BYTES']
stateRow = c['STATE_WIDTH'] * 4
hcState = hcWidth * 4 + HC * 4      # FP32 x_hc 与传入的 pre_mix
hcSide = hcWidth * 2 + mixes * 4    # BF16 残差与三个 FP32 mix


def page_count(n, rows):
    return math.ceil(n / rows) * rows


def edge(frm, nbytes):
    return {'from': frm, 'bytes': nbytes}


def io(tier, read, write=0):
    return {'tier': tier, 'read': read, 'write': write}


def _prod(shape, start):
    out = start
    for n in shape:
        out = out * n
    return out


def block(id_):
    return {'id': id_, 'tensors': [], 'ops': []}


def tensor(b, id_, shape, dtype, source, options=None):
    """shape 是 payload/scale 的存储形状；dims 命名逻辑维；axes 是 WSE 映射候选。"""
    info = {'id': id_, 'shape': shape, 'dtype': dtype, 'bytes': _prod(shape, sizes[dtype]),
            'scope': 'dense', 'copies': 1, 'axes': ['output'], 'dims': {'output': shape[0]},
            'grain': {'output': 1}, 'source': source}
    info.update(options or {})
    b['tensors'].append(info)
    return id_


def op(b, id_, kind, scope, weights, edges, output_bytes, flops, source, options=None):
    options = options or {}
    access = options.get('access', [])
    rec = {'id': id_, 'kind': kind, 'scope': scope, 'weights': weights, 'edges': edges,
           'deps': [x['from'] for x in edges], 'inputBytes': jsum(x['bytes'] for x in edges),
           'outputBytes': output_bytes, 'flops': flops,
           'readBytes': jsum(x['read'] for x in access), 'writeBytes': jsum(x['write'] for x in access),
           'access': access, 'source': source, 'readWeights': True}
    rec.update(options)
    if 'access' not in options:
        rec['access'] = access
    b['ops'].append(rec)
    return id_


def matrix(b, id_, k, n, source, scope='dense', dtype='fp8', groups=1, shape=None, paired=False,
           packed=False, axes=None, copies=1, logicalOutput=None, extra=None):
    """权重 payload 与 scale 各自成条，但切片必须一致。paired 为相邻 K 组 scale 的 INT16 打包。"""
    shape = [k, n] if shape is None else shape
    axes = ['output', 'input'] if axes is None else axes
    logical_output = n if logicalOutput is None else logicalOutput
    dims = {'output': groups * n, 'input': k}
    grain = {'output': 1, 'input': ((2 * mx if paired else mx) if dtype == 'fp8' or packed else 1)}
    align = {'scope': scope, 'copies': copies, 'axes': axes, 'dims': dims, 'grain': grain,
             'logicalShape': [logical_output, k] if groups == 1 else [groups, logical_output, k]}
    align.update(extra or {})
    weight = tensor(b, id_, shape, dtype, source, align)
    if dtype != 'fp8' and not packed:
        return [weight]
    scale_shape = ([] if groups == 1 else [groups]) + [div(k, 2 * mx if paired else mx), n]
    scale_opts = dict(align)
    scale_opts['shardWith'] = weight
    scale = tensor(b, id_ + '_scale', scale_shape, 'int16' if paired else 'ue8m0', source, scale_opts)
    return [weight, scale]


def input_block(context):
    b = block('input')
    pack, hsh = 'input_pack.py', 'engram.py'
    emb = tensor(b, 'target_embedding_weight', [V, D], 'bf16', pack,
                 {'axes': ['output'], 'dims': {'output': V}, 'grain': {'output': 1}})
    op(b, 'embedding', 'lookup', 'dense', [emb], [], hcState, 0, pack,
       {'readWeights': False, 'inputBytes': 8, 'access': [io('local', 2 * D)]})
    table = tensor(b, 'qkv_rope_tables', [2, context, R], 'fp32', 'rope_tables.py',
                   {'axes': ['output'], 'dims': {'output': 2 * context}, 'grain': {'output': 1}})
    op(b, 'rope_rows', 'lookup', 'dense', [table], [], 3 * R * 4, 0, 'decode_fwd.py',
       {'readWeights': False, 'inputBytes': 4, 'access': [io('local', 3 * R * 4)]})
    mp = tensor(b, 'engram_token_map', [V], 'int32', 'decode_fwd_dspark.py')
    op(b, 'map_history', 'lookup', 'dense', [mp], [], NGRAM * 4, 0, hsh,
       {'readWeights': False, 'inputBytes': NGRAM * 4, 'access': [io('local', NGRAM * 4)]})
    banks = len(f['engram_layer_ids'])
    hash_weights = [tensor(b, id_, shape, dtype, 'decode_fwd_dspark.py') for id_, shape, dtype in [
        ['engram_multipliers', [banks, NGRAM], 'int64'],
        ['engram_primes', [banks, hashHeads], 'int32'], ['engram_offsets', [banks, hashHeads], 'int32']]]
    op(b, 'engram_hash', 'hash', 'dense', hash_weights, [edge('map_history', NGRAM * 4)],
       banks * hashHeads * 4, 0, hsh,
       {'workNote': 'Integer n-gram hashing is represented by its operands; integer instruction time is uncalibrated.'})
    return b


def add_engram(b, slot):
    src, rows = 'engram.py', f['engram_num_embeddings'][slot]
    table_opts = {'scope': 'host', 'axes': ['output'], 'dims': {'output': rows}, 'grain': {'output': 1}}
    lookup = tensor(b, 'engram_payload', [rows, egDim], 'uint8', src, table_opts)
    tensor(b, 'engram_scales', [rows, div(egDim, mx)], 'uint8', src, dict(table_opts, shardWith=lookup))
    scale = 'engram_scales'
    k, n, padded_n = hashHeads * egDim, (HC + 1) * D, c['ENGRAM_WEIGHT_N']
    fetched = hashHeads * fp8(egDim)
    op(b, 'engram_lookup', 'lookup', 'host', [lookup, scale], [], fetched, 0, src,
       {'inputBytes': hashHeads * 4, 'readWeights': False, 'access': [io('host', fetched)]})
    w = matrix(b, 'engram_wkv', k, padded_n, src, logicalOutput=n, extra={
        'note': 'ENGRAM_WEIGHT_N is padded to a 416-column panel; only (HC_MULT+1)*D outputs are used.'})
    op(b, 'engram_project', 'matmul', 'dense', w, [edge('engram_lookup', fetched)], 2 * n, 2 * k * n, src)
    gate = tensor(b, 'engram_weight', [HC, D], 'fp32', src, {'dims': {'output': hcWidth}})
    op(b, 'engram_gate', 'elementwise', 'dense', [gate], [edge('engram_project', 2 * n)], hcState,
       hcWidth * 12, src, {'inputBytes': 2 * n + hcState,
                           'flopEstimate': 'Elementwise gate, dot, normalization and residual mix.'})


def hc_pre(b, side, incoming):
    src, prefix = 'hc.py', 'hc_' + side
    fn = matrix(b, prefix + '_fn', hcWidth, mixes, src, dtype='fp32', shape=[mixes, hcWidth])
    weights = fn + [tensor(b, prefix + '_scale', [3], 'fp32', src),
                    tensor(b, prefix + '_base', [mixes], 'fp32', src),
                    tensor(b, side + '_norm_weight', [D], 'bf16', 'decode_layer.py')]
    flops = (2 * mixes * hcWidth + 2 * hcWidth + 2 * hcWidth + 5 * D
             + 4 * HC * HC * f['hc_sinkhorn_iters'])
    op(b, prefix, 'hc_pre', 'dense', weights, [edge(incoming, hcState)] if incoming else [],
       hcSide + 2 * D + fp8(D), flops, src,
       {'inputBytes': hcState,
        'flopEstimate': 'Exact HC linear MACs plus estimated RMS, collapse and Sinkhorn arithmetic.'})


def hc_post(b, name, sublayer, side, flops=HC * D * (1 + 2 * HC)):
    op(b, name, 'hc_post', 'dense', [], [edge(sublayer, 2 * D), edge(side, hcSide)], hcState, flops, 'hc.py')


def layer_block(id_, context, dependencies):
    ratios = f['compress_ratios']
    ratio = ratios[id_]

    def owner(ids):
        found = [i for i in ids if i <= id_ and ratios[i] == ratio]
        return found[-1] if found else None

    kv_owner, index_owner = owner(f['kv_source_layer_ids']), owner(f['index_source_layer_ids'])
    full = id_ == kv_owner
    reindex = not full and id_ == index_owner
    mode = 'swa' if not ratio else 'full' if full else 'reindex' if reindex else 'reuse'
    b = block(id_)
    b.update({'mode': mode, 'ratio': ratio, 'kvOwner': kv_owner, 'indexOwner': index_owner})
    eg_slot = f['engram_layer_ids'].index(id_) if id_ in f['engram_layer_ids'] else -1
    if eg_slot >= 0:
        add_engram(b, eg_slot)
    prev = 'L' + str(id_ - 1) + '/hc_post_ffn' if id_ else 'input/embedding'

    def incoming(frm, to, nbytes, kind):
        dependencies.append({'from': frm, 'to': 'L' + str(id_) + '/' + to, 'bytes': nbytes, 'kind': kind})

    token_angles = 'compressed_token' if ratio else 'base_token'

    def rope_input(to, rope_row=token_angles):
        dependencies.append({'from': 'input/rope_rows', 'to': 'L' + str(id_) + '/' + to,
                             'bytes': R * 4, 'kind': 'rope', 'ropeRow': rope_row})

    incoming(prev, 'engram_gate' if eg_slot >= 0 else 'hc_attn', hcState, 'state')
    if eg_slot >= 0:
        incoming('input/engram_hash', 'engram_lookup', hashHeads * 4, 'hash')
    hc_pre(b, 'attn', 'engram_gate' if eg_slot >= 0 else None)
    src = 'qkv_proj_rope.py'
    for name, n in [['wq_a', QR], ['wkv', HD]]:
        op(b, name, 'matmul', 'dense', matrix(b, name, D, n, src, extra={'packedBank': 'wqkv'}),
           [edge('hc_attn', fp8(D))], 2 * n, 2 * D * n, src)
    gamma = tensor(b, 'q_norm_weight', [QR], 'bf16', src, {'packedBank': 'wqkv'})
    op(b, 'q_norm', 'rms_quant', 'dense', [gamma], [edge('wq_a', 2 * QR)], fp8(QR), 7 * QR, src,
       {'flopEstimate': 'RMS normalization and MXFP8 quantization.'})
    op(b, 'wq_b', 'matmul', 'dense', matrix(b, 'wq_b', QR, Q, src, extra={'packedBank': 'wqkv'}),
       [edge('q_norm', fp8(QR))], 2 * Q, 2 * QR * Q, src)
    kv_norm = tensor(b, 'kv_norm_weight', [HD], 'bf16', 'decode_layer.py')
    op(b, 'window_publish', 'cache_write', 'sequence', [kv_norm], [edge('wkv', 2 * HD)], 0,
       7 * HD + 3 * R, src, {'access': [io('window', 0, winRow)],
                             'flopEstimate': 'KV RMS, forward RoPE on its tail, and quantization before window cache publication.'})
    rope_input('window_publish')

    visible = math.floor(context / ratio) if ratio else 0
    win = min(context, f['sliding_window'])
    selected = min(topK, visible)
    rows = page_count(visible, c['C2A_STORAGE_ROWS'] if ratio == 2 else c['C1A_STORAGE_ROWS']) if full else 0
    b['cacheBytes'] = {'window': c['BLOCK_SIZE'] * winRow, 'index': rows * idxRow, 'history': rows * compRow,
                       'state': c['STATE_CAPACITY'] * stateRow if full and ratio == 2 else 0}
    b['cacheRefs'] = {'windowOwner': id_, 'historyOwner': kv_owner, 'indexKeyOwner': kv_owner,
                      'selectionOwner': index_owner}
    if full or reindex:
        iq = IH * ID
        op(b, 'index_wq_b', 'matmul', 'dense',
           matrix(b, 'index_wq_b', QR, iq, src, extra={'packedBank': 'wqkv_indexed'}),
           [edge('q_norm', fp8(QR))], 2 * iq, 2 * QR * iq, src)
        op(b, 'index_query', 'rotary_quant', 'dense', [], [edge('index_wq_b', 2 * iq)],
           IH * idxRow, 3 * IH * R + 3 * iq, 'decode_indexer.py', {'flopEstimate': 'RoPE and group-wise packing.'})
        rope_input('index_query')
        op(b, 'index_weights_proj', 'matmul', 'dense',
           matrix(b, 'index_weights_proj', D, IH, 'decode_layer.py', dtype='bf16'),
           [edge('hc_attn', 2 * D)], 2 * IH, 2 * D * IH, 'decode_indexer.py')
    if full:
        cmp_src = 'compressor.py'
        even = ratio == 2
        publish = context % ratio == 0
        kv = 'compressor_wkv' if even else 'c1a_compressor_wkv'
        names = [kv, 'compressor_wgate'] if even else [kv]
        projected = HD * (4 if even else 2)
        for name in names:
            op(b, name, 'matmul', 'dense', matrix(b, name, D, HD, cmp_src, dtype='bf16'),
               [edge('hc_attn', 2 * D)], projected, 2 * D * HD, cmp_src)
        norm = tensor(b, 'compressor_norm_weight', [HD], 'bf16', cmp_src)
        accesses = [io('history', 0, compRow if publish else 0)]
        if even:
            accesses.append(io('state', stateRow if publish else 0, stateRow))
        op(b, 'compressed_publish', 'cache_write', 'sequence', [norm], [edge(n, projected) for n in names],
           2 * HD, (11 if even else 7) * HD + 3 * R, cmp_src,
           {'access': accesses, 'publishes': publish,
            'flopEstimate': 'Estimate for normalization, rotary transform, gated pair pooling and packing.'})
        published_angles = 'c2a_pair_start' if even else token_angles
        rope_input('compressed_publish', published_angles)
        op(b, 'index_wk', 'matmul', 'dense', matrix(b, 'index_wk', HD, ID, 'decode_layer.py', dtype='bf16'),
           [edge('compressed_publish', 2 * HD)], 2 * ID, 2 * HD * ID, 'decode_indexer.py')
        idx_norm = tensor(b, 'index_norm_weight', [ID], 'bf16', 'decode_layer.py')
        op(b, 'index_publish', 'cache_write', 'sequence', [idx_norm], [edge('index_wk', 2 * ID)], 0,
           7 * ID + 3 * R, 'decode_indexer.py', {'access': [io('index', 0, idxRow if publish else 0)],
                                                  'flopEstimate': 'RMS, rotation and group-wise packing.'})
        rope_input('index_publish', published_angles)
    pool = min(f['candidate_topk_blocks'], math.ceil(visible / f['candidate_block_size']))
    if full or reindex:
        scored = min(visible, f['candidate_topk_blocks'] * f['candidate_block_size']) if reindex else visible
        inputs = [edge('index_query', IH * idxRow), edge('index_weights_proj', 2 * IH)]
        if full:
            inputs.append(edge('index_publish', 0))
        else:
            incoming('L' + str(kv_owner) + '/index_publish', 'index_select', 0, 'cache_ready')
            incoming('L' + str(f['candidate_source_layer_id']) + '/index_select', 'index_select',
                     4 * (pool + 1), 'candidate_blocks')
        selection_bytes = topK * 4 + (4 * (pool + 1) if id_ == f['candidate_source_layer_id'] else 0)
        op(b, 'index_select', 'score_topk', 'sequence', [], inputs, selection_bytes,
           scored * IH * (2 * ID + 3), 'decode_indexer.py',
           {'scoredRows': scored, 'access': [io('index', scored * idxRow)],
            'flopEstimate': 'Q·K and head weighting; integer top-k comparisons and paging cost uncalibrated.'})
    att_edges = [edge('wq_b', 2 * Q), edge('window_publish', 0)]
    if full or reindex:
        att_edges.append(edge('index_select', 4 * topK))
    elif ratio:
        incoming('L' + str(index_owner) + '/index_select', 'attention', 4 * topK, 'selected_rows')
    if ratio and not full:
        incoming('L' + str(kv_owner) + '/compressed_publish', 'attention', 0, 'cache_ready')
    if full:
        att_edges.append(edge('compressed_publish', 0))
    sink = tensor(b, 'attn_sink', [H], 'fp32', 'decode_layer.py', {'scope': 'sequence'})
    query_rope_flops, output_rope_flops = 3 * H * R, 3 * H * R
    op(b, 'attention', 'sparse_attention', 'sequence', [sink], att_edges, fp8(Q),
       4 * Q * (win + selected) + 5 * H * (win + selected) + query_rope_flops + output_rope_flops, 'flashmla.py',
       {'windowRows': win, 'compressedRows': selected, 'queryRopeFlops': query_rope_flops,
        'outputRopeFlops': output_rope_flops,
        'access': [io('window', win * winRow), io('history', selected * compRow)],
        'flopEstimate': 'Forward query RoPE, QK and weighted value MACs, estimated softmax, and inverse output RoPE.'})
    rope_input('attention')
    oa = matrix(b, 'wo_a', div(Q, G), O, 'o_proj.py', groups=G, shape=[G, O, div(Q, G)], paired=True)
    op(b, 'wo_a', 'grouped_matmul', 'dense', oa, [edge('attention', fp8(Q))], fp8(G * O),
       2 * Q * O + 3 * G * O, 'o_proj.py', {'flopEstimate': 'Grouped MACs plus output requantization.'})
    ob = matrix(b, 'wo_b', G * O, D, 'o_proj.py', shape=[D, G * O], paired=True)
    op(b, 'wo_b', 'matmul', 'dense', ob, [edge('wo_a', fp8(G * O))], 2 * D, 2 * G * O * D, 'o_proj.py')
    hc_post(b, 'hc_post_attn', 'wo_b', 'hc_attn')
    hc_pre(b, 'ffn', 'hc_post_attn')
    add_moe(b)
    hc_post(b, 'hc_post_ffn', 'moe_combine', 'hc_ffn')
    return b


def add_moe(b):
    gate_spec = matrix(b, 'gate_weight', D, E, 'gate.py', dtype='bf16', shape=[E, D])
    bias = tensor(b, 'correction_bias', [E], 'fp32', 'decode_layer.py')
    op(b, 'gate', 'router', 'dense', gate_spec + [bias], [edge('hc_ffn', 2 * D)],
       fp8(D) + topE * 8, 2 * D * E + 6 * E + 3 * D, 'gate.py',
       {'flopEstimate': 'Gate MACs plus estimated scoring and input quantization; sorting comparisons excluded.'})
    op(b, 'expert_dispatch', 'dispatch', 'dense', [], [edge('gate', fp8(D) + topE * 8)],
       c['DISPATCH_PACKET_WIDTH'] + 8, 0, 'expert_routed.py',
       {'routeCount': topE, 'payloadPerRoute': c['DISPATCH_PACKET_WIDTH'], 'metadataPerRoute': 8})
    for scope in ['shared', 'routed']:
        src = 'expert_' + scope + '.py'
        routed = scope == 'routed'
        inp = 'expert_dispatch' if routed else 'gate'

        def expert_matrix(id_, k, n):
            if not routed:
                return matrix(b, id_, k, n, src, scope=scope)
            lane_cols = c['MX_PACKED_LANE_COLS']
            return matrix(b, id_, k, n, src, scope=scope, dtype='uint8', packed=True, copies=E,
                          shape=[div(div(k * n, 2), lane_cols), lane_cols],
                          extra={'encoding': 'FP4 E2M1 packed pairs in UINT8'})

        for suffix in ['w1', 'w3']:
            name = scope + '_' + suffix
            op(b, name, 'matmul', scope, expert_matrix(name, D, I), [edge(inp, fp8(D))], 2 * I, 2 * D * I, src)
        in_edges = [edge(scope + '_w1', 2 * I), edge(scope + '_w3', 2 * I)]
        if routed:
            in_edges.append(edge('expert_dispatch', 4))
        op(b, scope + '_swiglu', 'swiglu_quant', scope, [], in_edges, fp8(I), (12 if routed else 11) * I, src,
           {'flopEstimate': 'Clipped SwiGLU, route weighting if applicable, and MXFP8 quantization.'})
        name = scope + '_w2'
        op(b, name, 'matmul', scope, expert_matrix(name, I, D), [edge(scope + '_swiglu', fp8(I))],
           2 * D, 2 * I * D, src)
    op(b, 'moe_combine', 'combine', 'dense', [], [edge('shared_w2', 2 * D), edge('routed_w2', topE * 2 * D)],
       2 * D, D * topE, 'decode_moe.py', {'routeCount': topE, 'payloadPerRoute': 2 * D})


def output_block():
    b = block('output')
    norm = tensor(b, 'final_norm_weight', [D], 'bf16', 'decode_fwd_dspark.py')
    op(b, 'final_norm', 'hc_collapse_norm', 'dense', [norm], [], 2 * D, 2 * hcWidth + 5 * D, 'hc.py',
       {'inputBytes': hcState, 'flopEstimate': 'HC collapse and RMS normalization.'})
    w = matrix(b, 'lm_head', D, V, 'lm_head.py', dtype='bf16', axes=['output'])
    op(b, 'lm_head', 'matmul', 'dense', w, [edge('final_norm', 2 * D)], 4 * V, 2 * D * V, 'lm_head.py')
    return b


native_dtypes = {'BF16': 'bf16', 'FP32': 'fp32', 'INT32': 'int32', 'INT64': 'int64',
                 'UINT8': 'uint8', 'FP8E8M0': 'ue8m0', 'FP8E4M3FN': 'fp8', 'INT16': 'int16'}
layerSig = 'decode_layer.py/l2_decode_layer'
encoderSig = 'decode_fwd.py/decode_encoder'
qSig = 'qkv_proj_rope.py/qkv_test'
targetSig = 'decode_fwd_dspark.py/l2_decode_fwd_dspark'
egArgs = {'engram_wkv': 'wkv_weight', 'engram_wkv_scale': 'wkv_scale', 'engram_weight': 'weight'}


def native_argument(t):
    signatures, id_ = upstream['signatures'], t['id']
    if signatures[layerSig].get(id_):
        return [layerSig, id_]
    if signatures[qSig].get(id_):
        return [qSig, id_]
    if id_ == 'target_embedding_weight':
        return ['input_pack.py/pack_x_hc', 'embed_weight']
    if id_ == 'lm_head':
        return ['lm_head.py/lm_head', 'lm_head_weight']
    if id_ in egArgs:
        return ['engram.py/engram', egArgs[id_]]
    if (signatures.get(targetSig) or {}).get(id_) and (id_ == 'final_norm_weight' or id_ in [
            'engram_token_map', 'engram_multipliers', 'engram_primes', 'engram_offsets']):
        return [targetSig, id_]
    if signatures[encoderSig].get(id_):
        return [encoderSig, id_]
    if id_ in ['index_wq_b', 'index_wq_b_scale', 'q_norm_weight']:
        return [encoderSig, 'wqkv_indexed']
    raise ValueError('Missing native binding for ' + id_)


def assert_shape(id_, expected, actual):
    if len(expected) != len(actual) or any(n != actual[i] for i, n in enumerate(expected)):
        raise ValueError(id_ + ': native shape ' + stringify(expected) +
                         ' differs from manifest shape ' + stringify(actual))


def _is_number(n):
    return isinstance(n, (int, float)) and not isinstance(n, bool)


def attach_native_bindings(m):
    cfg = upstream['constants']
    known = {'N_EXPERTS': E, 'D // MX_GROUP': div(D, mx), 'MOE_INTER // MX_GROUP': div(I, mx),
             'N_LOCAL_EXPERTS * (D // MX_GROUP)': div(D, mx),
             'N_LOCAL_EXPERTS * (MOE_INTER // MX_GROUP)': div(I, mx),
             'VOCAB_DYN': V, 'VOCAB_PER_TP': V, 'ROPE_ROWS_DYN': m['context'],
             'ENGRAM_HISTORY + 1': NGRAM, 'TARGET_FWD_N_HASH_COLS': hashHeads, 'VOCAB': V,
             'ENGRAM_K': hashHeads * egDim, 'ENGRAM_WEIGHT_N': cfg['ENGRAM_WEIGHT_N']}
    known.update(cfg)
    for b in [m['input']] + m['layers'] + [m['output']]:
        for t in b['tensors']:
            key, argument = native_argument(t)
            native = upstream['signatures'][key][argument]
            t['native'] = {'signature': key, 'argument': argument}
            if argument == 'wqkv_indexed':
                continue
            if native_dtypes.get(native['dtype']) != t['dtype']:
                raise ValueError(t['id'] + ': unexpected native dtype ' + native['dtype'])
            shape = native['shape']
            if t['id'].startswith('routed_') and not t.get('shardWith'):
                shape = shape[1:]
            if t['id'] in ('engram_payload', 'engram_scales'):
                shape = [f['engram_num_embeddings'][f['engram_layer_ids'].index(b['id'])], shape[-1]]
            resolved = [n if _is_number(n) else known.get(n) for n in shape]
            if any(not is_safe_int(n) for n in resolved):
                raise ValueError(t['id'] + ': unresolved ABI extent ' + str(shape))
            assert_shape(t['id'], resolved, t['shape'])
    for b in m['layers']:
        q_bytes = jsum(t['bytes'] for t in b['tensors'] if t.get('packedBank'))
        idx = b['id'] == b['indexOwner']
        base = (QR + HD) * fp8(D) + Q * fp8(QR) + 2 * QR
        expected = base + (IH * ID * fp8(QR) if idx else 0)
        if expected != q_bytes:
            raise ValueError('L' + str(b['id']) + ': packed QKV payload/scale/gamma size mismatch')
        for t in b['tensors']:
            if not t.get('packedBank'):
                continue
            t['nativeBank'] = 'wqkv_indexed' if idx else 'wqkv'
            if t['native']['argument'] == 'wqkv_indexed':
                t['native']['argument'] = t['nativeBank']
                q_components = {'index_wq_b': [QR, IH * ID], 'index_wq_b_scale': [div(QR, mx), IH * ID],
                                'q_norm_weight': [QR]}
                assert_shape(t['id'], q_components[t['id']], t['shape'])


def attach_cache_tensors(layer, context, cst):
    a = []

    def add(id_, dtype, shape, tier):
        sig = upstream['signatures'][layerSig][id_]
        if native_dtypes.get(sig['dtype']) != dtype:
            raise ValueError('Cache ABI dtype mismatch for ' + id_)
        extents = dict(cst)
        extents.update({'ORI_BLOCKS_DYN': shape[0], 'CMP_BLOCKS_DYN': shape[0],
                        'INDEX_BLOCKS_DYN': shape[0], 'STATE_BLOCKS_DYN': shape[0], 'CACHE_ROWS_DYN': shape[1],
                        'INDEX_DIM // INDEX_CACHE_GROUP': div(ID, cst['INDEX_CACHE_GROUP'])})
        assert_shape(id_, [n if _is_number(n) else extents.get(n) for n in sig['shape']], shape)
        a.append({'id': id_, 'dtype': dtype, 'shape': shape, 'bytes': _prod(shape, sizes[dtype]),
                  'native': {'signature': layerSig, 'argument': id_}, 'owner': layer['id'], 'tier': tier})

    add('window_cache', 'uint8', [1, cst['BLOCK_SIZE'], 1, cst['WINDOW_CACHE_BYTES']], 'window')
    if layer['id'] == layer['kvOwner']:
        rows = cst['C2A_STORAGE_ROWS'] if layer['ratio'] == 2 else cst['C1A_STORAGE_ROWS']
        blocks = math.ceil(math.floor(context / layer['ratio']) / rows)
        add('compressed_cache', 'uint8', [blocks, rows, 1, cst['COMPRESSED_CACHE_BYTES']], 'history')
        add('index_cache', 'uint8', [blocks, rows, 1, div(ID, 2)], 'index')
        add('index_cache_scale', 'ue8m0', [blocks, rows, 1, div(ID, cst['INDEX_CACHE_GROUP'])], 'index')
        if layer['ratio'] == 2:
            add('state_cache', 'fp32', [1, cst['STATE_CAPACITY'], cst['STATE_WIDTH']], 'state')
    for tier, nbytes in layer['cacheBytes'].items():
        if jsum(t['bytes'] for t in a if t['tier'] == tier) != nbytes:
            raise ValueError('L' + str(layer['id']) + ': cache sum mismatch for ' + tier)
    layer['cacheTensors'] = a


LIMITS = [
    '量化张量的 payload 与 scale 分列并共置。矩阵 FLOPs 以一次乘加计两次；归一化、非线性和打包按算子上的 flopEstimate 估计。',
    '按发布的文本目标模型权重和实际解码分支计数。上游运行时可复用的测试 weight bank、未读取的填充权重槽不计入逻辑清单。矩阵的物理 shape 记录上游布局，WSE 沿逻辑维重排切片。',
    'decode_fwd 的 index_wk/index_norm_weight ABI 各预留 8 个索引源槽，实际只有 2、8、14、20 层读取各自的键权重；其余 4 个槽是未访问的 ABI 空间。8 个查询源均读取独立的查询权重。',
    '逐位置从 token ID 与历史 n-gram 到 FP32 logits，覆盖 40 层、两次 Engram、四流 HC、共享及路由专家和输出头。采样、视觉、预填充与 DSpark 草稿模型在此边界之外。',
    '上下文长度包含本次解码位置。C2A 仅在偶数长度发布新 KV；压缩池按页分配，近窗保留 128 行循环缓冲。临时选择结果和块表通过边传递，未计运行时分配器的额外保留空间。',
    'Engram 采用 FLASH 的两张完整表及上游默认 host backing。容量按模型逻辑行数；分布式窗口尾部填充与 host 随机访问时延由部署决定。',
    'QKV 投影输出未旋转的 BF16 Q。写入滑窗缓存前对 KV 做 RoPE。稀疏 attention 在算 QK 前旋转 Q，在合并输出后做逆旋转，两次使用同一行角度。索引查询另用自己的 RoPE。',
    '按真实数据依赖拆出 Q/KV、O 和专家矩阵，以及 HC pre/post。原设备可融合的中间量按逻辑边建模，算子数和执行时间不等同于实机内核计数及计时。整数哈希、排序、页表管理的指令时间未标定。',
]


def build_manifest(context=131072):
    if not is_safe_int(context) or context < 1 or context > f['max_position_embeddings']:
        raise ValueError('context must be an integer in [1, ' + str(f['max_position_embeddings']) + ']')
    context = int(context)
    dependencies = []
    layers = [layer_block(i, context, dependencies) for i in range(f['num_hidden_layers'])]
    dependencies.append({'from': 'L' + str(len(layers) - 1) + '/hc_post_ffn', 'to': 'output/final_norm',
                         'bytes': hcState, 'kind': 'state'})
    manifest = {
        'source': upstream['source'], 'context': context,
        'config': {'name': f['name'], 'layers': f['num_hidden_layers'], 'hidden': D, 'inter': I, 'experts': E,
                   'sharedExperts': f['n_shared_experts'], 'topE': topE, 'vocab': V, 'heads': H, 'headDim': HD,
                   'ropeDim': R, 'qLora': QR, 'oLora': O, 'oGroups': G, 'window': f['sliding_window'],
                   'indexHeads': IH, 'indexDim': ID, 'indexTopk': topK, 'mxGroup': mx, 'hcMult': HC,
                   'engramLayerIds': f['engram_layer_ids']},
        'input': input_block(context), 'layers': layers, 'output': output_block(),
        'dependencies': dependencies, 'limits': list(LIMITS),
    }
    attach_native_bindings(manifest)
    for layer in layers:
        attach_cache_tensors(layer, context, c)
    nodes = {}
    for b in [manifest['input']] + layers + [manifest['output']]:
        prefix = 'L' + str(b['id']) if isinstance(b['id'], int) else b['id']
        for o in b['ops']:
            nodes[prefix + '/' + o['id']] = {'op': o, 'bytes': jsum(e['bytes'] for e in o['edges'])}
    for e in dependencies:
        nodes[e['to']]['bytes'] += e['bytes']
    for node in nodes.values():
        node['op']['inputBytes'] = max(node['op']['inputBytes'], node['bytes'])
    return manifest
