"""把当前实例（DeepSeek-V4.1-Flash 文本模型解码一步）写成 MLIR，并逐条与 manifest 核对。

模块结构：
  - 权重：ml_program.global（只读，#ml_program.extern 表示由运行时提供）；KV 缓存：ml_program.global mutable。
  - 模型算子：自定义方言 dsv4，未注册方言只能用 MLIR 通用格式 "dsv4.op"(...) {...} : (...) -> (...)。
  - 每块一个函数：@input、@layer_0 … @layer_39、@output；@decode_step 依次调用，跨层的值走参数与返回值。
  - 量化值拆成两个张量：载荷 f8E4M3FN（路由专家 f4E2M1FN）+ 缩放 f8E8M0FNU；缩放的 SSA 名字加 .s 后缀。
  - 写缓存的算子返回更新后的缓存张量，读缓存的算子直接用这个值，依赖关系全部是显式 SSA。
  - 路由专家支路用自然形状 [6, ...]（每个 token 发往 6 个专家）；manifest 按每个路由记一次。

切分标注（写在权重全局量上，就是求解器放置权重时的决策空间）：
  - dsv4.split = {output = {dims, grain}, input = {dims, grain}}：只有列出的轴可以切。dims 是这个轴对应的张量维，
    列了几维就按行优先合成一个轴；几维不相邻时（如 wo_a 的 [0, 2]）是分组矩阵，第一维是组号。
    grain 是切片的最小单位：MX 量化块 32 个元素，int16 打包缩放的 64，其余 1。used 表示轴尾有填充，只用前 used 个。
  - dsv4.copies = 384：路由专家的第 0 维是 384 个独立专家，每个专家按同一个轴各自切。
  - dsv4.scope：routed、shared 只能放进对应的专家核池；没标的稠密权重可放进全部核、路由专家核或共享专家核；
    host 留在主机内存，不切。
  - dsv4.shard_with = @载荷：缩放张量跟载荷按同一方式切。
  - dsv4.replicate_with = @主权重：小向量不单独切，在持有主权重切片的每个核上放一整份；
    = "seq" 表示它被按序列执行的算子使用，每个核都放一整份。
  - KV 缓存不是切分决策：每条序列的缓存按字节均摊到它那组核上，所以只标层级 dsv4.tier。

核对（每个 dsv4 算子）：结果字节、按生产者分组的操作数字节、操作数总字节、权重列表、
读写的缓存层级，与 manifest 一致；路由支路的字节除以路由数 6 后比较，专家下标 %eid 不计字节。
切分标注另做反向核对：从 MLIR 文本解析回每个权重的轴、维长、粒度、副本数、输出元素数、分组结构和跟随关系，
再按求解器的规则重建决策域，与 manifest 和 graphdomains 的结果逐项比较。

运行：python3 -m planner_py.examples.deepseek_mlir [输出文件]
（同目录的 deepseek_v41_flash_decode.mlir 就是它的输出。可用 mlir-opt --allow-unregistered-dialect 解析；
装了 MLIR Python 绑定时，脚本会自己解析并验证整个模块。）
"""
import re
import sys
from collections import defaultdict

from planner_py.graphdomains import SCOPES, compile_graph
from planner_py.manifest import build_manifest

F8, E8, F4 = 'f8E4M3FN', 'f8E8M0FNU', 'f4E2M1FN'
ELEM_BYTES = {'bf16': 2, 'f32': 4, 'i8': 1, 'i16': 2, 'i32': 4, 'i64': 8, F8: 1, E8: 1}
ROUTES = 6
CACHE_SHORT = {'window_cache': 'wc', 'compressed_cache': 'cc', 'index_cache': 'ic',
               'index_cache_scale': 'ics', 'state_cache': 'sc'}
SCOPE = {'sequence': 'seq', 'host': 'host', 'shared': 'shared', 'routed': 'routed'}


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def tbytes(shape, elem):
    return numel(shape) // 2 if elem == F4 else numel(shape) * ELEM_BYTES[elem]


def ttype(shape, elem):
    return 'tensor<' + 'x'.join(str(d) for d in shape) + 'x' + elem + '>'


# 逻辑值 = 若干分量 (SSA 后缀, shape, 元素类型)
def plain(elem, *shape):
    return [('', list(shape), elem)]


def mx8(*shape):
    return [('', list(shape), F8), ('.s', list(shape[:-1]) + [shape[-1] // 32], E8)]


def mx4(*shape):
    return [('', list(shape), F4), ('.s', list(shape[:-1]) + [shape[-1] // 32], E8)]


def bf(*s):
    return plain('bf16', *s)


def f32(*s):
    return plain('f32', *s)


def i32(*s):
    return plain('i32', *s)


def cache(cid):
    return ('cache', cid)


# 常用激活类型的别名（只为缩短行宽，解析后等价于展开的类型）
ALIASES = [
    ('hc', 'tensor<4x5120xf32>', '层间 4 路 HC 状态'),
    ('hcm', 'tensor<4xf32>', 'HC 混合系数'),
    ('res', 'tensor<4x5120xbf16>', 'HC 残差（bf16）'),
    ('mixes', 'tensor<24xf32>', 'HC 的三组混合系数'),
    ('x', 'tensor<1x5120xbf16>', '归一化后的隐状态'),
    ('x8', 'tensor<1x5120xf8E4M3FN>', '同上，fp8 载荷'),
    ('x8s', 'tensor<1x160xf8E8M0FNU>', '同上，每 32 个元素 1 个缩放'),
    ('rope', 'tensor<64xf32>', '一行 RoPE 角度'),
    ('win', 'tensor<1x128x1x528xi8>', '滑窗 KV 缓存（128 行）'),
    ('cmp2', 'tensor<1024x64x1x288xi8>', '压缩 KV 缓存，ratio 2（L2、L8、L14）'),
    ('cmp1', 'tensor<1024x128x1x288xi8>', '压缩 KV 缓存，ratio 1（L20）'),
    ('idx2', 'tensor<1024x64x1x64xi8>', '索引键缓存，ratio 2'),
    ('idxs2', 'tensor<1024x64x1x4xf8E8M0FNU>', '索引键缓存的缩放，ratio 2'),
    ('idx1', 'tensor<1024x128x1x64xi8>', '索引键缓存，ratio 1'),
    ('idxs1', 'tensor<1024x128x1x4xf8E8M0FNU>', '索引键缓存的缩放，ratio 1'),
    ('state', 'tensor<1x8x1024xf32>', 'C2A 压缩器的滚动状态'),
]


# ---------------------------------------------------------------- 各块的算子（与 manifest 的算子一一对应）

def input_spec():
    return {
        'embedding': ('embed_hc', [('h0', f32(4, 5120)), ('m0', f32(4))], ['%token', '@target_embedding_weight'], {}),
        'rope_rows': ('rope_rows', [('rope_base', f32(64)), ('rope_cmp', f32(64)), ('rope_pair', f32(64))],
                      ['%position', '@qkv_rope_tables'], {}),
        'map_history': ('token_map', [('ngram', i32(4))], ['%history', '@engram_token_map'], {}),
        'engram_hash': ('ngram_hash', [('hash_l1', i32(24)), ('hash_l14', i32(24))],
                        ['%ngram', '@engram_multipliers', '@engram_primes', '@engram_offsets'], {}),
    }


def layer_spec(L, ops, cand_layer, engram_layers):
    i, mode, ratio = L['id'], L['mode'], L['ratio']
    ko, io = L['kvOwner'], L['indexOwner']
    even = ratio == 2
    tok = '%rope_cmp' if ratio else '%rope_base'
    pub = '%rope_pair' if even else tok
    S = {}
    h, m = f'%h{i}', f'%m{i}'
    if i in engram_layers:
        S['engram_lookup'] = ('host_gather', [('eg', mx8(1, 6144))], [f'%hash_l{i}', '@engram_payload'], {})
        S['engram_project'] = ('matmul', [('egp', bf(1, 25600))], ['%eg', '@engram_wkv'], {'used_cols': 25600})
        S['engram_gate'] = ('engram_gate', [('hg', f32(4, 5120)), ('mg', f32(4))], [h, m, '%egp', '@engram_weight'], {})
        h, m = '%hg', '%mg'
    S['hc_attn'] = ('hc_pre', [('res_a', bf(4, 5120)), ('mix_a', f32(24)), ('xn_a', bf(1, 5120)),
                               ('xq_a', mx8(1, 5120))],
                    [h, m, '@hc_attn_fn', '@hc_attn_scale', '@hc_attn_base', '@attn_norm_weight'], {})
    S['wq_a'] = ('matmul', [('qa', bf(1, 1280))], ['%xq_a', '@wq_a'], {})
    S['wkv'] = ('matmul', [('kv', bf(1, 512))], ['%xq_a', '@wkv'], {})
    S['q_norm'] = ('rms_norm_quant', [('qn', mx8(1, 1280))], ['%qa', '@q_norm_weight'], {})
    S['wq_b'] = ('matmul', [('q', bf(1, 32768))], ['%qn', '@wq_b'], {})
    S['window_publish'] = ('window_write', [('wc.1', cache('window_cache'))], ['%kv', tok, '%wc', '@kv_norm_weight'], {})
    if mode in ('full', 'reindex'):
        S['index_wq_b'] = ('matmul', [('iq', bf(1, 4096))], ['%qn', '@index_wq_b'], {})
        S['index_query'] = ('rope_quant', [('iqp', mx4(32, 128))], ['%iq', tok], {})
        S['index_weights_proj'] = ('matmul', [('iw', bf(1, 32))], ['%xn_a', '@index_weights_proj'], {})
    if mode == 'full':
        if even:
            S['compressor_wkv'] = ('matmul', [('ckv', f32(1, 512))], ['%xn_a', '@compressor_wkv'], {})
            S['compressor_wgate'] = ('matmul', [('cg', f32(1, 512))], ['%xn_a', '@compressor_wgate'], {})
            cin = ['%ckv', '%cg']
        else:
            S['c1a_compressor_wkv'] = ('matmul', [('ckv', bf(1, 512))], ['%xn_a', '@c1a_compressor_wkv'], {})
            cin = ['%ckv']
        outs = [('ck', bf(1, 512)), ('cc.1', cache('compressed_cache'))]
        ins = cin + [pub, '%cc']
        if even:
            outs.append(('sc.1', cache('state_cache')))
            ins.append('%sc')
        S['compressed_publish'] = ('compress_write', outs, ins + ['@compressor_norm_weight'], {'ratio': ratio})
        S['index_wk'] = ('matmul', [('ik', bf(1, 128))], ['%ck', '@index_wk'], {})
        S['index_publish'] = ('index_write', [('ic.1', cache('index_cache')), ('ics.1', cache('index_cache_scale'))],
                              ['%ik', pub, '%ic', '%ics', '@index_norm_weight'], {})
    if mode in ('full', 'reindex'):
        outs = [('sel', i32(512))]
        if i == cand_layer:
            outs.append(('cand', i32(ops['index_select']['outputBytes'] // 4 - 512)))
        if mode == 'full':
            ins = ['%iqp', '%iw', '%ic.1', '%ics.1']
        else:
            ins = ['%iqp', '%iw', f'%L{ko}.ic.1', f'%L{ko}.ics.1', f'%L{cand_layer}.cand']
        S['index_select'] = ('index_topk', outs, ins, {'k': 512, 'rows': ops['index_select']['scoredRows']})
    att = ['%q', tok]
    if ratio:
        att.append('%sel' if mode in ('full', 'reindex') else f'%L{io}.sel')
    att.append('%wc.1')
    if ratio:
        att.append('%cc.1' if mode == 'full' else f'%L{ko}.cc.1')
    att.append('@attn_sink')
    a = ops['attention']
    S['attention'] = ('sparse_attention', [('o', mx8(1, 32768))], att,
                      {'window': a['windowRows'], 'selected': a['compressedRows']})
    S['wo_a'] = ('grouped_matmul', [('oa', mx8(1, 8192))], ['%o', '@wo_a'], {'groups': 8})
    S['wo_b'] = ('matmul', [('ob', bf(1, 5120))], ['%oa', '@wo_b'], {})
    S['hc_post_attn'] = ('hc_post', [('hm', f32(4, 5120)), ('mm', f32(4))], ['%ob', '%res_a', '%mix_a'], {})
    S['hc_ffn'] = ('hc_pre', [('res_f', bf(4, 5120)), ('mix_f', f32(24)), ('xn_f', bf(1, 5120)),
                              ('xq_f', mx8(1, 5120))],
                   ['%hm', '%mm', '@hc_ffn_fn', '@hc_ffn_scale', '@hc_ffn_base', '@ffn_norm_weight'], {})
    S['gate'] = ('router', [('xm', mx8(1, 5120)), ('topi', i32(6)), ('topw', f32(6))],
                 ['%xn_f', '@gate_weight', '@correction_bias'], {'top': ROUTES})
    S['expert_dispatch'] = ('dispatch', [('xr', mx8(ROUTES, 5120)), ('eid', i32(ROUTES)), ('ew', f32(ROUTES))],
                            ['%xm', '%topi', '%topw'], {'routes': ROUTES})
    S['shared_w1'] = ('matmul', [('s1', bf(1, 2304))], ['%xm', '@shared_w1'], {})
    S['shared_w3'] = ('matmul', [('s3', bf(1, 2304))], ['%xm', '@shared_w3'], {})
    S['shared_swiglu'] = ('swiglu_quant', [('sa', mx8(1, 2304))], ['%s1', '%s3'], {})
    S['shared_w2'] = ('matmul', [('ys', bf(1, 5120))], ['%sa', '@shared_w2'], {})
    S['routed_w1'] = ('expert_matmul', [('r1', bf(ROUTES, 2304))], ['%xr', '%eid', '@routed_w1'], {})
    S['routed_w3'] = ('expert_matmul', [('r3', bf(ROUTES, 2304))], ['%xr', '%eid', '@routed_w3'], {})
    S['routed_swiglu'] = ('swiglu_quant', [('ra', mx8(ROUTES, 2304))], ['%r1', '%r3', '%ew'], {})
    S['routed_w2'] = ('expert_matmul', [('yr', bf(ROUTES, 5120))], ['%ra', '%eid', '@routed_w2'], {})
    S['moe_combine'] = ('combine', [('moe', bf(1, 5120))], ['%ys', '%yr'], {'routes': ROUTES})
    S['hc_post_ffn'] = ('hc_post', [(f'h{i + 1}', f32(4, 5120)), (f'm{i + 1}', f32(4))],
                        ['%moe', '%res_f', '%mix_f'], {})
    return S


def output_spec(n):
    return {
        'final_norm': ('hc_collapse_norm', [('hf', bf(1, 5120))], [f'%h{n}', f'%m{n}', '@final_norm_weight'], {}),
        'lm_head': ('matmul', [('logits', f32(1, 129280))], ['%hf', '@lm_head'], {}),
    }


# ---------------------------------------------------------------- 权重与缓存

class Raw(str):
    """原样写出的属性值（字典、符号引用），不加引号。"""


def weight_split(t, shape):
    """权重的候选切分轴 → 对应的 MLIR 张量维与粒度。shape 是全局量的形状（路由专家含最前的专家维）。"""
    lead = 1 if t.get('copies', 1) > 1 else 0
    ls = t.get('logicalShape')
    if ls is not None and len(ls) == 3:      # 分组矩阵 [G, K, N]：output 轴是 G×N，input 轴是 K
        cand = {'output': [0, 2], 'input': [1]}
    elif ls is not None:                     # 矩阵 [K, N]
        cand = {'output': [lead + 1], 'input': [lead]}
    else:                                    # 其他张量：output 轴是乘积等于 dims.output 的前几维
        k, p = 0, 1
        while p < t['dims']['output']:
            p, k = p * shape[k], k + 1
        cand = {'output': list(range(k))}
    split = {}
    for axis in t['axes']:
        dims = cand[axis]
        if numel([shape[d] for d in dims]) != t['dims'][axis]:
            raise AssertionError(f'{t["id"]}: {axis} 轴的维 {dims} 与 manifest 的 {t["dims"][axis]} 不符')
        split[axis] = {'dims': dims, 'grain': t['grain'][axis]}
    used = (ls[0] * ls[1] if len(ls) == 3 else ls[0]) if ls else t['dims']['output']
    if 'output' in split and used != t['dims']['output']:
        split['output']['used'] = used
    return split


def split_text(split):
    parts = []
    for axis in ('output', 'input'):
        if axis in split:
            s = split[axis]
            inner = f'dims = [{", ".join(str(d) for d in s["dims"])}], grain = {s["grain"]}'
            if 'used' in s:
                inner += f', used = {s["used"]}'
            parts.append(f'{axis} = {{{inner}}}')
    return Raw('{' + ', '.join(parts) + '}')


def weight_globals(block_name, block, compiled):
    """manifest 张量 → 全局量。矩阵写成逻辑 [K,N]（分组 [G,K,N]），路由专家叠成 [384,K,N]。

    compiled 是 graphdomains 编译后的同一块，用它的跟随关系（replica）写切分标注，保证与求解器看到的一致。
    """
    scales = {t['shardWith']: t for t in block['tensors'] if t.get('shardWith')}
    replica = {w['t']['id']: w['replica'] for w in compiled['weights']}
    out = {}
    for t in block['tensors']:
        if t.get('shardWith'):
            continue
        ls = t.get('logicalShape')
        if ls is not None:
            shape = [ls[0], t['dims']['input'], ls[1]] if len(ls) == 3 else [t['dims']['input'], t['dims']['output']]
        else:
            shape = list(t['shape'])
        elem = {'fp8': F8, 'bf16': 'bf16', 'fp32': 'f32', 'int32': 'i32', 'int64': 'i64',
                'uint8': F4 if t.get('encoding') else F8}[t['dtype']]
        copies = t.get('copies', 1)
        lead = [copies] if copies > 1 else []
        comps = [('', lead + shape, elem, t['id'])]
        s = scales.get(t['id'])
        if s is not None:
            comps.append(('.s', lead + list(s['shape']), {'ue8m0': E8, 'int16': 'i16', 'uint8': E8}[s['dtype']], s['id']))
        for _, sh, el, tid in comps:
            src = t if tid == t['id'] else s
            if tbytes(sh, el) != src['bytes'] * copies:
                raise AssertionError(f'{block_name}/{tid}: {ttype(sh, el)} 与 manifest 的 {src["bytes"]} 字节不符')
        a = {'dsv4.scope': SCOPE[t['scope']]} if t['scope'] in SCOPE else {}
        rep = replica[t['id']]
        if t['scope'] == 'host':
            pass
        elif rep == 'sequence':
            a['dsv4.replicate_with'] = 'seq'
        elif rep:
            a['dsv4.replicate_with'] = Raw(f'@{block_name}.{rep}')
        else:
            if copies > 1:
                a['dsv4.copies'] = copies
            a['dsv4.split'] = split_text(weight_split(t, lead + shape))
        attrs = {t['id']: a}   # 全局量名 -> 属性
        if s is not None:
            attrs[s['id']] = {'dsv4.shard_with': Raw(f'@{block_name}.{t["id"]}')}
        out[t['id']] = (comps, attrs)
    return out


def cache_globals(block):
    out = {}
    for c in block.get('cacheTensors') or []:
        elem = {'uint8': 'i8', 'ue8m0': E8, 'fp32': 'f32'}[c['dtype']]
        out[c['id']] = (list(c['shape']), elem, c['tier'])
    return out


def attr_text(attrs):
    if not attrs:
        return ''
    parts = []
    for k, v in attrs.items():
        parts.append(f'{k} = "{v}"' if isinstance(v, str) and not isinstance(v, Raw) else f'{k} = {v}')
    return ' {' + ', '.join(parts) + '}'


# ---------------------------------------------------------------- 生成与核对

def build(context=131072):
    m = build_manifest(context)
    cand_layer = 20
    engram_layers = m['config']['engramLayerIds']
    n = len(m['layers'])
    deps_to = defaultdict(list)
    for d in m['dependencies']:
        deps_to[d['to']].append(d)
    blocks = [('input', m['input'])] + [('L' + str(L['id']), L) for L in m['layers']] + [('output', m['output'])]
    alias_of = {full: '!' + name for name, full, _ in ALIASES}

    def T(shape, elem):
        full = ttype(shape, elem)
        return alias_of.get(full, full)

    # 全局值表：key -> (分量 [(SSA 后缀, shape, elem)], 生产者 'L2/op', 缓存层级或 None)
    values = {'token': ([('', [1], 'i64')], None, None), 'position': ([('', [1], 'i32')], None, None),
              'history': ([('', [4], 'i32')], None, None)}
    specs, wglobals, cglobals = {}, {}, {}
    compiled = {cb['name']: cb for cb in compile_graph(m)['blocks']}
    for name, b in blocks:
        ops = {o['id']: o for o in b['ops']}
        specs[name] = (input_spec() if name == 'input' else output_spec(n) if name == 'output'
                       else layer_spec(b, ops, cand_layer, engram_layers))
        wglobals[name] = weight_globals(name, b, compiled[name])
        cglobals[name] = cache_globals(b)

    def resolve(block, ref):
        key = ref[1:]
        if '.' in key and key.split('.')[0].startswith('L') and key.split('.')[0][1:].isdigit():
            return key
        return block + '.' + key if block + '.' + key in values else key

    checked = 0
    uses = defaultdict(set)  # 跨块引用：使用块 -> {key}
    for name, b in blocks:
        for cid, (shape, elem, tier) in cglobals[name].items():
            values[f'{name}.{CACHE_SHORT[cid]}'] = ([('', shape, elem)], None, tier)
        spec = specs[name]
        for op in b['ops']:
            opname, results, operands, _ = spec[op['id']]
            routed = op['scope'] == 'routed'
            f_in = ROUTES if routed else 1
            f_out = ROUTES if routed or op['kind'] == 'dispatch' else 1
            expect, got, in_b, weights, tiers = defaultdict(int), defaultdict(int), 0, [], set()
            for e in op['edges']:
                expect[name + '/' + e['from']] += e['bytes']
            for d in deps_to[name + '/' + op['id']]:
                expect[d['from']] += d['bytes']
            for ref in operands:
                if ref.startswith('@'):
                    weights += [tid for _, _, _, tid in wglobals[name][ref[1:]][0]]
                    continue
                key = resolve(name, ref)
                if key not in values:
                    raise AssertionError(f'{name}/{op["id"]}: 未定义的值 {ref}')
                if not key.startswith(name + '.'):
                    uses[name].add(key)
                if opname == 'expert_matmul' and ref == '%eid':
                    continue  # 专家下标只决定用哪份权重，不搬运数据；它经由 dispatch 已是间接依赖
                comps, prod, tier = values[key]
                if tier is not None:
                    size = 0
                    tiers.add(tier)
                else:
                    size = sum(tbytes(s, e) for _, s, e in comps)
                if size % f_in:
                    raise AssertionError(f'{name}/{op["id"]}: {ref} 的字节不能按路由均分')
                in_b += size // f_in
                if prod:
                    got[prod] += size // f_in
            out_b = 0
            for rname, kind in results:
                if isinstance(kind, tuple):
                    shape, elem, tier = cglobals[name][kind[1]]
                    comps, t = [('', shape, elem)], tier
                else:
                    comps, t = kind, None
                    out_b += sum(tbytes(s, e) for _, s, e in comps)
                glob = name == 'input' or (rname[0] in 'hm' and rname[1:].isdigit())
                values[rname if glob else f'{name}.{rname}'] = (comps, f'{name}/{op["id"]}', t)
            if out_b != op['outputBytes'] * f_out:
                raise AssertionError(f'{name}/{op["id"]}: 结果 {out_b} 字节，manifest {op["outputBytes"]}×{f_out}')
            if dict(expect) != dict(got):
                raise AssertionError(f'{name}/{op["id"]}: 入边 {dict(got)}，manifest {dict(expect)}')
            if in_b != op['inputBytes']:
                raise AssertionError(f'{name}/{op["id"]}: 输入 {in_b} 字节，manifest {op["inputBytes"]}')
            if weights != op['weights']:
                raise AssertionError(f'{name}/{op["id"]}: 权重 {weights}，manifest {op["weights"]}')
            live = {a['tier'] for a in op['access'] if a['read'] or a.get('write')} - {'local', 'host'}
            if not live <= tiers or not tiers <= {a['tier'] for a in op['access']}:
                raise AssertionError(f'{name}/{op["id"]}: 缓存层级 {tiers}，access {op["access"]}')
            checked += 1
        if len(spec) != len(b['ops']):
            raise AssertionError(f'{name}: IR 算子数 {len(spec)} 与 manifest {len(b["ops"])} 不同')

    # ---------------- 输出 MLIR 文本
    exports = defaultdict(list)   # 块 -> 被其他块引用的本块值 key（不含层间状态）
    for user, keys in uses.items():
        for k in sorted(keys):
            if values[k][1] is None:
                continue
            prod_block = values[k][1].split('/')[0]
            if '.' in k and k not in exports[prod_block]:
                exports[prod_block].append(k)
    lines = []
    total = sum(len(b['ops']) for _, b in blocks)
    lines.append(f'// DeepSeek-V4.1-Flash 文本模型，解码一步：每条序列 1 个新 token，上下文 {context}。')
    doc = __doc__.splitlines()
    end = next(i for i, s in enumerate(doc) if s.startswith('核对'))
    lines += [('// ' + s).rstrip() for s in doc[2:end - 1]]
    lines.append(f'// 由 planner_py/examples/deepseek_mlir.py 生成；{total} 个 dsv4 算子已逐条与 manifest 核对。')
    lines.append('')
    for a, full, note in ALIASES:
        lines.append(f'!{a} = {full}'.ljust(44) + f'// {note}')
    lines.append('')
    lines.append(f'module @deepseek_v41_flash_decode attributes {{dsv4.context = {context} : i64}} {{')
    for name, b in blocks:
        lines.append(f'  // ---- {name} 的权重' + ('与缓存' if cglobals[name] else ''))
        for tid, (comps, attrs) in wglobals[name].items():
            for _, sh, el, gid in comps:
                ty = ttype(sh, el)
                lines.append(f'  ml_program.global private @{name}.{gid}(#ml_program.extern : {ty}) : {ty}'
                             + attr_text(attrs.get(gid, {})))
        for cid, (sh, el, tier) in cglobals[name].items():
            ty = ttype(sh, el)
            lines.append(f'  ml_program.global private mutable @{name}.{cid}(#ml_program.extern : {ty}) : {ty}'
                         + attr_text({'dsv4.tier': tier}))
    lines.append('')

    def ssa(block, key, local_names):
        """块内 key 的 SSA 名字（分量前缀）。"""
        return local_names.get(key, '%' + (key[len(block) + 1:] if key.startswith(block + '.') else key))

    calls = []
    for name, b in blocks:
        spec = specs[name]
        if name == 'input':
            args = ['token', 'position', 'history']
        else:
            def order(k):
                if k[0] in 'hm' and k[1:].isdigit():
                    return (0, k)
                return (1 if k.startswith('rope') else 2 if k.startswith('hash') else 3, k)
            args = sorted(uses[name], key=order)
        local = {}
        if name not in ('input', 'output'):
            i = int(name[1:])
            local[f'h{i}'], local[f'm{i}'] = '%h', '%m'
            local[f'h{i + 1}'], local[f'm{i + 1}'] = '%h_out', '%m_out'
        if name == 'output':
            local[f'h{n}'], local[f'm{n}'] = '%h', '%m'
        arg_txt, arg_types, call_args = [], [], []
        for k in args:
            comps = values[k][0]
            for suf, sh, el in comps:
                arg_txt.append(f'{ssa(name, k, local)}{suf}: {T(sh, el)}')
                arg_types.append(T(sh, el))
                call_args.append('%' + k + suf)
        if name == 'input':
            rets = ['h0', 'm0', 'rope_base', 'rope_cmp', 'rope_pair', 'hash_l1', 'hash_l14']
        elif name == 'output':
            rets = ['output.logits']
        else:
            i = int(name[1:])
            rets = [f'h{i + 1}', f'm{i + 1}'] + exports[name]
        ret_vals, ret_types, call_res = [], [], []
        for k in rets:
            for suf, sh, el in values[k][0]:
                ret_vals.append(ssa(name, k, local) + suf)
                ret_types.append(T(sh, el))
                call_res.append('%' + (k if not k.startswith('output.') else k.split('.', 1)[1]) + suf)
        fattrs = ''
        if name not in ('input', 'output'):
            fa = {'dsv4.mode': b['mode'], 'dsv4.ratio': b['ratio']}
            if b['ratio']:
                fa['dsv4.kv_source'] = f"L{b['kvOwner']}"
                fa['dsv4.index_source'] = f"L{b['indexOwner']}"
            if b['id'] in engram_layers:
                fa['dsv4.engram'] = 'true'
            fattrs = ' attributes' + attr_text(fa)
        fname = 'layer_' + name[1:] if name.startswith('L') else name
        rt = ret_types[0] if len(ret_types) == 1 else '(' + ', '.join(ret_types) + ')'
        lines.append(f'  func.func private @{fname}({", ".join(arg_txt)}) -> {rt}{fattrs} {{')
        for tid, (comps, _) in wglobals[name].items():
            for suf, sh, el, gid in comps:
                lines.append(f'    %{tid}{suf} = ml_program.global_load_const @{name}.{gid} : {ttype(sh, el)}')
        for cid, (sh, el, _) in cglobals[name].items():
            lines.append(f'    %{CACHE_SHORT[cid]} = ml_program.global_load @{name}.{cid} : {T(sh, el)}')
        for op in b['ops']:
            opname, results, operands, attrs = spec[op['id']]
            ops_txt, ops_ty = [], []
            for ref in operands:
                if ref.startswith('@'):
                    for suf, sh, el, _ in wglobals[name][ref[1:]][0]:
                        ops_txt.append('%' + ref[1:] + suf)
                        ops_ty.append(ttype(sh, el))
                    continue
                key = resolve(name, ref)
                for suf, sh, el in values[key][0]:
                    ops_txt.append(ssa(name, key, local) + suf)
                    ops_ty.append(T(sh, el))
            res_txt, res_ty = [], []
            for rname, kind in results:
                key = rname if (name == 'input' or (rname[0] in 'hm' and rname[1:].isdigit())) else f'{name}.{rname}'
                for suf, sh, el in values[key][0]:
                    res_txt.append(ssa(name, key, local) + suf)
                    res_ty.append(T(sh, el))
            a = dict(attrs)
            if op['scope'] in SCOPE:
                a = {'scope': SCOPE[op['scope']], **a}
            rty = res_ty[0] if len(res_ty) == 1 else '(' + ', '.join(res_ty) + ')'
            lines.append(f'    {", ".join(res_txt)} = "dsv4.{opname}"({", ".join(ops_txt)}){attr_text(a)}'
                         f' : ({", ".join(ops_ty)}) -> {rty}')
        for cid, (sh, el, _) in cglobals[name].items():
            short = CACHE_SHORT[cid]
            if f'{name}.{short}.1' in values:
                lines.append(f'    ml_program.global_store @{name}.{cid} = %{short}.1 : {T(sh, el)}')
        lines.append(f'    return {", ".join(ret_vals)} : {", ".join(ret_types)}')
        lines.append('  }')
        lines.append('')
        calls.append((fname, call_res, call_args, arg_types, ret_types))
    lines.append('  // 解码一步：依次调用各块；跨层的选择结果、候选块和更新后的缓存通过返回值传给后续层')
    lines.append('  func.func @decode_step(%token: tensor<1xi64>, %position: tensor<1xi32>, %history: tensor<4xi32>)'
                 ' -> tensor<1x129280xf32> {')
    for fname, res, args, aty, rty in calls:
        r = rty[0] if len(rty) == 1 else '(' + ', '.join(rty) + ')'
        lines.append(f'    {", ".join(res)} = func.call @{fname}({", ".join(args)}) : ({", ".join(aty)}) -> {r}')
    lines.append('    return %logits : tensor<1x129280xf32>')
    lines.append('  }')
    lines.append('}')
    return lines, checked, total


# ---------------------------------------------------------------- 切分标注的反向核对

GLOBAL_RE = re.compile(r'^  ml_program\.global private (mutable )?@(\w+)\.(\w+)\(#ml_program\.extern : '
                       r'tensor<([^>]*)>\) : tensor<[^>]*>(?: (\{.*\}))?$')
_KEY, _INT, _SYM = re.compile(r'[\w.]+'), re.compile(r'-?\d+'), re.compile(r'@[\w.$-]+')


def parse_attr(s):
    """解析本文件用到的 MLIR 属性子集：字典、数组、字符串、整数、符号引用（返回 ('sym', 名字)）。"""
    pos = 0

    def skip():
        nonlocal pos
        while pos < len(s) and s[pos] == ' ':
            pos += 1

    def expect(c):
        nonlocal pos
        skip()
        if s[pos] != c:
            raise ValueError(f'属性第 {pos} 个字符应为 {c}：{s}')
        pos += 1

    def value():
        nonlocal pos
        skip()
        c = s[pos]
        if c in '{[':
            close, out = ('}', {}) if c == '{' else (']', [])
            pos += 1
            skip()
            if s[pos] == close:
                pos += 1
                return out
            while True:
                skip()
                if close == '}':
                    m = _KEY.match(s, pos)
                    pos = m.end()
                    expect('=')
                    out[m.group()] = value()
                else:
                    out.append(value())
                skip()
                if s[pos] == ',':
                    pos += 1
                    continue
                expect(close)
                return out
        if c == '"':
            end = s.index('"', pos + 1)
            v, pos = s[pos + 1:end], end + 1
            return v
        m = (_SYM if c == '@' else _INT).match(s, pos)
        pos = m.end()
        return ('sym', m.group()[1:]) if c == '@' else int(m.group())

    v = value()
    skip()
    if pos != len(s):
        raise ValueError('属性尾部有多余内容：' + s)
    return v


def parse_globals(text):
    """MLIR 文本里的权重全局量（不含可变的缓存）：(块, 张量) -> (形状, dsv4 属性)。"""
    found = {}
    for line in text.splitlines():
        g = GLOBAL_RE.match(line)
        if g and not g.group(1):
            shape = [int(x) for x in g.group(4).split('x')[:-1]]
            found[(g.group(2), g.group(3))] = (shape, parse_attr(g.group(5)) if g.group(5) else {})
    return found


def check_split(text, m):
    """只看 MLIR 文本，反推每个权重的切分信息，与 manifest 及求解器的决策域逐项比较。"""
    graph = compile_graph(m)
    has_experts = (m['config'].get('experts') or 0) > 0
    found = parse_globals(text)
    counts, by_id = defaultdict(int), defaultdict(list)
    for cb in graph['blocks']:
        name = cb['name']
        for w in cb['weights']:
            t = w['t']
            where = f'{name}/{t["id"]}'
            if (name, t['id']) not in found:
                raise AssertionError(where + '：MLIR 里没有这个全局量')
            shape, a = found.pop((name, t['id']))

            def sym(key):
                v = a.get(key)
                if v is None or not isinstance(v, tuple):
                    return v
                blk, tid = v[1].split('.', 1)
                if blk != name:
                    raise AssertionError(f'{where}：{key} 指向别的块 {v[1]}')
                return tid

            if sym('dsv4.shard_with') != t.get('shardWith'):
                raise AssertionError(f'{where}：shard_with 为 {sym("dsv4.shard_with")}，manifest {t.get("shardWith")}')
            if t.get('shardWith'):
                counts['shard_with'] += 1
                continue
            scope = {'seq': 'sequence'}.get(a.get('dsv4.scope'), a.get('dsv4.scope', 'dense'))
            rep = sym('dsv4.replicate_with')
            rep = 'sequence' if rep == 'seq' else rep
            if scope != t['scope'] or rep != w['replica']:
                raise AssertionError(f'{where}：scope/replicate_with 为 {scope}/{rep}，'
                                     f'manifest {t["scope"]}，求解器 {w["replica"]}')
            split = a.get('dsv4.split')
            if scope == 'host' or rep:
                if split is not None or t['id'] in cb['choices']:
                    raise AssertionError(where + '：主机侧或跟随的权重不应有自己的切分')
                if scope == 'host' and shape[0] != t['shape'][0]:
                    raise AssertionError(where + '：主机表的行数不符')
                counts['host' if scope == 'host' else 'replicate_seq' if rep == 'sequence' else 'replicate'] += 1
                continue
            axes = [x for x in ('output', 'input') if x in (split or {})]
            if axes != t['axes']:
                raise AssertionError(f'{where}：可切轴 {axes}，manifest {t["axes"]}')
            copies = a.get('dsv4.copies', 1)
            cut = set()
            for x in axes:
                d, extent = split[x]['dims'], numel([shape[i] for i in split[x]['dims']])
                if extent != t['dims'][x] or split[x]['grain'] != t['grain'][x]:
                    raise AssertionError(f'{where}：{x} 轴 {extent}/{split[x]["grain"]}，'
                                         f'manifest {t["dims"][x]}/{t["grain"][x]}')
                cut |= set(d)
            if copies != t.get('copies', 1) or (copies > 1 and (shape[0] != copies or 0 in cut)):
                raise AssertionError(f'{where}：副本 {copies}，manifest {t.get("copies", 1)}')
            # 求解器用到的输出元素数（graphcost 由 logicalShape 得出）与分组结构
            ls = t.get('logicalShape')
            out_dims = split['output']['dims']
            out_elems = split['output'].get('used', numel([shape[i] for i in out_dims]))
            groups = ((shape[out_dims[0]], shape[out_dims[-1]])
                      if out_dims != list(range(out_dims[0], out_dims[-1] + 1)) else None)
            want_elems = (ls[0] * ls[1] if len(ls) == 3 else ls[0]) if ls else t['dims']['output']
            want_groups = (ls[0], ls[1]) if ls and len(ls) == 3 else None
            if out_elems != want_elems or groups != want_groups:
                raise AssertionError(f'{where}：输出元素/分组 {out_elems}/{groups}，manifest {want_elems}/{want_groups}')
            # 按求解器的规则（graphdomains.domain）重建决策域
            pools = [scope] if scope in ('routed', 'shared') else SCOPES if has_experts else ['all']
            choices = [{'scope': p, 'axis': x} for p in pools for x in axes]
            if choices != w['choices']:
                raise AssertionError(f'{where}：决策域 {choices}，求解器 {w["choices"]}')
            by_id[t['id']].append(choices)
            counts['split'] += 1
    if found:
        raise AssertionError(f'MLIR 里多出 {len(found)} 个权重全局量，例如 {next(iter(found))}')
    # 各层同名且决策域相同的权重共用一个决策（graphdomains.compile_graph 的规则）
    counts['domains'] = sum(1 if all(c == v[0] for c in v) else len(v) for v in by_id.values())
    if counts['domains'] != len(graph['domains']):
        raise AssertionError(f'决策变量 {counts["domains"]} 个，求解器 {len(graph["domains"])} 个')
    return counts


def verify(text):
    """若装了 MLIR Python 绑定（如 pip install iree-base-compiler），解析并验证整个模块。"""
    try:
        from iree.compiler import ir
    except ImportError:
        try:
            from mlir import ir
        except ImportError:
            return '未安装 MLIR Python 绑定，跳过解析验证（pip install iree-base-compiler）'
    ctx = ir.Context()
    ctx.allow_unregistered_dialects = True
    module = ir.Module.parse(text, ctx)
    counts = defaultdict(int)

    def walk(op):
        counts[op.operation.name] += 1
        for region in op.regions:
            for block in region.blocks:
                for child in block.operations:
                    walk(child)
    walk(module.operation)
    dsv4 = sum(v for k, v in counts.items() if k.startswith('dsv4.'))

    def py(a):
        """MLIR 属性 → 与 parse_attr 相同的 Python 值。"""
        if hasattr(a, 'maybe_downcast'):
            a = a.maybe_downcast()
        for cls, conv in ((ir.DictAttr, lambda d: {d[i].name: py(d[i].attr) for i in range(len(d))}),
                          (ir.ArrayAttr, lambda x: [py(x[i]) for i in range(len(x))]),
                          (ir.FlatSymbolRefAttr, lambda x: ('sym', x.value)),
                          (ir.IntegerAttr, lambda x: x.value),
                          (ir.StringAttr, lambda x: x.value)):
            if isinstance(a, cls):
                return conv(a)
            if hasattr(cls, 'isinstance') and cls.isinstance(a):
                return conv(cls(a))
        raise TypeError('未预期的属性 ' + str(a))

    # 用 MLIR 自己读出的权重全局量属性，与脚本里的简易解析器逐个比较
    seen = {}
    for op in module.body.operations:
        o = op.operation
        if o.name != 'ml_program.global' or 'is_mutable' in o.attributes:
            continue
        at = o.attributes
        blk, tid = py(at['sym_name']).split('.', 1)
        ty = ir.RankedTensorType(ir.TypeAttr(at['type']).value)
        seen[(blk, tid)] = (list(ty.shape), {at[i].name: py(at[i].attr) for i in range(len(at))
                                             if at[i].name.startswith('dsv4.')})
    same = seen == parse_globals(text)
    return (f'MLIR 解析与验证{"通过" if module.operation.verify() else "失败"}：{dsv4} 个 dsv4 算子，'
            f'{counts["func.func"]} 个函数，{counts["ml_program.global"]} 个全局量；'
            f'MLIR 读出的 {len(seen)} 个权重全局量的切分属性与脚本解析的{"一致" if same else "不一致"}')


def main():
    lines, checked, total = build()
    text = '\n'.join(lines) + '\n'
    path = sys.argv[1] if len(sys.argv) > 1 else None
    if path:
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(text)
    print(f'{checked}/{total} 个 dsv4 算子与 manifest 核对一致；{len(lines)} 行'
          + (f'，已写入 {path}' if path else ''))
    c = check_split(text, build_manifest(131072))
    print(f'切分标注反向核对一致：{c["split"]} 个权重有自己的切分（归成 {c["domains"]} 个决策变量），'
          f'{c["shard_with"]} 个缩放跟随载荷，{c["replicate"]} 个小向量随主权重复制，'
          f'{c["replicate_seq"]} 个每核一份，{c["host"]} 个在主机侧')
    print(verify(text))


if __name__ == '__main__':
    main()
