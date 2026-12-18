"""把当前实例（DeepSeek-V4.1-Flash 文本模型解码一步）写成张量级 IR，并逐条与 manifest 核对。

IR 记法（与 tensor_ir_demo.py 相同）：
  %值 = 算子(操作数, ...) {属性} : 结果类型
  @名字 权重；!名字 KV 缓存；%名字 激活；token 表示只传先后、不传数据的依赖
  matmul(%x:[1,K], @W:[K,N]) -> [1,N]；分组矩阵乘的权重写成 [G,K,N]
  mxfp8 = fp8 载荷 + 每 32 个元素 1 字节缩放；mxfp4 = 4 位载荷 + 每 32 个元素 1 字节缩放
  {seq} 按序列在各自核组上执行；{host} 在主机侧；{shared}/{routed} 共享/路由专家核池

核对内容（每条 IR 语句）：结果字节 = manifest 的 outputBytes；按生产者分组的操作数字节
= manifest 的入边与跨块依赖字节；操作数总字节 = inputBytes；权重列表（载荷+缩放）一致；
引用的缓存层级覆盖 access 里非零的读写。权重声明的字节 = 载荷与缩放张量字节之和。

运行：python3 -m planner_py.examples.deepseek_ir [输出文件]
（仓库里的 deepseek_v41_flash_decode_ir.txt 就是它的输出）
"""
import sys
from collections import defaultdict

from planner_py.manifest import build_manifest

ELEM = {'bf16': 2, 'f32': 4, 'i32': 4, 'i64': 8, 'i16': 2, 'u8': 1, 'ue8m0': 1, 'fp8': 1}
DTYPE = {'bf16': 'bf16', 'fp32': 'f32', 'int32': 'i32', 'int64': 'i64', 'int16': 'i16',
         'uint8': 'u8', 'ue8m0': 'ue8m0', 'fp8': 'fp8'}
SCOPE = {'sequence': 'seq', 'host': 'host', 'shared': 'shared', 'routed': 'routed'}


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def nbytes(shape, dt):
    if dt == 'token':
        return 0
    n = numel(shape)
    if dt == 'mxfp8':
        return n + n // 32
    if dt == 'mxfp4':
        return n // 2 + n // 32
    return n * ELEM[dt]


def ty(shape, dt):
    return 'token' if dt == 'token' else '[' + ','.join(str(d) for d in shape) + '] ' + dt


LEGEND = [
    '# 记法：%值 = 算子(操作数, ...) {属性} : 结果类型',
    '#   %名字 激活；@名字 权重；!名字 KV 缓存；%L2.sel、!L2.compressed_cache 指第 2 层的值或缓存',
    '#   token：只表示先后顺序、不传数据的依赖',
    '#   matmul(%x:[1,K], @W:[K,N]) -> [1,N]；分组矩阵乘的权重写成 [G,K,N]',
    '#   mxfp8 = fp8 载荷 + 每 32 个元素 1 字节缩放；mxfp4 = 4 位载荷 + 每 32 个元素 1 字节缩放',
    '#   {seq} 按序列在各自核组上执行；{host} 主机侧；{shared} 共享专家核池；{routed} 路由专家核池',
    '#   384 x [...]：每个路由专家一份；@routed_w1[%eid]：取本路由选中的专家',
    '#   路由专家支路按“一个 token 发往一个专家”写一次；%yr*6 表示收回 6 个路由的结果',
    '#   层间传 %h{i}（4 路 HC 状态，[4,5120] f32）与 %m{i}（[4] f32 混合系数）',
]


# ---------------------------------------------------------------- 各块的 IR 语句

def input_spec():
    return {
        'embedding': ('embed_hc', [('h0', [4, 5120], 'f32'), ('m0', [4], 'f32')],
                      ['%token', '@target_embedding_weight']),
        'rope_rows': ('rope_rows', [('rope_base', [64], 'f32'), ('rope_cmp', [64], 'f32'),
                                    ('rope_pair', [64], 'f32')], ['%position', '@qkv_rope_tables']),
        'map_history': ('token_map', [('ngram', [4], 'i32')], ['%history', '@engram_token_map']),
        'engram_hash': ('ngram_hash', [('hash_l1', [24], 'i32'), ('hash_l14', [24], 'i32')],
                        ['%ngram', '@engram_multipliers', '@engram_primes', '@engram_offsets']),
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
        S['engram_lookup'] = ('host_gather', [('eg', [1, 6144], 'mxfp8')], [f'%hash_l{i}', '@engram_payload'])
        S['engram_project'] = ('matmul', [('egp', [1, 25600], 'bf16')], ['%eg', '@engram_wkv'])
        S['engram_gate'] = ('engram_gate', [('hg', [4, 5120], 'f32'), ('mg', [4], 'f32')],
                            [h, m, '%egp', '@engram_weight'])
        h, m = '%hg', '%mg'
    S['hc_attn'] = ('hc_pre', [('res_a', [4, 5120], 'bf16'), ('mix_a', [24], 'f32'),
                               ('xn_a', [1, 5120], 'bf16'), ('xq_a', [1, 5120], 'mxfp8')],
                    [h, m, '@hc_attn_fn', '@hc_attn_scale', '@hc_attn_base', '@attn_norm_weight'])
    S['wq_a'] = ('matmul', [('qa', [1, 1280], 'bf16')], ['%xq_a', '@wq_a'])
    S['wkv'] = ('matmul', [('kv', [1, 512], 'bf16')], ['%xq_a', '@wkv'])
    S['q_norm'] = ('rms_norm_quant', [('qn', [1, 1280], 'mxfp8')], ['%qa', '@q_norm_weight'])
    S['wq_b'] = ('matmul', [('q', [1, 32768], 'bf16')], ['%qn', '@wq_b'])
    S['window_publish'] = ('window_write', [('win', None, 'token')], ['%kv', tok, '@kv_norm_weight', '!window_cache'])
    if mode in ('full', 'reindex'):
        S['index_wq_b'] = ('matmul', [('iq', [1, 4096], 'bf16')], ['%qn', '@index_wq_b'])
        S['index_query'] = ('rope_quant', [('iqp', [32, 128], 'mxfp4')], ['%iq', tok])
        S['index_weights_proj'] = ('matmul', [('iw', [1, 32], 'bf16')], ['%xn_a', '@index_weights_proj'])
    if mode == 'full':
        if even:
            S['compressor_wkv'] = ('matmul', [('ckv', [1, 512], 'f32')], ['%xn_a', '@compressor_wkv'])
            S['compressor_wgate'] = ('matmul', [('cg', [1, 512], 'f32')], ['%xn_a', '@compressor_wgate'])
            cin = ['%ckv', '%cg']
        else:
            S['c1a_compressor_wkv'] = ('matmul', [('ckv', [1, 512], 'bf16')], ['%xn_a', '@c1a_compressor_wkv'])
            cin = ['%ckv']
        caches = ['!compressed_cache'] + (['!state_cache'] if even else [])
        S['compressed_publish'] = ('compress_write', [('ck', [1, 512], 'bf16'), ('cw', None, 'token')],
                                   cin + [pub, '@compressor_norm_weight'] + caches, f'ratio={ratio}')
        S['index_wk'] = ('matmul', [('ik', [1, 128], 'bf16')], ['%ck', '@index_wk'])
        S['index_publish'] = ('index_write', [('iwr', None, 'token')],
                              ['%ik', pub, '@index_norm_weight', '!index_cache', '!index_cache_scale'])
    if mode in ('full', 'reindex'):
        outs = [('sel', [512], 'i32')]
        if i == cand_layer:
            outs.append(('cand', [ops['index_select']['outputBytes'] // 4 - 512], 'i32'))
        if mode == 'full':
            ins = ['%iqp', '%iw', '%iwr', '!index_cache', '!index_cache_scale']
        else:
            ins = ['%iqp', '%iw', f'%L{ko}.iwr', f'%L{cand_layer}.cand',
                   f'!L{ko}.index_cache', f'!L{ko}.index_cache_scale']
        S['index_select'] = ('index_topk', outs, ins, f"k=512, rows={ops['index_select']['scoredRows']}")
    att = ['%q', tok, '%win']
    if mode in ('full', 'reindex'):
        att.append('%sel')
    elif ratio:
        att.append(f'%L{io}.sel')
    if mode == 'full':
        att.append('%cw')
    elif ratio:
        att.append(f'%L{ko}.cw')
    att += ['@attn_sink', '!window_cache']
    if ratio:
        att.append('!compressed_cache' if mode == 'full' else f'!L{ko}.compressed_cache')
    a = ops['attention']
    S['attention'] = ('sparse_attention', [('o', [1, 32768], 'mxfp8')], att,
                      f"window={a['windowRows']}, selected={a['compressedRows']}")
    S['wo_a'] = ('grouped_matmul', [('oa', [1, 8192], 'mxfp8')], ['%o', '@wo_a'], 'groups=8')
    S['wo_b'] = ('matmul', [('ob', [1, 5120], 'bf16')], ['%oa', '@wo_b'])
    S['hc_post_attn'] = ('hc_post', [('hm', [4, 5120], 'f32'), ('mm', [4], 'f32')], ['%ob', '%res_a', '%mix_a'])
    S['hc_ffn'] = ('hc_pre', [('res_f', [4, 5120], 'bf16'), ('mix_f', [24], 'f32'),
                              ('xn_f', [1, 5120], 'bf16'), ('xq_f', [1, 5120], 'mxfp8')],
                   ['%hm', '%mm', '@hc_ffn_fn', '@hc_ffn_scale', '@hc_ffn_base', '@ffn_norm_weight'])
    S['gate'] = ('router', [('xm', [1, 5120], 'mxfp8'), ('topi', [6], 'i32'), ('topw', [6], 'f32')],
                 ['%xn_f', '@gate_weight', '@correction_bias'], 'top=6')
    S['expert_dispatch'] = ('dispatch', [('xr', [1, 5120], 'mxfp8'), ('eid', [1], 'i32'), ('ew', [1], 'f32')],
                            ['%xm', '%topi', '%topw'], 'routes=6')
    S['shared_w1'] = ('matmul', [('s1', [1, 2304], 'bf16')], ['%xm', '@shared_w1'])
    S['shared_w3'] = ('matmul', [('s3', [1, 2304], 'bf16')], ['%xm', '@shared_w3'])
    S['shared_swiglu'] = ('swiglu_quant', [('sa', [1, 2304], 'mxfp8')], ['%s1', '%s3'])
    S['shared_w2'] = ('matmul', [('ys', [1, 5120], 'bf16')], ['%sa', '@shared_w2'])
    S['routed_w1'] = ('matmul', [('r1', [1, 2304], 'bf16')], ['%xr', '@routed_w1[%eid]'])
    S['routed_w3'] = ('matmul', [('r3', [1, 2304], 'bf16')], ['%xr', '@routed_w3[%eid]'])
    S['routed_swiglu'] = ('swiglu_quant', [('ra', [1, 2304], 'mxfp8')], ['%r1', '%r3', '%ew'])
    S['routed_w2'] = ('matmul', [('yr', [1, 5120], 'bf16')], ['%ra', '@routed_w2[%eid]'])
    S['moe_combine'] = ('combine', [('moe', [1, 5120], 'bf16')], ['%ys', '%yr*6'], 'routes=6')
    S['hc_post_ffn'] = ('hc_post', [(f'h{i + 1}', [4, 5120], 'f32'), (f'm{i + 1}', [4], 'f32')],
                        ['%moe', '%res_f', '%mix_f'])
    return S


def output_spec(n_layers):
    return {
        'final_norm': ('hc_collapse_norm', [('hf', [1, 5120], 'bf16')],
                       [f'%h{n_layers}', f'%m{n_layers}', '@final_norm_weight']),
        'lm_head': ('matmul', [('logits', [1, 129280], 'f32')], ['%hf', '@lm_head']),
    }


# ---------------------------------------------------------------- 权重与缓存声明

def params(block):
    """载荷与缩放合成一个参数；矩阵写成 [K,N]（分组写成 [G,K,N]）。返回 {名字: (行, 展开的张量 id)}。"""
    scales = defaultdict(list)
    for t in block['tensors']:
        if t.get('shardWith'):
            scales[t['shardWith']].append(t)
    out = {}
    for t in block['tensors']:
        if t.get('shardWith'):
            continue
        ls = t.get('logicalShape')
        if ls is not None:
            shape = [ls[0], t['dims']['input'], ls[1]] if len(ls) == 3 else [t['dims']['input'], t['dims']['output']]
        else:
            shape = list(t['shape'])
        sc = scales[t['id']]
        dt = ('mxfp4' if t.get('encoding') else 'mxfp8') if sc else DTYPE[t['dtype']]
        total = t['bytes'] + sum(s['bytes'] for s in sc)
        if nbytes(shape, dt) != total:
            raise AssertionError(f"{t['id']}: 声明 {ty(shape, dt)} 为 {nbytes(shape, dt)} 字节，manifest 为 {total}")
        attrs = [SCOPE[t['scope']]] if t['scope'] in SCOPE else []
        copies = t.get('copies', 1)
        lead = f'{copies} x ' if copies > 1 else ''
        note = ''
        if t['id'] == 'engram_wkv':
            note = '   # N 补齐到 25792，只用前 25600 列'
        line = f"param @{t['id']} : {lead}{ty(shape, dt)}" + (' {' + ', '.join(attrs) + '}' if attrs else '') + note
        out[t['id']] = (line, [t['id']] + [s['id'] for s in sc])
    return out


def caches(block):
    out = {}
    for c in block.get('cacheTensors') or []:
        out[c['id']] = (f"cache !{c['id']} : {ty(c['shape'], DTYPE[c['dtype']])} {{tier={c['tier']}}}", c['tier'])
    return out


# ---------------------------------------------------------------- 生成与核对

def build(context=131072):
    m = build_manifest(context)
    f_cand = 20
    engram_layers = m['config']['engramLayerIds']
    deps_to = defaultdict(list)
    for d in m['dependencies']:
        deps_to[d['to']].append(d)
    blocks = [('input', m['input'])] + [('L' + str(L['id']), L) for L in m['layers']] + [('output', m['output'])]
    values = {'token': ([1], 'i64', None), 'position': ([1], 'i32', None), 'history': ([4], 'i32', None)}
    cache_tier = {}
    for name, b in blocks:
        for cid, (_, tier) in caches(b).items():
            cache_tier[name + '.' + cid] = tier
    lines, checked = [], 0
    lines.append('# DeepSeek-V4.1-Flash 文本模型，解码一步：每条序列 1 个新 token，上下文 %d。' % context)
    lines += LEGEND
    lines.append('# 由 planner_py/examples/deepseek_ir.py 生成；%d 条语句已逐条与 manifest 核对。' % sum(
        len(b['ops']) for _, b in blocks))
    lines.append('')
    for name, b in blocks:
        ops = {o['id']: o for o in b['ops']}
        if name == 'input':
            spec, title = input_spec(), 'input'
        elif name == 'output':
            spec, title = output_spec(len(m['layers'])), 'output'
        else:
            spec = layer_spec(b, ops, f_cand, engram_layers)
            title = f"{name}  mode={b['mode']} ratio={b['ratio']} kv源=L{b['kvOwner']} 索引源=L{b['indexOwner']}" \
                if b['ratio'] else f"{name}  mode={b['mode']}（只有滑窗）"
            if b['id'] in engram_layers:
                title += ' +Engram'
        lines.append(f'# ===== {title} =====')
        ps = params(b)
        lines += [p for p, _ in ps.values()]
        cs = caches(b)
        lines += [c for c, _ in cs.values()]
        if name == 'input':
            lines += ['arg   %token    : [1] i64     # 本步 token', 'arg   %position : [1] i32     # 位置',
                      'arg   %history  : [4] i32     # 最近 4 个 token（Engram n-gram）']
        for op in b['ops']:
            if op['id'] not in spec:
                raise AssertionError(f"{name}/{op['id']} 没有对应的 IR 语句")
            entry = spec.pop(op['id'])
            opname, results, operands = entry[:3]
            attrs = [SCOPE[op['scope']]] if op['scope'] in SCOPE else []
            if len(entry) > 3:
                attrs.append(entry[3])
            # 结果字节
            out_b = sum(nbytes(s, d) for _, s, d in results)
            if out_b != op['outputBytes']:
                raise AssertionError(f"{name}/{op['id']}: 结果 {out_b} 字节，manifest {op['outputBytes']}")
            # 操作数：按生产者分组的字节、总字节、权重、缓存
            expect, got, in_b, weights, tiers = defaultdict(int), defaultdict(int), 0, [], set()
            for e in op['edges']:
                expect[name + '/' + e['from']] += e['bytes']
            for d in deps_to[name + '/' + op['id']]:
                expect[d['from']] += d['bytes']
            for ref in operands:
                if ref.startswith('%'):
                    key, mult = (ref[1:].split('*') + ['1'])[:2]
                    key = key if '.' in key or key in values and name + '.' + key not in values else name + '.' + key
                    if key not in values:
                        key = ref[1:].split('*')[0]
                    shape, dt, prod = values[key]
                    size = nbytes(shape, dt) * int(mult)
                    in_b += size
                    if prod:
                        got[prod] += size
                elif ref.startswith('@'):
                    weights += ps[ref[1:].split('[')[0]][1]
                elif ref.startswith('!'):
                    key = ref[1:] if '.' in ref else name + '.' + ref[1:]
                    tiers.add(cache_tier[key])
            if dict(expect) != dict(got):
                raise AssertionError(f"{name}/{op['id']}: 入边 {dict(got)}，manifest {dict(expect)}")
            if in_b != op['inputBytes']:
                raise AssertionError(f"{name}/{op['id']}: 输入 {in_b} 字节，manifest {op['inputBytes']}")
            if weights != op['weights']:
                raise AssertionError(f"{name}/{op['id']}: 权重 {weights}，manifest {op['weights']}")
            live = {a['tier'] for a in op['access'] if a['read'] or a.get('write')} - {'local', 'host'}
            if not live <= tiers or not tiers <= {a['tier'] for a in op['access']}:
                raise AssertionError(f"{name}/{op['id']}: 缓存层级 {tiers}，access {op['access']}")
            for r, s, d in results:
                glob = name in ('input',) or (r[0] in 'hm' and r[1:].isdigit())
                values[r if glob else name + '.' + r] = (s, d, name + '/' + op['id'])
            lhs = ', '.join('%' + r for r, _, _ in results)
            call = f"{lhs} = {opname}({', '.join(operands)})" + (' {' + ', '.join(attrs) + '}' if attrs else '')
            rhs = ', '.join(ty(s, d) for _, s, d in results)
            lines.append(f'{call:<64} : {rhs}' if len(call) <= 64 else f'{call} : {rhs}')
            checked += 1
        if spec:
            raise AssertionError(f'{name}: 多出的 IR 语句 {list(spec)}')
        lines.append('')
    return m, lines, checked


def main():
    m, lines, checked = build()
    total = sum(len(b['ops']) for b in [m['input'], *m['layers'], m['output']])
    path = sys.argv[1] if len(sys.argv) > 1 else None
    text = '\n'.join(lines) + '\n'
    if path:
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(text)
    print(f'{checked}/{total} 条 IR 语句与 manifest 核对一致；{len(lines)} 行' + (f'，已写入 {path}' if path else ''))


if __name__ == '__main__':
    main()
