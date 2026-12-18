"""示例：用张量级 IR 作为图求解器的输入。

求解器（graphdomains / graphcost / graphsolve）只认 manifest：按块组织的逻辑算子 DAG，
权重是带切分标注的张量，算子带 kind、边上的字节数、flops 和缓存访问量。
本示例写一个最小的“前端”：读入 MLIR 风格的张量级 IR（SSA，每个值带 shape/dtype），
按固定规则降级成 manifest，再交给求解器。

  1. 一致性：DeepSeek 第 0 层的 wq_a、wq_b 两个矩阵乘，用 IR 写出后降级，
     与 manifest.mjs 手写的记录逐字段相同。
  2. 端到端：一个 Llama 式稠密模型（28 层）整图从 IR 降级，直接求解出 TPOT 与切分方案。

运行（在 planner_py 的上一级目录）：python3 -m planner_py.examples.tensor_ir_demo
"""
import json
import re

from planner_py.graphcost import evaluate_graph, tensor_domains
from planner_py.graphsolve import solve_graph
from planner_py.manifest import build_manifest
from planner_py.params import default_config

SIZE = {'bf16': 2, 'fp32': 4, 'int32': 4, 'fp8': 1, 'ue8m0': 1}
MX = 32  # mxfp8：fp8 载荷 + 每 32 个元素一个 ue8m0 缩放

# ---------------------------------------------------------------- 示例 IR

DENSE_MODEL = r'''
# 张量级 IR：每条序列每步解码 1 个 token；ctx 是符号维，降级时绑定。
# matmul(%x: [M, K], @W: [K, N]) -> [M, N]
block input {
  param @tok_emb : [128256, 3072] bf16
  %tok = arg : [1] int32
  %x   = embedding(%tok, @tok_emb)               : [1, 3072] bf16
  out %x
}
block layer x28 {
  in    %x : [1, 3072] bf16
  param @attn_norm : [3072]        bf16
  param @wqkv      : [3072, 5120]  bf16
  param @wo        : [3072, 3072]  bf16
  param @ffn_norm  : [3072]        bf16
  param @w13       : [3072, 16384] bf16
  param @w2        : [8192, 3072]  bf16
  cache %kv        : [ctx, 8, 2, 128] bf16 {tier=window}
  %h   = rms_norm(%x, @attn_norm)                 : [1, 3072]  bf16
  %qkv = matmul(%h, @wqkv)                        : [1, 5120]  bf16
  %kvw = cache_append(%qkv, %kv)                  : token
  %att = attention(%qkv, %kv, %kvw) {heads=24}    : [1, 3072]  bf16
  %o   = matmul(%att, @wo)                        : [1, 3072]  bf16
  %x1  = add(%x, %o)                              : [1, 3072]  bf16
  %h1  = rms_norm(%x1, @ffn_norm)                 : [1, 3072]  bf16
  %gu  = matmul(%h1, @w13)                        : [1, 16384] bf16
  %a   = swiglu(%gu)                              : [1, 8192]  bf16
  %d   = matmul(%a, @w2)                          : [1, 3072]  bf16
  %y   = add(%x1, %d)                             : [1, 3072]  bf16
  out %y
}
block output {
  in    %x : [1, 3072] bf16
  param @final_norm : [3072]         bf16
  param @lm_head    : [3072, 128256] bf16
  %h      = rms_norm(%x, @final_norm)            : [1, 3072]   bf16
  %logits = matmul(%h, @lm_head)                 : [1, 128256] fp32
  out %logits
}
'''

# DeepSeek-V4.1-Flash 第 0 层 Q 路径中的两个矩阵乘（%hc_attn、%q_norm 是上游算子的输出）
DEEPSEEK_Q = r'''
block layer x1 {
  in    %hc_attn : [1, 5120] mxfp8
  in    %q_norm  : [1, 1280] mxfp8
  param @wq_a : [5120, 1280]  mxfp8
  param @wq_b : [1280, 32768] mxfp8
  %wq_a = matmul(%hc_attn, @wq_a)                : [1, 1280]  bf16
  %wq_b = matmul(%q_norm, @wq_b)                 : [1, 32768] bf16
}
'''

# ---------------------------------------------------------------- 解析

_DIMS = r'\[([^\]]*)\]\s*(\w+)'


def parse(text):
    blocks, cur = [], None
    for raw in text.splitlines():
        line = raw.split('#')[0].strip()
        if not line:
            continue
        if m := re.fullmatch(r'block (\w+)(?: x(\d+))? \{', line):
            cur = {'name': m[1], 'repeat': int(m[2] or 1), 'params': {}, 'caches': {}, 'values': {},
                   'ins': [], 'outs': [], 'ops': []}
            blocks.append(cur)
        elif line == '}':
            cur = None
        elif m := re.fullmatch(r'param\s+@(\w+)\s*:\s*' + _DIMS, line):
            cur['params'][m[1]] = (m[2], m[3])
        elif m := re.fullmatch(r'cache\s+%(\w+)\s*:\s*' + _DIMS + r'\s*\{tier=(\w+)\}', line):
            cur['caches'][m[1]] = (m[2], m[3], m[4])
        elif m := re.fullmatch(r'in\s+%(\w+)\s*:\s*' + _DIMS, line):
            cur['values'][m[1]] = (m[2], m[3])
            cur['ins'].append(m[1])
        elif m := re.fullmatch(r'out\s+%(\w+)', line):
            cur['outs'].append(m[1])
        elif m := re.fullmatch(r'%(\w+)\s*=\s*arg\s*:\s*' + _DIMS, line):
            cur['values'][m[1]] = (m[2], m[3])
        elif m := re.fullmatch(r'%(\w+)\s*=\s*(\w+)\(([^)]*)\)\s*(?:\{([^}]*)\})?\s*:\s*(?:' + _DIMS + r'|token)', line):
            attrs = dict(kv.split('=') for kv in (m[4] or '').replace(' ', '').split(',') if kv)
            cur['ops'].append({'result': m[1], 'op': m[2], 'args': [a.strip() for a in m[3].split(',')],
                               'attrs': {k: int(v) for k, v in attrs.items()}})
            cur['values'][m[1]] = (m[5], m[6]) if m[5] is not None else None
        else:
            raise SyntaxError('无法解析：' + raw)
    return blocks


def shape_of(dims, ctx):
    return [ctx if d.strip() == 'ctx' else int(d) for d in dims.split(',')]


def numel(shape):
    n = 1
    for d in shape:
        n *= d
    return n


def nbytes(shape, dtype):
    n = numel(shape)
    return n + n // MX if dtype == 'mxfp8' else n * SIZE[dtype]


# ---------------------------------------------------------------- 降级规则

def weight_tensors(name, shape, dtype, role):
    """权重张量与它的合法切轴。矩阵乘的 K 是 input 轴、N 是 output 轴（GEMV 的两种切法）。"""
    if role == 'matmul':
        k, n = shape
        grain = MX if dtype == 'mxfp8' else 1
        base = {'scope': 'dense', 'copies': 1, 'axes': ['output', 'input'], 'dims': {'output': n, 'input': k},
                'grain': {'output': 1, 'input': grain}, 'logicalShape': [n, k]}
    else:  # 向量参数（RMS 的 gamma）或查找表：只按行（output）切
        base = {'scope': 'dense', 'copies': 1, 'axes': ['output'], 'dims': {'output': shape[0]},
                'grain': {'output': 1}}
    if dtype != 'mxfp8':
        return [{'id': name, 'shape': shape, 'dtype': dtype, 'bytes': nbytes(shape, dtype), **base}]
    scale_shape = [shape[0] // MX, *shape[1:]]
    return [{'id': name, 'shape': shape, 'dtype': 'fp8', 'bytes': numel(shape), **base},
            {'id': name + '_scale', 'shape': scale_shape, 'dtype': 'ue8m0', 'bytes': numel(scale_shape),
             **base, 'shardWith': name}]


KIND = {'matmul': 'matmul', 'rms_norm': 'rms_quant', 'add': 'elementwise', 'swiglu': 'swiglu_quant',
        'embedding': 'lookup', 'cache_append': 'cache_write', 'attention': 'attention'}


def flops_of(op, ins, out, cache_shape):
    kind = op['op']
    if kind == 'matmul':
        (m, k), (_, n) = ins[0], ins[1]
        return 2 * m * k * n
    if kind == 'attention':  # QK 与 PV 的乘加 + softmax 估计
        rows, head_dim = cache_shape[0], cache_shape[-1]
        h = op['attrs']['heads']
        return 4 * h * head_dim * rows + 5 * h * rows
    if kind == 'cache_append':  # RoPE 估计
        return 3 * numel(cache_shape[1:]) // 2
    n = numel(out) if out else 0
    return {'rms_norm': 4 * n, 'add': n, 'swiglu': 5 * n}.get(kind, 0)


def lower_block(b, ctx, block_name, prev_out):
    """一个块实例 → manifest 块；返回 (块, 本块对外依赖, 本块输出的生产者)。"""
    tensors, ops, deps, producer = [], [], [], {}
    params = {k: (shape_of(d, ctx), t) for k, (d, t) in b['params'].items()}
    caches = {k: (shape_of(d, ctx), t, tier) for k, (d, t, tier) in b['caches'].items()}
    values = {k: (shape_of(*v[:1], ctx) if v else None, v[1] if v else None) for k, v in b['values'].items()}
    declared = set()
    cache_bytes = {'window': 0, 'index': 0, 'history': 0, 'state': 0}
    for shape, dtype, tier in caches.values():
        cache_bytes[tier] += nbytes(shape, dtype)
    for op in b['ops']:
        oid = op['result']
        weights, edges, access, in_bytes, in_shapes, cache_shape = [], [], [], 0, [], None
        for a in op['args']:
            name = a[1:]
            if a.startswith('@'):
                shape, dtype = params[name]
                in_shapes.append(shape)
                if name not in declared:
                    tensors += weight_tensors(name, shape, dtype, op['op'])
                    declared.add(name)
                weights += [name] + ([name + '_scale'] if dtype == 'mxfp8' else [])
            elif name in caches:
                cache_shape, dtype, tier = caches[name]
                total = nbytes(cache_shape, dtype)
                access.append({'tier': tier, 'read': 0 if op['op'] == 'cache_append' else total,
                               'write': total // cache_shape[0] if op['op'] == 'cache_append' else 0})
            else:
                shape, dtype = values[name]
                size = nbytes(shape, dtype) if shape else 0  # token 只表达先后，0 字节
                if shape:
                    in_shapes.append(shape)
                in_bytes += size
                if name in producer:
                    edges.append({'from': producer[name], 'bytes': size})
                elif name in b['ins'] and prev_out:
                    deps.append({'from': prev_out, 'to': block_name + '/' + oid, 'bytes': size, 'kind': 'state'})
        out_shape, out_dtype = values[oid]
        record = {'id': oid, 'kind': KIND[op['op']],
                  'scope': 'sequence' if cache_shape else 'dense',
                  'weights': weights, 'edges': edges, 'deps': [e['from'] for e in edges],
                  'inputBytes': in_bytes, 'outputBytes': nbytes(out_shape, out_dtype) if out_shape else 0,
                  'flops': flops_of(op, in_shapes, out_shape, cache_shape), 'access': access,
                  'readWeights': op['op'] != 'embedding'}
        if op['op'] == 'embedding':  # 只读一行
            record['access'] = [{'tier': 'local', 'read': params[op['args'][1][1:]][0][1] * 2, 'write': 0}]
        ops.append(record)
        producer[oid] = oid
    out = producer.get(b['outs'][0]) if b['outs'] else None
    block = {'tensors': tensors, 'ops': ops, 'cacheBytes': cache_bytes}
    return block, deps, (block_name + '/' + out) if out else None


def lower(text, ctx, config):
    manifest = {'context': ctx, 'config': config, 'input': {'id': 'input', 'tensors': [], 'ops': []},
                'layers': [], 'output': {'id': 'output', 'tensors': [], 'ops': []}, 'dependencies': []}
    prev = None
    for b in parse(text):
        for i in range(b['repeat']):
            if b['name'] == 'layer':
                name, slot = 'L' + str(len(manifest['layers'])), None
            else:
                name, slot = b['name'], b['name']
            block, deps, prev = lower_block(b, ctx, name, prev)
            manifest['dependencies'] += deps
            if slot:
                block.pop('cacheBytes')
                manifest[slot] = {'id': slot, **block}
            else:
                manifest['layers'].append({'id': len(manifest['layers']), 'mode': 'dense', **block})
    return manifest


# ---------------------------------------------------------------- 演示

def check_deepseek():
    """IR 降级出的 wq_a / wq_b 与 manifest.mjs 手写记录逐字段比较。"""
    lowered = lower(DEEPSEEK_Q, 131072, {})['layers'][0]
    real = build_manifest()['layers'][0]
    op_keys = ['kind', 'scope', 'weights', 'inputBytes', 'outputBytes', 'flops', 'access']
    t_keys = ['shape', 'dtype', 'bytes', 'scope', 'copies', 'axes', 'dims', 'grain', 'logicalShape']
    rows = []
    for oid in ['wq_a', 'wq_b']:
        mine = next(o for o in lowered['ops'] if o['id'] == oid)
        hand = next(o for o in real['ops'] if o['id'] == oid)
        diff = [k for k in op_keys if mine[k] != hand[k]]
        if sum(e['bytes'] for e in hand['edges']) != mine['inputBytes']:  # 手写边的字节 = IR 中输入值的字节
            diff.append('edges.bytes')
        for tid in hand['weights']:
            t1 = next(t for t in lowered['tensors'] if t['id'] == tid)
            t2 = next(t for t in real['tensors'] if t['id'] == tid)
            diff += [tid + '.' + k for k in t_keys if t1.get(k) != t2.get(k)]
        rows.append((oid, diff))
    return rows


def main():
    print('== 1. 与手写 manifest 对照（DeepSeek 第 0 层）')
    for oid, diff in check_deepseek():
        print(f'  {oid}: ' + ('全部字段一致' if not diff else '不同：' + ', '.join(diff)))

    print('\n== 2. 稠密模型：IR → manifest → 求解')
    cfg = default_config({'net': 'pypto'})
    ctx, S = 4096, 4
    m = lower(DENSE_MODEL, ctx, {'name': 'dense-demo', 'experts': 0, 'topE': 0, 'layers': 28, 'hidden': 3072})
    n_ops = sum(len(b['ops']) for b in [m['input'], *m['layers'], m['output']])
    print(f"  降级得到 {len(m['layers'])} 层、{n_ops} 个算子、{len(m['dependencies'])} 条跨块依赖、"
          f"{len(tensor_domains(m))} 个切分决策坐标")
    print('  L0/qkv 降级后的算子记录：')
    print('   ', json.dumps(next(o for o in m['layers'][0]['ops'] if o['id'] == 'qkv'), ensure_ascii=False))
    r = solve_graph(cfg, m, {'ctx': [ctx] * S}, {'maxEvaluations': 160})
    if not r['feasible']:
        print('  不可行：', r.get('reasons'))
        return
    best = r['best']
    plan = best['plan']
    print(f"  S={S}、ctx={ctx}：TPOT {best['tpot']:.1f} μs，W={plan['W']}，sync={plan['sync']}，"
          f"每序列核数 {plan['groups']}，评估 {r['search']['evaluations']} 次")
    print('  L0 权重切分：', ', '.join(f"{p['id']}={p['scope']}/{p['axis']}"
                                  for p in best['placements'] if p['block'] == 'L0'))
    d = evaluate_graph(cfg, m, plan, True)
    print('  L0 各算子耗时（μs）：')
    for o in d['layers'][0]['ops']:
        if o['wave'] == 0:
            print(f"    {o['id']:5s} {o['kind']:13s} {o['duration']:8.3f}  "
                  f"读 {o['readUs']:.3f} 算 {o['computeUs']:.3f} 网 {o['networkUs']:.3f}")


if __name__ == '__main__':
    main()
