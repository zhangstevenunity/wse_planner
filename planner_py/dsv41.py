"""dsv41 压缩器内核族适配器（dsv41.mjs 的移植）。

C1：compress_wkv_c1_k64；C2：c2_compress。spec 只是一组声明式常量与搜索空间，
求解器在 grid 内枚举，legal 按 tile 结构约束裁剪，price 按同一套常量计价。
"""
import math
from types import MappingProxyType

from ._js import is_safe_int, stringify
from .kernels import register_kernel_family


def _freeze(d):
    return MappingProxyType(d)


DSV41_C1_COMPRESSOR = _freeze({
    'name': 'dsv41_c1_compressor',
    'kernel': 'compress_wkv_c1_k64',
    'ops': ('c1a_compressor_wkv',),
    'hidden': 5120,
    'channels': 512,
    'rows': 8,
    'kAlign': 16,
    'default': _freeze({'cores': 80, 'pes': 4, 'chunkCols': 32}),
    'grid': _freeze({'cores': (64, 80, 128, 160), 'pes': (2, 4), 'chunkCols': (16, 32, 64)}),
})

DSV41_C2_COMPRESSOR = _freeze({
    'name': 'dsv41_c2_compressor',
    'kernel': 'c2_compress',
    'ops': ('compressor_wkv', 'compressor_wgate'),
    'hidden': 5120,
    'channels': 512,
    'rows': 8,
    'pooledRows': 4,
    'kAlign': 16,
    'default': _freeze({'cores': 80, 'pes': 4, 'chunkCols': 32}),
    'grid': _freeze({'cores': (64, 80, 128, 160), 'pes': (2, 4), 'chunkCols': (16, 32, 64)}),
})


def _common_checks(spec, config, ctx):
    K = (ctx or {}).get('K')
    if not isinstance(config, dict):
        return '内核配置须为对象：{ cores, pes, chunkCols }', None
    if not is_safe_int(config.get('cores')) or config['cores'] < 1:
        return '内核核数须为正整数', None
    if not is_safe_int(config.get('pes')) or config['pes'] < 1:
        return 'PE 数须为正整数', None
    if not is_safe_int(config.get('chunkCols')) or config['chunkCols'] < 1:
        return '归约块列数须为正整数', None
    if K is not None and config['cores'] > K:
        return '内核核数须不超过节点核数', None
    if spec['hidden'] % config['cores']:
        return f"hidden = {spec['hidden']} 须能被核数 {config['cores']} 整除", None
    shard_k = spec['hidden'] // config['cores']
    if shard_k % spec['kAlign']:
        return f"K 分片须按 kAlign = {spec['kAlign']} 对齐（核数 {config['cores']} 给出 {shard_k} 列）", None
    if spec['channels'] % config['pes']:
        return f"通道数 {spec['channels']} 须能被 pes {config['pes']} 整除", None
    cols_per_pe = spec['channels'] // config['pes']
    if cols_per_pe % config['chunkCols']:
        return f"每 PE 的列数 {cols_per_pe} 须能被 chunkCols {config['chunkCols']} 整除", None
    return None, cols_per_pe


def legal_config(spec, config, ctx=None):
    problem, cols_per_pe = _common_checks(spec, config, ctx)
    if problem:
        return problem
    per = cols_per_pe // config['chunkCols']
    chunks_per_pe = spec['rows'] * per
    if chunks_per_pe > config['cores']:
        return f"行归约块 {spec['rows']} × {per} = {chunks_per_pe} 超过核数 {config['cores']}"
    return None


def legal_c2_config(spec, config, ctx=None):
    problem, cols_per_pe = _common_checks(spec, config, ctx)
    if problem:
        return problem
    per = cols_per_pe // config['chunkCols']
    reducers = 2 * spec['rows'] * per
    if reducers > config['cores']:
        return f"行归约块 2 × {spec['rows']} × {per} = {reducers} 超过核数 {config['cores']}"
    return None


def _prepare_factory(spec, extra):
    name, hidden, channels = spec['name'], spec['hidden'], spec['channels']

    def prepare(op, config, ctx):
        blk = (ctx or {}).get('block') or {}
        tensor = next((t for t in blk.get('tensors') or [] if t['id'] == op['weights'][0]), None)
        if not tensor:
            raise RuntimeError(f"内核族 {name} 找不到算子 {op['id']} 的权重 {op['weights'][0]}")
        dims = tensor.get('dims') or {}
        if dims.get('input') != hidden or dims.get('output') != channels:
            raise RuntimeError(f"内核族 {name} 的 {op['id']} 权重形状须为 [{channels}, {hidden}]，实际 {stringify(dims)}")
        rec = {'spec': {'cores': config['cores'], 'pes': config['pes'], 'chunkCols': config['chunkCols']},
               'rows': spec['rows']}
        rec.update(extra)
        rec.update({'channels': channels, 'hidden': hidden, 'shardK': hidden / config['cores'],
                    'kernel': spec['kernel']})
        return rec
    return prepare


def _grid(spec):
    g = spec['grid']
    return lambda plan=None, ctx=None: [{'cores': c, 'pes': p, 'chunkCols': k}
                                        for c in g['cores'] for p in g['pes'] for k in g['chunkCols']]


def _order(seed):
    return lambda config: (abs(config['cores'] - seed['cores']) + abs(config['pes'] - seed['pes'])
                           + abs(config['chunkCols'] - seed['chunkCols']))


def build_family(spec):
    ops, rows, channels, seed = spec['ops'], spec['rows'], spec['channels'], spec['default']
    kernel_ops = set(ops)

    def price(args):
        record, ranges, cfg, detail = args['record'], args.get('ranges'), args['cfg'], args.get('detail')
        sp, shard_k = record['spec'], record['shardK']
        cols_per_pe = channels / sp['pes']
        chunk_bytes = sp['chunkCols'] * 4
        chunks_per_pe = rows * (cols_per_pe / sp['chunkCols'])
        rounds = math.ceil(chunks_per_pe / min(chunks_per_pe, sp['cores']))
        invocations = max(1, math.ceil((len(ranges) if ranges is not None else 1) / rows))
        input_us = rows * shard_k * 2 / cfg['nocRate']
        weight_read_us = channels * shard_k * 2 / cfg['memRate']
        compute_us = 2 * rows * channels * shard_k / cfg['flops']
        sum_us = rounds * sp['cores'] * chunk_bytes / cfg['nocRate']
        copy_us = channels * 4 / cfg['nocRate']
        duration = invocations * (input_us + max(weight_read_us, compute_us, sum_us) + copy_us)
        out = {'readUs': invocations * weight_read_us, 'computeUs': invocations * compute_us,
               'networkUs': invocations * (input_us + sum_us + copy_us), 'crossRegionUs': 0, 'sharedUs': 0,
               'coldUs': 0, 'uplinkUs': 0, 'dispatchUs': 0, 'combineUs': 0, 'duration': duration}
        if detail:
            k = dict(sp)
            k.update({'rows': rows, 'shardK': shard_k, 'invocations': invocations, 'rounds': rounds,
                      'chunksPerPe': chunks_per_pe, 'inputUs': input_us, 'weightReadUs': weight_read_us,
                      'computeUs': compute_us, 'sumUs': sum_us, 'copyUs': copy_us})
            out['kernel'] = k
        return out

    return {
        'name': spec['name'],
        'spanPolicy': 'shared',
        'claims': lambda op: op['kind'] == 'matmul' and op['id'] in kernel_ops,
        'prepare': _prepare_factory(spec, {}),
        'legal': lambda config, ctx=None: legal_config(spec, config, ctx),
        'seeds': lambda plan=None, ctx=None: dict(seed),
        'grid': _grid(spec),
        'fit': lambda plan, config, ctx: config['cores'] <= ctx['K'],
        'order': _order(seed),
        'cores': lambda config: config['cores'],
        'activeCores': lambda record: record['spec']['cores'],
        'scratch': lambda record: [record['rows'] * (record['channels'] * 4 + record['shardK'] * 2)]
        * record['spec']['cores'],
        'spans': lambda config, ctx: [{'start': 0, 'end': config['cores']} for _ in ctx['homes']],
        'slices': lambda config=None, ctx=None: {ops[0]: {'scope': 'kernel', 'axis': 'input'}},
        'price': price,
    }


def register_dsv41_c1_compressor(spec=DSV41_C1_COMPRESSOR):
    """注册 dsv41 的 C1 压缩器族（可重复调用，后注册覆盖先注册）。"""
    return register_kernel_family(build_family(spec))


def build_c2_family(spec):
    ops, rows, channels, pooled_rows, seed = (spec['ops'], spec['rows'], spec['channels'],
                                              spec['pooledRows'], spec['default'])
    kernel_ops = set(ops)

    def price(args):
        record, ranges, cfg, detail = args['record'], args.get('ranges'), args['cfg'], args.get('detail')
        sp, shard_k = record['spec'], record['shardK']
        cols_per_pe = channels / sp['pes']
        chunk_bytes = sp['chunkCols'] * 4
        chunks = rows * (cols_per_pe / sp['chunkCols'])
        rounds = math.ceil(chunks / min(chunks, sp['cores']))
        batches = max(1, math.ceil((len(ranges) if ranges is not None else 1) / pooled_rows))
        input_us = rows * shard_k * 2 / cfg['nocRate']
        weight_read_us = channels * shard_k * 2 / cfg['memRate']
        compute_us = 2 * rows * channels * shard_k / cfg['flops']
        sum_us = rounds * sp['cores'] * chunk_bytes / cfg['nocRate']
        share_us = input_us / 2 + max(weight_read_us, compute_us, sum_us / 2)
        duration = batches * share_us
        out = {'readUs': batches * weight_read_us, 'computeUs': batches * compute_us,
               'networkUs': batches * (input_us / 2 + sum_us / 2), 'crossRegionUs': 0, 'sharedUs': 0,
               'coldUs': 0, 'uplinkUs': 0, 'dispatchUs': 0, 'combineUs': 0, 'duration': duration}
        if detail:
            k = dict(sp)
            k.update({'rows': rows, 'pooledRows': pooled_rows, 'shardK': shard_k, 'batches': batches,
                      'chunks': chunks, 'rounds': rounds, 'inputUs': input_us, 'weightReadUs': weight_read_us,
                      'computeUs': compute_us, 'sumUs': sum_us, 'shareUs': share_us})
            out['kernel'] = k
        return out

    return {
        'name': spec['name'],
        'spanPolicy': 'shared',
        'claims': lambda op: op['kind'] == 'matmul' and op['id'] in kernel_ops,
        'prepare': _prepare_factory(spec, {'pooledRows': pooled_rows}),
        'legal': lambda config, ctx=None: legal_c2_config(spec, config, ctx),
        'seeds': lambda plan=None, ctx=None: dict(seed),
        'grid': _grid(spec),
        'fit': lambda plan, config, ctx: config['cores'] <= ctx['K'],
        'order': _order(seed),
        'cores': lambda config: config['cores'],
        'activeCores': lambda record: record['spec']['cores'],
        'scratch': lambda record: [record['rows'] * (2 * record['channels'] * 4 + 2 * record['shardK'] * 2)
                                   + 4 * record['channels'] * 4 + record['channels'] * 4] * record['spec']['cores'],
        'spans': lambda config, ctx: [{'start': 0, 'end': config['cores']} for _ in ctx['homes']],
        'slices': lambda config=None, ctx=None: {id_: {'scope': 'kernel', 'axis': 'input'} for id_ in ops},
        'price': price,
    }


def register_dsv41_c2_compressor(spec=DSV41_C2_COMPRESSOR):
    """注册 dsv41 的 C2 压缩器族（可重复调用，后注册覆盖先注册）。"""
    return register_kernel_family(build_c2_family(spec))
