"""求解器用的稀疏 attention 代价模型（graphattention.mjs 的移植）。

可移植内核实现按行切分的情形；其他配置为性能估计。导入本模块即注册 sparse_attention 族。
"""
import math

from ._js import is_safe_int, is_integer, jmax
from .attention_kernel import ATTENTION_BLOCK_ROWS, attention_work
from .kernels import register_kernel_family


def _count(h):
    return h['end'] - h['start']


def _power_of_two(n):
    return is_safe_int(n) and n > 0 and is_integer(math.log2(n))


def split_problem(config, shape):
    cores = config['cores']
    head_parts = config.get('headParts', 1)
    dim_parts = config.get('dimParts', 1)
    heads, head_dim = shape.get('heads'), shape.get('headDim')
    rope_dim = shape.get('ropeDim', 0) or 0
    mx_group = shape.get('mxGroup', 1)
    if not _power_of_two(head_parts) or (heads is None or heads % head_parts):
        return 'headParts 必须是整除 heads 的 2 的幂'
    if not _power_of_two(dim_parts) or (head_dim is None or head_dim % dim_parts):
        return 'dimParts 必须是整除 headDim 的 2 的幂'
    if cores % (head_parts * dim_parts):
        return 'cores 须能被 headParts × dimParts 整除'
    dim = head_dim / dim_parts
    if dim_parts > 1 and (dim % mx_group or (rope_dim and dim % 2)):
        return 'dimParts 切分须保留完整量化组和 RoPE 配对'
    return None


def parallel_attention_work(shape):
    """rank = (rowRank * headParts + headRank) * dimParts + dimRank。"""
    heads, head_dim, cores = shape['heads'], shape['headDim'], shape['cores']
    head_parts = shape.get('headParts', 1)
    dim_parts = shape.get('dimParts', 1)
    query_rope_dim = shape.get('queryRopeDim', 0)
    if not is_safe_int(query_rope_dim) or query_rope_dim < 0 or query_rope_dim % 2 or query_rope_dim > head_dim:
        raise ValueError('invalid queryRopeDim for headDim')
    problem = split_problem(shape, dict(shape, ropeDim=query_rope_dim))
    if problem:
        raise ValueError(problem)
    team = head_parts * dim_parts
    row_cores = cores // team
    local_heads, local_dim = heads // head_parts, head_dim // dim_parts
    rope = min(local_dim, query_rope_dim)
    base = attention_work(**dict(shape, cores=row_cores, heads=local_heads, headDim=local_dim, queryRopeDim=rope))
    qk_rounds, gather_rounds = int(math.log2(dim_parts)), int(math.log2(team))
    workers = []
    for row_rank, w in enumerate(base['workers']):
        for lane in range(team):
            head_rank, dim_rank = lane // dim_parts, lane % dim_parts
            dim_start = dim_rank * local_dim
            rec = dict(w)
            rec.update({'rowRank': row_rank, 'headRank': head_rank, 'dimRank': dim_rank,
                        'headStart': head_rank * local_heads, 'dimStart': dim_start,
                        'ropeDim': max(0, dim_start + local_dim - max(dim_start, head_dim - query_rope_dim)),
                        'scratchBytes': w['scratchBytes'] + (4 * w['maxTileRows'] if qk_rounds else 0)})
            workers.append(rec)
    qk_adds = qk_rounds * local_heads * base['maxRows']
    gather_bytes = 2 * local_heads * local_dim * (team - 1)
    out = dict(base)
    out.update({'workers': workers, 'activeCores': len(workers), 'rowCores': row_cores,
                'activeRows': base['activeCores'], 'localHeads': local_heads, 'localDim': local_dim,
                'headParts': head_parts, 'dimParts': dim_parts, 'team': team, 'qkRounds': qk_rounds,
                'gatherRounds': gather_rounds, 'qkAdds': qk_adds, 'qkReductionBytes': 4 * qk_adds,
                'gatherBytes': gather_bytes, 'rowReductionBytes': base['reductionBytes'],
                'reductionBytes': base['reductionBytes'] + gather_bytes + 4 * qk_adds,
                'ropeFraction': rope / query_rope_dim / head_parts if query_rope_dim else 0,
                'scratchBytes': max(w['scratchBytes'] for w in workers)})
    return out


def max_compute_cores(plan, K):
    """缓存主核跨全部序列常驻，但只有最大的活跃波需要互不相交的计算组。"""
    return math.floor(K / math.ceil(len(plan['ctx']) / plan['W']))


def home_width(plan, K):
    return min(plan['groups']) if plan.get('groups') else math.floor(K / len(plan['ctx']))


def refinements(plan, ctx):
    """以穷举的 cores × blockRows 为首轮；在每个 W 上细化 head/dim 因子。"""
    K, manifest, ops = ctx['K'], ctx['manifest'], ctx['ops']
    configs, limit = [], max_compute_cores(plan, K)
    heads, head_dim = manifest['config']['heads'], manifest['config']['headDim']
    head_parts = 1
    while head_parts <= min(limit, heads):
        dim_parts = 1
        while dim_parts <= min(limit / head_parts, head_dim):
            team = head_parts * dim_parts
            if team != 1:
                for block_rows in ATTENTION_BLOCK_ROWS:
                    blocks = jmax(1, *[math.ceil(item['op']['windowRows'] / block_rows) +
                                       math.ceil(item['op']['compressedRows'] / block_rows) for item in ops])
                    cores = team * min(blocks, math.floor(limit / team))
                    configs.append({'cores': cores, 'blockRows': block_rows, 'headParts': head_parts,
                                    'dimParts': dim_parts})
            dim_parts *= 2
        head_parts *= 2
    return configs


_attention_shapes = {}
REFERENCE_BLOCK_ROWS = 32 if 32 in ATTENTION_BLOCK_ROWS else ATTENTION_BLOCK_ROWS[0]


def attention_record(manifest, config, op, blk):
    entry = _attention_shapes.get(id(manifest))
    if not entry or entry[0] is not manifest:
        entry = (manifest, {})
        _attention_shapes[id(manifest)] = entry
    cache = entry[1]
    window_rows, compressed_rows = op['windowRows'], op['compressedRows']
    window_bytes = next((a['read'] for a in op['access'] if a['tier'] == 'window'), 0)
    history_bytes = next((a['read'] for a in op['access'] if a['tier'] == 'history'), 0)
    query_rope_dim = manifest['config']['ropeDim'] if op.get('queryRopeFlops') else 0
    window_cache = ((blk or {}).get('cacheBytes') or {}).get('window', 0) or 0
    cores, block_rows = config['cores'], config['blockRows']
    head_parts, dim_parts = config.get('headParts', 1), config.get('dimParts', 1)
    shape = (cores, block_rows, head_parts, dim_parts, window_rows, compressed_rows, window_bytes, history_bytes,
             window_cache, query_rope_dim)
    if shape in cache:
        return cache[shape]
    heads, head_dim = manifest['config']['heads'], manifest['config']['headDim']
    work = parallel_attention_work({'windowRows': window_rows, 'compressedRows': compressed_rows, 'heads': heads,
                                    'headDim': head_dim, 'queryRopeDim': query_rope_dim, 'cores': cores,
                                    'blockRows': block_rows, 'headParts': head_parts, 'dimParts': dim_parts})
    spec = {'cores': cores, 'blockRows': block_rows, 'headParts': head_parts, 'dimParts': dim_parts,
            'estimateOnly': work['team'] > 1}
    record = {'spec': spec, 'work': work, 'windowRows': window_rows, 'compressedRows': compressed_rows,
              'windowRowBytes': window_bytes / window_rows if window_rows else 0,
              'historyRowBytes': history_bytes / compressed_rows if compressed_rows else 0,
              'windowCapacity': (window_cache * window_rows / window_bytes
                                 if window_bytes and window_cache else window_rows),
              'context': manifest['context'], 'routes': {}}
    cache[shape] = record
    return record


def _legal(config, ctx):
    K, plan, manifest = ctx.get('K'), ctx.get('plan'), ctx.get('manifest')
    if not isinstance(config, dict):
        return '内核配置须为对象：{ cores, blockRows }'
    if not is_safe_int(config.get('cores')) or config['cores'] < 1:
        return '每序列注意力核数须为正整数'
    if not is_safe_int(config.get('blockRows')) or config['blockRows'] not in ATTENTION_BLOCK_ROWS:
        return 'KV 分块行数须在 ' + '、'.join(str(x) for x in ATTENTION_BLOCK_ROWS) + ' 行之内'
    if config['cores'] > max_compute_cores(plan, K):
        return '每波注意力核数须不超过节点核数'
    return split_problem(config, (manifest or {}).get('config') or {})


def _grid(plan, ctx):
    configs = []
    for cores in range(1, max_compute_cores(plan, ctx['K']) + 1):
        for block_rows in ATTENTION_BLOCK_ROWS:
            configs.append({'cores': cores, 'blockRows': block_rows})
    return configs


def _scratch(record):
    per_rank = [0] * record['spec']['cores']
    for rank, worker in enumerate(record['work']['workers']):
        per_rank[rank] = worker['scratchBytes']
    return per_rank


def attention_routes(record, home, compute, region_width):
    """循环窗口占主核组内连续的 SRAM 行区间。"""
    width, offset = _count(home), home['start'] % region_width
    shift = compute['start'] - home['start']
    key = (width, offset, shift, region_width)
    routes = record['routes'].get(key)
    if routes is not None:
        return routes
    spec, work = record['spec'], record['work']
    window_capacity, window_rows = record['windowCapacity'], record['windowRows']
    window_row_bytes, context = record['windowRowBytes'], record['context']
    reads = [0.0] * width
    sends = [0.0] * width
    receives = [0.0] * work['activeCores']

    def region(rank):
        return math.floor((offset + rank) / region_width)

    base = math.floor(window_capacity / width)
    long_ = window_capacity % width
    pivot = long_ * (base + 1)
    window_crosses = False
    team, row_cores, head_parts, dim_parts = work['team'], work['rowCores'], work['headParts'], work['dimParts']
    for r in range(window_rows):
        slot = (context - window_rows + r) % window_capacity
        owner = int(math.floor(slot / (base + 1)) if slot < pivot else long_ + math.floor((slot - pivot) / base))
        first = (math.floor(r / spec['blockRows']) % row_cores) * team
        reads[owner] += window_row_bytes * head_parts
        for worker in range(first, first + team):
            if owner == shift + worker:
                continue
            sends[owner] += window_row_bytes / dim_parts
            receives[worker] += window_row_bytes / dim_parts
            if region(owner) != region(shift + worker):
                window_crosses = True

    def crosses(a, b):
        return region(shift + a) != region(shift + b)

    workers = work['workers']
    active_rows = work['activeRows']
    cross_rounds = 0
    stride = 1
    while stride < active_rows:
        for i, w in enumerate(workers):
            rr = w['rowRank']
            if rr % (2 * stride) == 0 and rr + stride < active_rows and crosses(i, i + stride * team):
                cross_rounds += 1
                break
        stride *= 2
    gather_cross = qk_cross = 0
    stride = 1
    while stride < team:
        if any(crosses(i, i ^ stride) for i in range(len(workers))):
            gather_cross += 1
            if stride < dim_parts:
                qk_cross += 1
        stride *= 2
    routes = {'reads': reads, 'sends': sends, 'receives': receives, 'windowCrosses': window_crosses,
              'crossRounds': cross_rounds, 'gatherCross': gather_cross, 'qkCross': qk_cross}
    record['routes'][key] = routes
    return routes


def wave_kernel_traffic(record, ranges, wave, cfg, cap, weight_bytes):
    cached = wave['kernelTraffic'].get(id(record))
    if cached is not None and cached['weightBytes'] == weight_bytes:
        return cached
    work, history_row_bytes, compressed_rows = record['work'], record['historyRowBytes'], record['compressedRows']
    local_row = history_row_bytes * cap['historyLocalFraction']
    cache_crosses = False
    cross_rounds = gather_cross = qk_cross = 0
    K, cpr = cfg['K'], cfg['coresPerRegion']
    reads = [0.0] * K
    sends = [0.0] * K
    receives = [0.0] * K
    workers = work['workers']
    head_parts, dim_parts, active = work['headParts'], work['dimParts'], work['activeCores']
    for seq, home in enumerate(wave['groups']):
        compute = ranges[seq]
        width = _count(home)
        routes = attention_routes(record, home, compute, cpr)
        cross_rounds = max(cross_rounds, routes['crossRounds'])
        gather_cross = max(gather_cross, routes['gatherCross'])
        qk_cross = max(qk_cross, routes['qkCross'])
        lo = min(home['start'], compute['start'])
        hi = max(home['end'], compute['start'] + active)
        spans_regions = math.floor(lo / cpr) != math.floor((hi - 1) / cpr)
        cache_crosses = cache_crosses or routes['windowCrosses'] or (
            local_row > 0 and compressed_rows > 0 and spans_regions)
        r_reads, r_sends, r_recv = routes['reads'], routes['sends'], routes['receives']
        for i in range(width):
            core = home['start'] + i
            idx = core - compute['start']
            my_rows = workers[idx]['compressedRows'] if 0 <= idx < len(workers) else 0
            reads[core] += r_reads[i] + compressed_rows * head_parts * local_row / width
            sends[core] += r_sends[i] + (compressed_rows * head_parts - my_rows / dim_parts) * local_row / width
        for i, worker in enumerate(workers):
            core = compute['start'] + i
            remote_share = 1 - 1 / width if home['start'] <= core < home['end'] else 1
            receives[core] += r_recv[i] + worker['compressedRows'] * local_row * remote_share / dim_parts
            reads[core] += worker['localScratchTrafficBytes'] + weight_bytes / head_parts
    result = {'peakReadBytes': max(reads), 'cacheNoCBytes': max(max(sends), max(receives)),
              'cacheCrosses': cache_crosses, 'crossRounds': cross_rounds, 'gatherCross': gather_cross,
              'qkCross': qk_cross, 'weightBytes': weight_bytes}
    wave['kernelTraffic'][id(record)] = result
    return result


def query_preparation(cfg, input_bytes, crosses, flops, traffic_bytes):
    """worker 先收到图输入（含唯一的 cos/sin 行），再变换原始 Q 尾部。"""
    input_region_us = int(bool(crosses)) * cfg['sioLatency']
    input_us = input_bytes / cfg['nocRate'] + input_region_us
    compute_us, read_us = flops / cfg['flops'], traffic_bytes / cfg['memRate']
    query_rope_us = max(compute_us, read_us)
    return {'inputRegionUs': input_region_us, 'inputUs': input_us, 'computeUs': compute_us,
            'readUs': read_us, 'queryRopeUs': query_rope_us}


def attention_cost(args):
    op, record, wave, ranges = args['op'], args['record'], args['wave'], args['ranges']
    cfg, network, cap, traf = args['cfg'], args['network'], args['cap'], args['traf']
    input_bytes, input_crosses, weight_bytes, detail = (args['inputBytes'], args['inputCrosses'],
                                                         args['weightBytes'], args.get('detail'))
    work = record['work']
    kt = wave_kernel_traffic(record, ranges, wave, cfg, cap, weight_bytes)
    peak_read_bytes, cache_noc_bytes, cache_crosses = kt['peakReadBytes'], kt['cacheNoCBytes'], kt['cacheCrosses']
    cross_rounds, gather_cross, qk_cross = kt['crossRounds'], kt['gatherCross'], kt['qkCross']
    sio = cfg['sioLatency']
    read_us = peak_read_bytes / cfg['memRate']
    local_compute_us = work['localFlops'] / cfg['flops']
    query = (query_preparation(cfg, input_bytes, input_crosses,
                               op['queryRopeFlops'] * work['ropeFraction'] if work['totalBlocks'] else 0,
                               work['queryRopeTrafficBytes']) if op.get('queryRopeFlops') else None)
    scan_crosses = cache_crosses or (not query and input_crosses)
    scan_network_us = ((0 if query else input_bytes) + cache_noc_bytes) / cfg['nocRate'] + int(bool(scan_crosses)) * sio
    shared_us = wave['n'] * traf['shared'] * work['headParts'] / cfg['shared']['rate'] if traf['shared'] else 0
    cold_us = wave['n'] * traf['cold'] * work['headParts'] / cfg['cold']['rate']
    qk_region_us = qk_cross * work['maxBlocks'] * work['localHeads'] * sio
    qk_network_us = work['qkReductionBytes'] / cfg['nocRate'] + qk_region_us
    qk_compute_us = work['qkAdds'] / cfg['flops']
    qk_read_us = 3 * work['qkReductionBytes'] / cfg['memRate']
    qk_us = qk_network_us + max(qk_compute_us, qk_read_us)
    scan_us = max(read_us, local_compute_us, scan_network_us, shared_us, cold_us) + qk_us
    row_network_us = work['rowReductionBytes'] / cfg['nocRate'] + 2 * cross_rounds * sio
    gather_us = work['gatherBytes'] / cfg['nocRate'] + gather_cross * sio
    merge_compute_us = work['mergeFlops'] / cfg['flops']
    orf = op.get('outputRopeFlops')
    post_us = (orf if orf is not None else 3 * network['heads'] * network['ropeDim']) / cfg['flops']
    merge_us = max(row_network_us, merge_compute_us) + gather_us
    cross_region_us = ((query['inputRegionUs'] if query else 0) + qk_region_us +
                       (int(bool(scan_crosses)) + 2 * cross_rounds + gather_cross) * sio)
    input_us = query['inputUs'] if query else 0
    query_rope_us = query['queryRopeUs'] if query else 0
    out = {'readUs': (query['readUs'] if query else 0) + read_us + qk_read_us,
           'computeUs': (query['computeUs'] if query else 0) + local_compute_us + qk_compute_us
           + merge_compute_us + post_us,
           'networkUs': input_us + scan_network_us + qk_network_us + row_network_us + gather_us,
           'crossRegionUs': cross_region_us, 'sharedUs': shared_us, 'coldUs': cold_us,
           'uplinkUs': 0, 'dispatchUs': 0, 'combineUs': 0,
           'duration': input_us + query_rope_us + scan_us + merge_us + post_us}
    if detail:
        kernel = dict(record['spec'])
        kernel.update({'activeCores': work['activeCores'], 'totalBlocks': work['totalBlocks'],
                       'rowCores': work['rowCores'], 'activeRows': work['activeRows'],
                       'localHeads': work['localHeads'], 'localDim': work['localDim'], 'maxRows': work['maxRows'],
                       'maxBlocks': work['maxBlocks'], 'scratchBytes': work['scratchBytes'],
                       'peakLocalTrafficBytes': peak_read_bytes, 'cacheNoCBytes': cache_noc_bytes,
                       'inputBytes': input_bytes, 'reductionBytes': work['reductionBytes'],
                       'qkRounds': work['qkRounds'], 'qkReductionBytes': work['qkReductionBytes'], 'qkUs': qk_us,
                       'qkRegionUs': qk_region_us, 'rowReductionBytes': work['rowReductionBytes'],
                       'gatherBytes': work['gatherBytes'], 'gatherUs': gather_us})
        if query:
            kernel.update({'inputUs': input_us, 'queryRopeUs': query_rope_us,
                           'queryRopeTrafficBytes': work['queryRopeTrafficBytes']})
        kernel.update({'mergeRounds': work['mergeRounds'], 'crossRegionMergeRounds': cross_rounds,
                       'scanUs': scan_us, 'mergeUs': merge_us, 'postUs': post_us})
        out['kernel'] = kernel
    return out


SPARSE_ATTENTION = register_kernel_family({
    'name': 'sparse_attention',
    'replicated': True,
    'claims': lambda op: op['kind'] == 'sparse_attention',
    'prepare': lambda op, config, ctx: attention_record(ctx['manifest'], config, op, ctx.get('block')),
    'legal': _legal,
    # 只切 Q（第一个操作数）；选择索引与角度保持完整。
    'inputFraction': lambda record, i: 1 / record['work']['team'] if i == 0 else 1,
    'refinements': refinements,
    'seeds': lambda plan, ctx: {'cores': home_width(plan, ctx['K']), 'blockRows': REFERENCE_BLOCK_ROWS},
    'grid': _grid,
    'fit': lambda plan, config, ctx: config['cores'] <= max_compute_cores(plan, ctx['K']),
    'order': lambda config: config['cores'],
    'cores': lambda config: config['cores'],
    'activeCores': lambda record: record['work']['activeCores'],
    'scratch': _scratch,
    'price': attention_cost,
})
