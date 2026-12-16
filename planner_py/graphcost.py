"""算子 DAG 的 roofline 估价（graphcost.mjs 的移植）。时间以 us、容量以字节计。

下面每个区间都是左闭右开；逻辑分片包含完整的量化组。
"""
import math

from ._js import is_safe_int, js_round, jmax, jmin, jsum, stringify
from .sync import jitter, wait_set, fix_parts
from .graphschedule import choose_schedule, valid_schedule
from .attention_kernel import query_rope_traffic
from .graphattention import query_preparation
from .kernels import resolve_plan_kernels, validate_kernels, layout_kernels
from .graphdomains import compile_graph, tensor_domains  # noqa: F401  (re-export)

graph_capabilities = {'multiwave': True, 'relaxedSync': True}

_prepared = {}   # id(manifest) -> (manifest, {key: env})


def _all_blocks(m):
    return [m['input']] + m['layers'] + [m['output']]


def integer_sizes(total, weights):
    """最大余数分配，每个非空所有者至少一个物理核。"""
    if total < len(weights):
        return None
    sw = jsum(weights)
    wanted = [(total - len(weights)) * w / sw for w in weights]
    sizes = [1 + math.floor(x) for x in wanted]
    order = sorted(range(len(wanted)), key=lambda i: (-(wanted[i] - math.floor(wanted[i])), i))
    n = total - jsum(sizes)
    for k in range(n):
        sizes[order[k]] += 1
    return sizes


def intervals(sizes):
    start = 0
    out = []
    for size in sizes:
        end = start + size
        out.append({'start': start, 'end': end})
        start = end
    return out


def get_layouts(cfg, manifest, plan):
    experts, top_e = manifest['config'].get('experts'), manifest['config'].get('topE')
    if experts is None or experts == 0:
        all_ = [{'start': 0, 'end': cfg['K']}]
        return {'all': all_, 'routed': [], 'shared': all_, 'routedUnion': [], 'lam': 0, 'slots': all_}
    count = math.ceil(experts / cfg['N'])
    if count < 1 or cfg['K'] < count + 1:
        return None
    lam = cfg['N'] * top_e / experts
    weights = [1 if plan.get('slotMode') == 'equal' else lam] * count + [1]
    slots = intervals(integer_sizes(cfg['K'], weights))
    shared, routed = slots[-1], slots[:-1]
    return {'all': [{'start': 0, 'end': cfg['K']}], 'routed': routed, 'shared': [shared],
            'routedUnion': [{'start': 0, 'end': shared['start']}], 'lam': lam, 'slots': slots}


def expert_slot_widths(cfg, manifest, slot_mode):
    lay = get_layouts(cfg, manifest, {'slotMode': slot_mode})
    return [h['end'] - h['start'] for h in lay['slots']] if lay else []


def split_tensor(tensor, choice, holders):
    """按前缀和切分，物理（打包）payload 与 scale 字节精确守恒。"""
    axis = choice['axis']
    width = 1 if axis == 'none' else (tensor.get('dims') or {}).get(axis)
    grain = (tensor.get('grain') or {}).get(axis)
    grain = 1 if grain is None else grain
    if not is_safe_int(width) or width <= 0 or not is_safe_int(grain) or grain <= 0:
        raise ValueError('无效的张量切片维度 ' + tensor['id'] + '/' + axis)
    units = math.ceil(width / grain)
    tbytes = tensor['bytes']
    out = []
    for h in holders:
        start, end = h['start'], h['end']
        n = min(end - start, units)
        runs = []
        index, byte_start, peak = 0, 0, 0
        for i in range(n):
            units_here = units // n + (1 if i < units % n else 0)
            nxt = min(width, index + grain * units_here)
            byte_end = js_round(nxt / width * tbytes)
            bytes_per_core, indices_per_core = byte_end - byte_start, nxt - index
            prev = runs[-1] if runs else None
            if prev and prev['indicesPerCore'] == indices_per_core and prev['bytesPerCore'] == bytes_per_core:
                prev['end'] += 1
            else:
                runs.append({'start': start + i, 'end': start + i + 1, 'axisStart': index,
                             'indicesPerCore': indices_per_core, 'bytesPerCore': bytes_per_core})
            peak = max(peak, bytes_per_core)
            index = nxt
            byte_start = byte_end
        out.append({'start': start, 'end': start + n, 'width': width, 'peak': peak, 'runs': runs})
    return out


def replicate(t, ivs, scope):
    holders = [{'start': h['start'], 'end': h['end'], 'width': 1, 'peak': t['bytes'],
                'runs': [{'start': h['start'], 'end': h['end'], 'axisStart': 0, 'indicesPerCore': 1,
                          'bytesPerCore': t['bytes'], 'replicated': True}]} for h in ivs]
    return {'choice': {'scope': scope, 'axis': 'replica'}, 'copies': jsum(h['end'] - h['start'] for h in holders),
            'holders': holders}


def prepare(cfg, manifest, plan):
    key = (cfg['K'], cfg['N'], plan.get('slotMode'))
    entry = _prepared.get(id(manifest))
    if not entry or entry[0] is not manifest:
        entry = (manifest, {})
        _prepared[id(manifest)] = entry
    envs = entry[1]
    if key in envs:
        return envs[key]
    layout = get_layouts(cfg, manifest, plan)
    if not layout:
        return None
    cache = {}
    max_host_rows = jmax(0, *[t['shape'][0] for b in _all_blocks(manifest) for t in b['tensors']
                              if t['scope'] == 'host'])
    graph = compile_graph(manifest)
    blocks = []
    for cb in graph['blocks']:
        name, blk, ops, weights = cb['name'], cb['block'], cb['ops'], cb['weights']
        families = []
        for wrec in weights:
            t, base, policy, choices = wrec['t'], wrec['base'], wrec['replica'], wrec['choices']
            tag = stringify([t['id'], base['id'], policy, base['scope'], t.get('dims'), t.get('grain'), t['bytes'],
                             t.get('copies'), base.get('dims'), base.get('grain'), choices])
            options = cache.get(tag)
            if options is None:
                options = {}
                if t['scope'] == 'host':
                    host_rows_per_node = math.ceil(max_host_rows / cfg['N'])
                    copies = t.get('copies', 1)
                    options['host/none'] = {'choice': {'scope': 'host', 'axis': 'output'}, 'holders': [],
                                            'copies': 1 if copies is None else copies,
                                            'hostRowsPerNode': host_rows_per_node,
                                            'localBytes': host_rows_per_node * (t['bytes'] / t['shape'][0])}
                elif policy == 'sequence':
                    options['sequence/replica'] = replicate(t, layout['all'], 'sequence')
                else:
                    for choice in choices:
                        owners = (layout['routedUnion'] if choice['scope'] == 'routed' and base['scope'] != 'routed'
                                  else layout[choice['scope']])
                        holders = split_tensor(base if policy else t, choice, owners)
                        logical = t.get('logicalShape')
                        if logical is not None and len(logical) == 3:
                            output_elements = logical[0] * logical[1]
                        elif logical is not None and len(logical) > 0:
                            output_elements = logical[0]
                        else:
                            output_elements = (t.get('dims') or {}).get('output')
                        group_input_fraction = 1
                        if logical is not None and len(logical) == 3 and choice['axis'] == 'output':
                            n_groups, group_rows = logical[0], logical[1]
                            most = 0
                            for h in holders:
                                for r in h['runs']:
                                    for i in range(r['end'] - r['start']):
                                        lo = r['axisStart'] + i * r['indicesPerCore']
                                        hi = lo + r['indicesPerCore'] - 1
                                        most = max(most, 1 + math.floor(hi / group_rows) - math.floor(lo / group_rows))
                            group_input_fraction = most / n_groups
                        options[choice['scope'] + '/' + choice['axis']] = (
                            replicate(t, holders, choice['scope']) if policy else
                            {'choice': choice, 'holders': holders, 'copies': len(holders),
                             'outputElements': output_elements, 'groupInputFraction': group_input_fraction})
                cache[tag] = options
            families.append({'t': t, 'base': base, 'options': options, 'replica': policy})
        blocks.append({'name': name, 'block': blk, 'families': families, 'ops': ops})
    choices = {}
    domain_ids = {d['id'] for d in graph['domains']}
    for b in blocks:
        for fam in b['families']:
            t = fam['t']
            if fam['replica'] or t.get('shardWith') or t['scope'] == 'host':
                continue
            if t['id'] in domain_ids:
                choices[t['id']] = fam['options']
            choices[b['name'] + '/' + t['id']] = fam['options']
    env = {'layout': layout, 'blocks': blocks, 'choices': choices, 'last': None}
    envs[key] = env
    return env


def place(env, cfg, plan, detail, weight_rules):
    """内核族 slices() 的选择优先于计划放置与默认放置；自选切分记入独立的 pinned 账本。"""
    K = cfg['K']
    diff = [0.0] * (K + 1)
    pinned_diff = None
    placements, by_block = [], {}
    host = host_global = node_weights = 0
    plan_placements = plan.get('placements')
    for b in env['blocks']:
        name, blk, families = b['name'], b['block'], b['families']
        assigned = {}
        by_block[id(blk)] = assigned
        for fam in families:
            t, base, options, replica = fam['t'], fam['base'], fam['options'], fam['replica']
            direct = weight_rules.get(t['id']) if weight_rules else None
            inherited = weight_rules.get(base['id']) if weight_rules else None
            if direct and t.get('shardWith') and (not inherited or direct['scope'] != inherited['scope']
                                                  or direct['axis'] != inherited['axis']):
                raise ValueError('关联张量须与主权重共同切分 ' + name + '/' + t['id'])
            pin = direct or inherited
            if pin and pin['scope'] == 'kernel':
                if not pin.get('span'):
                    raise ValueError(f"内核族 {pin['family']} 的 slices() 指定权重 {t['id']} 的 kernel 切分，"
                                     f"但该族没有共享核区间（spanPolicy: 'shared' 的 spans()）")
                if not any(o['choice']['axis'] == pin['axis'] for o in options.values()) and not replica:
                    raise ValueError(f"内核族 {pin['family']} 的 slices() 指定权重 {t['id']} 的切分 "
                                     f"kernel/{pin['axis']} 不支持此切分（块 {name}）")
                holders = split_tensor(base if replica else t, {'axis': pin['axis']}, [pin['span']])
                loc = (replicate(t, holders, 'kernel') if replica else
                       {'choice': {'scope': 'kernel', 'axis': pin['axis']}, 'holders': holders,
                        'copies': len(holders), 'outputElements': (t.get('dims') or {}).get('output') or 0,
                        'groupInputFraction': 1})
            elif pin:
                loc = options.get(pin['scope'] + '/' + pin['axis'])
                if not loc:
                    raise ValueError(f"内核族 {pin['family']} 的 slices() 指定权重 {t['id']} 的切分 "
                                     f"{pin['scope']}/{pin['axis']} 不支持此切分（块 {name}）")
            else:
                spec = None
                if plan_placements:
                    spec = plan_placements.get(name + '/' + base['id'])
                    if spec is None:
                        spec = plan_placements.get(base['id'])
                loc = options.get(str(spec.get('scope')) + '/' + str(spec.get('axis'))) if spec else \
                    next(iter(options.values()), None)
                if not loc:
                    raise ValueError('不支持的张量放置 ' + name + '/' + t['id'] + ' ' + stringify(spec))
            assigned[t['id']] = loc
            if loc['choice']['scope'] == 'host':
                host += loc['localBytes'] * loc['copies']
                host_global += t['bytes'] * loc['copies']
            else:
                node_weights += t['bytes'] * loc['copies']
                if pin:
                    if pinned_diff is None:
                        pinned_diff = [0.0] * (K + 1)
                    target = pinned_diff
                else:
                    target = diff
                for h in loc['holders']:
                    for run in h['runs']:
                        target[run['start']] += run['bytesPerCore']
                        target[run['end']] -= run['bytesPerCore']
            if detail:
                rec = {'block': name, 'id': t['id'], 'shape': t['shape'], 'dtype': t['dtype'],
                       'bytesPerInstance': t['bytes'], 'localCopies': loc['copies'],
                       'scope': loc['choice']['scope'], 'axis': loc['choice']['axis']}
                if loc['choice']['scope'] == 'host':
                    rec['hostRowsPerNode'] = loc['hostRowsPerNode']
                    rec['localBytes'] = loc['localBytes']
                if t.get('shardWith'):
                    rec['shardWith'] = t['shardWith']
                if replica:
                    rec['replicatedFor'] = replica
                if pin:
                    rec['pinnedBy'] = pin['family']
                rec['shards'] = [h['runs'] for h in loc['holders']]
                placements.append(rec)
    core_weights = [0.0] * K
    acc = 0.0
    for i in range(K):
        acc += diff[i]
        core_weights[i] = acc
    pinned_weights = None
    if pinned_diff is not None:
        pinned_weights = [0.0] * K
        acc = 0.0
        for i in range(K):
            acc += pinned_diff[i]
            pinned_weights[i] = acc
    return {'byBlock': by_block, 'placements': placements, 'coreWeights': core_weights,
            'pinnedWeights': pinned_weights, 'host': host, 'hostGlobal': host_global, 'nodeWeights': node_weights}


def memory(cfg, manifest, plan, allocation, seqs, kernel_layout):
    """window/state 留在核内，index 可溢出；history 先用共享存储再用宿主内存。"""
    totals = dict(compile_graph(manifest)['cacheBytes'])
    per_core = list(allocation['coreWeights'])
    if allocation['pinnedWeights'] is not None:
        pw = allocation['pinnedWeights']
        for i in range(len(per_core)):
            per_core[i] += pw[i]
    peak_weight_bytes = max(per_core)
    index_spill = local_over = local_history = 0
    residents = {}
    for g in seqs:
        r = residents.get(id(g))
        if r is None:
            residents[id(g)] = [g, 1]
        else:
            r[1] += 1
    core_mem, reserve = cfg['coreMem'], cfg['reserveMem']
    scratch_arr = kernel_layout['physicalScratch'] if kernel_layout else None
    tw, ts, ti, th = totals['window'], totals['state'], totals['index'], totals['history']
    no_shared = not cfg.get('shared')
    for g, copies in residents.values():
        count = g['end'] - g['start']
        gs = g['start']
        for i in range(g['start'], g['end']):
            def apportion(nbytes):
                return copies * (math.floor(nbytes / count) + (1 if i - gs < nbytes % count else 0))
            scratch = scratch_arr[i] if scratch_arr is not None else 0
            fixed = per_core[i] + reserve + apportion(tw) + apportion(ts) + scratch
            idx = apportion(ti)
            room = max(0, core_mem - fixed)
            local_over = max(local_over, fixed - core_mem)
            index_spill += max(0, idx - room)
            per_core[i] = fixed + min(idx, room)
            if no_shared:
                resident = min(apportion(th), max(0, core_mem - per_core[i]))
                local_history += resident
                per_core[i] += resident
    for k in list(totals.keys()):
        totals[k] *= len(plan['ctx'])
    shared_cfg = cfg.get('shared')
    shared_capacity = (shared_cfg.get('bytes') if shared_cfg else None) or 0
    shared_index = min(index_spill, shared_capacity)
    shared_history = min(totals['history'], shared_capacity - shared_index)
    cold_history = totals['history'] - shared_history - local_history
    cold_index = index_spill - shared_index
    cold_required = allocation['host'] + cold_index + cold_history
    out = {'nodeWeightBytes': allocation['nodeWeights'], 'hostWeightBytes': allocation['host'],
           'hostGlobalWeightBytes': allocation['hostGlobal'], 'peakWeightBytes': peak_weight_bytes,
           'peakCoreBytes': max(per_core), 'coreLimitBytes': core_mem}
    if kernel_layout:
        out['kernelScratchBytes'] = max(kernel_layout['physicalScratch'])
    if allocation['pinnedWeights'] is not None:
        out['kernelWeightBytes'] = max(allocation['pinnedWeights'])
    out.update({
        'perCoreReserve': reserve, 'cacheBytes': totals, 'indexSpill': index_spill, 'sharedIndex': shared_index,
        'sharedHistory': shared_history, 'localHistory': local_history, 'coldHistory': cold_history,
        'coldIndex': cold_index, 'sharedUsed': shared_index + shared_history, 'coldRequired': cold_required,
        'coldLimitBytes': cfg['cold']['bytes'],
        'excessBytes': local_over + max(0, cold_required - cfg['cold']['bytes']), 'localExcessBytes': local_over,
        'historyColdFraction': cold_history / totals['history'] if totals['history'] else 0,
        'historyLocalFraction': local_history / totals['history'] if totals['history'] else 0,
        'indexSharedFraction': shared_index / totals['index'] if totals['index'] else 0,
        'indexColdFraction': cold_index / totals['index'] if totals['index'] else 0, 'perCore': per_core})
    return out


def _count(h):
    return h['end'] - h['start']


def _per_second(n, us):
    """n * 1e6 / us，us 为 0 时与 JS 一样得到 Infinity。"""
    return n * 1e6 / us if us else (math.inf if n else math.nan)


def stripes(ivs):
    out = []
    for h in ivs:
        s = dict(h)
        w = h['end'] - h['start']
        s['width'] = w
        s['peakFraction'] = 1 / w
        out.append(s)
    return out


_MATRIX_KINDS = frozenset(['matmul', 'grouped_matmul', 'hc_pre', 'router'])


def geometry(op, assigned, wave, layout, producer, claim):
    """K 切的 GEMV 消费输入分片并产生部分和（按环形 all-reduce 计），N 切消费整份输入。"""
    primary = assigned.get(op['weights'][0]) if op['weights'] else None
    kind, scope = op['kind'], op['scope']
    matrix = kind in _MATRIX_KINDS
    if claim:
        active = claim['active']
        lanes = stripes([{'start': h['start'], 'end': h['start'] + active}
                         for h in wave['kernelGroups'][claim['family']['name']]])
        partition = 'sequence'
    elif scope == 'sequence':
        lanes, partition = wave['groups'], 'sequence'
    elif scope == 'host':
        lanes, partition = [], 'host'
    elif primary and primary['holders']:
        lanes, partition = primary['holders'], scope
    else:
        lanes = layout.get(scope)
        if lanes is None:
            lanes = layout['all']
        partition = scope
    if kind == 'swiglu_quant' and producer and producer['partition'] == scope and not producer['replicated']:
        lanes = producer['lanes']
    col = matrix and primary is not None and primary['choice']['axis'] == 'input'
    is_lookup = kind == 'lookup'
    return {'lanes': lanes, 'partition': partition, 'col': col, 'primary': primary, 'isLookup': is_lookup,
            'replicated': col or (claim['family']['replicated'] if claim else kind == 'sparse_attention')
            or kind == 'score_topk',
            'shardedOutput': not is_lookup,
            'inputSharded': col or kind == 'swiglu_quant' or kind == 'rms_quant'}


def peak_fraction(h):
    pf = h.get('peakFraction')
    if pf is not None:
        return pf
    pf = h.get('_peakFraction')
    if pf is None:
        w = h['width']
        pf = 0
        for r in h['runs']:
            v = r['indicesPerCore'] / w
            if v > pf:
                pf = v
        h['_peakFraction'] = pf
    return pf


def remote_fraction(src, dst):
    """最忙消费者的接收量上界；只有同一 token/专家的本地片可以扣除。"""
    if dst['partition'] == 'host' or src['partition'] == 'host':
        return 1
    same_instances = src['partition'] == dst['partition']
    worst = 0
    src_lanes, dst_lanes = src['lanes'], dst['lanes']
    single = src_lanes[0] if len(src_lanes) == 1 else None
    for i, d in enumerate(dst_lanes):
        if single is not None:
            s = single
        elif same_instances:
            s = src_lanes[i] if i < len(src_lanes) else None
        else:
            s = None
        target = peak_fraction(d) if dst['inputSharded'] else 1
        if not s or s['start'] > d['start'] or s['end'] < d['end']:
            worst = max(worst, target)
            continue
        if src['replicated']:
            continue
        if not src['shardedOutput']:
            worst = max(worst, 0 if _count(s) == 1 and _count(d) == 1 else target)
            continue
        if dst['inputSharded']:
            aligned = s is d
            if not aligned:
                sr, dr = s.get('runs'), d.get('runs')
                aligned = bool(sr is not None and dr is not None and s['width'] == d['width']
                               and _count(s) == _count(d) and s['start'] == d['start'] and len(sr) == len(dr)
                               and all(r['end'] == dr[j]['end'] and r['indicesPerCore'] == dr[j]['indicesPerCore']
                                       for j, r in enumerate(sr)))
            worst = max(worst, 0 if aligned else target)
            continue
        sr = s.get('runs')
        least = min(r['indicesPerCore'] / s['width'] for r in sr) if sr is not None else 1 / _count(s)
        worst = max(worst, 1 - least)
    return worst


def traffic(op, cap):
    local = shared = cold = 0
    for a in op.get('access') or []:
        tier, read, write = a['tier'], a['read'], a.get('write')
        nbytes = read + (write if write is not None else 0)
        if tier == 'host':
            cold += nbytes
        elif tier == 'history':
            cold += nbytes * cap['historyColdFraction']
            local += nbytes * cap['historyLocalFraction']
            if cap['sharedHistory']:
                shared += nbytes * (1 - cap['historyColdFraction'])
        elif tier == 'index':
            cold += nbytes * cap['indexColdFraction']
            shared += nbytes * cap['indexSharedFraction']
            local += nbytes * (1 - cap['indexSharedFraction'] - cap['indexColdFraction'])
        else:
            local += nbytes
    return {'local': local, 'shared': shared, 'cold': cold}


def crosses_region(src, dst, region_width):
    hs = list(src['lanes']) + list(dst['lanes'])
    if not hs:
        return False
    region = math.floor(hs[0]['start'] / region_width)
    return any(math.floor(h['start'] / region_width) != region or
               math.floor((h['end'] - 1) / region_width) != region for h in hs)


def weight_shares_for(op, assigned, ranges, active, weight_bytes):
    """逐 rank 的权重份额：本地常驻份额与其余远端读取。没有权重时返回 None。"""
    if not weight_bytes or not ranges:
        return None
    out = []
    for span in ranges:
        local = [0.0] * active
        remote = [0.0] * active
        for r in range(active):
            core = span['start'] + r
            resident = 0
            for wid in op['weights']:
                loc = assigned.get(wid)
                if not loc or not loc['holders']:
                    continue
                for h in loc['holders']:
                    for run in h['runs']:
                        if run['start'] <= core < run['end']:
                            resident += run['bytesPerCore']
            local[r] = min(weight_bytes, resident)
            remote[r] = weight_bytes - local[r]
        out.append({'local': local, 'remote': remote})
    return out


def parts(op, assigned, geom, incoming, wave, cfg, network, traf, cap, claim, detail):
    partition = geom['partition']
    per_lane = 1 if partition == 'sequence' else (wave['n'] * network['lam'] if partition == 'routed' else wave['n'])
    lanes = geom['lanes']
    total_n = per_lane * (len(lanes) if partition in ('sequence', 'routed') else 1)
    peak = 0
    max_width = 1
    for h in lanes:
        pf = peak_fraction(h)
        if pf > peak:
            peak = pf
        w = h['end'] - h['start']
        if w > max_width:
            max_width = w
    weight_bytes = 0
    if op.get('readWeights') is not False:
        for wid in op['weights']:
            loc = assigned[wid]
            if not loc['holders']:
                continue
            weight_bytes += max(h['peak'] for h in loc['holders'])
    recv = 0
    crosses = False
    kind = op['kind']
    input_fraction = claim['family'].get('inputFraction') if claim else None
    for index, e in enumerate(incoming):
        nbytes = e['bytes']
        if nbytes <= 0:
            continue
        if kind == 'grouped_matmul':
            group_fraction = geom['primary']['groupInputFraction']
        elif input_fraction is not None:
            group_fraction = input_fraction(claim['record'], index)
            if group_fraction is None:
                group_fraction = 1
        else:
            group_fraction = 1
        source_geom = e['source']['geom']
        remote = nbytes * group_fraction * remote_fraction(source_geom, geom)
        recv += remote
        if remote > 0 and not crosses and crosses_region(source_geom, geom, cfg['coresPerRegion']):
            crosses = True
    recv += max(0, op['inputBytes'] - jsum(e['bytes'] for e in incoming))
    if claim:
        ranges = wave['kernelGroups'][claim['family']['name']]
        return claim['family']['price']({
            'op': op, 'record': claim['record'], 'wave': wave, 'ranges': ranges, 'cfg': cfg,
            'network': network, 'cap': cap, 'traf': traf, 'inputBytes': recv, 'inputCrosses': crosses,
            'weightBytes': weight_bytes,
            'weightShares': weight_shares_for(op, assigned, ranges, claim['active'], weight_bytes),
            'detail': detail})
    ring = 2 * (1 - 1 / max_width)
    reduce = 0
    if geom['col']:
        mixer = network.get('hcMult')
        nbytes = (network['experts'] * 4 if kind == 'router' else
                  4 * (mixer * (mixer + 2) + 1) if kind == 'hc_pre' else 4 * geom['primary']['outputElements'])
        reduce = ring * nbytes
    if kind == 'rms_quant':
        reduce = ring * 4
    if kind == 'sparse_attention':
        reduce = ring * 4 * network['heads'] * (network['headDim'] + 2)
    if kind == 'score_topk':
        group = 1
        while group < max_width:
            reduce += 8 * min(network['indexTopk'], group * math.ceil(op['scoredRows'] / max_width))
            group *= 2
        reduce += 4 * min(network['indexTopk'], op['scoredRows']) * (1 - 1 / max_width)
    cpr = cfg['coresPerRegion']
    collective_cross = reduce > 0 and any(
        math.floor(h['start'] / cpr) != math.floor((h['end'] - 1) / cpr) for h in lanes)
    sio = cfg['sioLatency']
    cross_region_us = (int(crosses) + 2 * int(collective_cross)) * sio
    local_fraction = peak
    if kind == 'lookup':
        local_fraction = 1
    read_us = (weight_bytes + per_lane * traf['local'] * local_fraction) / cfg['memRate']
    compute_us = per_lane * op['flops'] * peak / cfg['flops']
    network_us = (recv + reduce) * per_lane / cfg['nocRate'] + cross_region_us
    shared_us = traf['shared'] * total_n / cfg['shared']['rate'] if traf['shared'] else 0
    cold_us = traf['cold'] * total_n / cfg['cold']['rate']
    remote_n = wave['n'] * (1 - 1 / cfg['N'])
    host_lookup = kind == 'lookup' and op['scope'] == 'host'
    dispatch_us = remote_n * (op['inputBytes'] if host_lookup else
                              network['topE'] * op['outputBytes'] if kind == 'dispatch' else 0) / cfg['uplink']['dispatch']
    combine_us = remote_n * (op['outputBytes'] if host_lookup else
                             network['topE'] * network['hidden'] * 2 if kind == 'combine' else 0) / cfg['uplink']['combine']
    uplink_us = dispatch_us + combine_us
    if op.get('queryRopeFlops'):
        has_rows = op['windowRows'] + op['compressedRows'] > 0
        rope_bytes = query_rope_traffic(network['heads'], network['ropeDim']) if has_rows else 0
        query = query_preparation(cfg, recv, crosses, op['queryRopeFlops'] if has_rows else 0, rope_bytes)
        orf = op.get('outputRopeFlops')
        output_rope_flops = orf if orf is not None else 3 * network['heads'] * network['ropeDim']
        post_us = output_rope_flops / cfg['flops']
        scan_compute_us = (op['flops'] - op['queryRopeFlops'] - output_rope_flops) * peak / cfg['flops']
        scan_network_us = reduce / cfg['nocRate'] + 2 * int(collective_cross) * sio
        scan_us = max(read_us, scan_compute_us, scan_network_us, shared_us, cold_us)
        out = {'readUs': query['readUs'] + read_us, 'computeUs': query['computeUs'] + scan_compute_us + post_us,
               'networkUs': query['inputUs'] + scan_network_us, 'crossRegionUs': cross_region_us,
               'sharedUs': shared_us, 'coldUs': cold_us, 'uplinkUs': uplink_us, 'dispatchUs': dispatch_us,
               'combineUs': combine_us, 'duration': query['inputUs'] + query['queryRopeUs'] + scan_us + post_us}
        if detail:
            out['queryRope'] = {'inputUs': query['inputUs'], 'queryRopeUs': query['queryRopeUs'],
                                'queryRopeTrafficBytes': rope_bytes, 'scanUs': scan_us, 'postUs': post_us}
        return out
    duration = max(read_us, compute_us, network_us, shared_us, cold_us, uplink_us)
    return {'readUs': read_us, 'computeUs': compute_us, 'networkUs': network_us, 'crossRegionUs': cross_region_us,
            'sharedUs': shared_us, 'coldUs': cold_us, 'uplinkUs': uplink_us, 'dispatchUs': dispatch_us,
            'combineUs': combine_us, 'duration': duration}


PORT_NAMES = ['shared', 'cold', 'dispatch', 'combine']


def schedule(cfg, manifest, plan, env, allocation, cap, seqs, detail, kernel_layout):
    """有限的一步解码：按块、波次和拓扑顺序发射；互不相交的所有者可重叠。"""
    fx = fix_parts(cfg)
    K = cfg['K']
    all_ = stripes(env['layout']['all'])
    layout = {'topE': 0, 'ropeDim': 0}
    layout.update(manifest['config'])
    layout.update({'all': all_, 'dense': all_, 'routed': stripes(env['layout']['routed']),
                   'shared': stripes(env['layout']['shared']), 'lam': env['layout']['lam']})
    W = plan['W']
    n_seqs = len(seqs)
    waves = []
    for i in range(W):
        a, b = (i * n_seqs) // W, ((i + 1) * n_seqs) // W
        waves.append({'id': i, 'n': b - a, 'groups': stripes(seqs[a:b]),
                      'kernelGroups': ({name: spans[a:b] for name, spans in kernel_layout['ranges'].items()}
                                       if kernel_layout else None),
                      'kernelTraffic': {} if kernel_layout else None,
                      'values': {}, 'ready': 0, 'tail': None})
    core_free = [0.0] * K
    ports = {'shared': 0, 'cold': 0, 'dispatch': 0, 'combine': 0}
    sched = plan.get('schedule')
    capture = bool(detail) or ((sched or {}).get('policy') or 'fixed') != 'fixed'
    tasks, block_results = [], []
    cuts = bytearray(K + 1)
    cuts[0] = cuts[K] = 1

    def record(block_index, wave_id, parents, start, duration, lanes, claims, trace):
        index = len(tasks)
        for h in lanes:
            cuts[h['start']] = 1
            cuts[h['end']] = 1
        unique_parents = list(dict.fromkeys(parents))
        tasks.append({'block': block_index, 'wave': wave_id, 'parents': unique_parents, 'children': [],
                      'lanes': lanes, 'claims': claims, 'duration': duration, 'fixedStart': start, 'trace': trace})
        for p in unique_parents:
            tasks[p]['children'].append(index)
        if trace is not None:
            trace['coreRanges'] = [[h['start'], h['end']] for h in lanes]
            trace['ports'] = claims
        return index

    layers, globals_ = [], []
    claims_map = kernel_layout['claims'] if kernel_layout else None
    busy_scope_none = cfg['busyScope'] == 'none'
    strict = plan['sync'] == 'strict'
    wait_cfg = dict(cfg, model={'topE': layout['topE']})
    for block_index, b in enumerate(env['blocks']):
        blk, name, ops = b['block'], b['name'], b['ops']
        rows, boundaries = [], []
        layer = name != 'input' and name != 'output'
        assigned = allocation['byBlock'][id(blk)]
        for wave in waves:
            ready = wave['ready']
            owns_header = layer and not busy_scope_none
            head_start = max(ready, max(core_free)) if owns_header else ready
            if layer:
                ready = head_start + fx['busy']
                if owns_header:
                    core_free = [ready] * K
            boundary = {'wave': wave['id'], 'head': {}, 'tail': {}} if detail else None
            if detail:
                boundaries.append(boundary)
            head = tail_parents = None
            if capture:
                head = record(block_index, wave['id'], [] if wave['tail'] is None else [wave['tail']],
                              head_start, fx['busy'] if layer else 0, all_ if owns_header else [], [],
                              boundary['head'] if boundary else None)
                tail_parents = [head]
            end = ready
            values = wave['values']
            for item in ops:
                op, qualified, edges = item['op'], item['id'], item['edges']
                incoming = [{'source': values[e['from']], 'bytes': e['bytes']} for e in edges]
                claim = claims_map.get(id(op)) if claims_map else None
                geom = geometry(op, assigned, wave, layout, incoming[0]['source']['geom'] if incoming else None, claim)
                cost = parts(op, assigned, geom, incoming, wave, cfg, layout, traffic(op, cap), cap, claim, detail)
                start = ready
                for e in incoming:
                    se = e['source']['end']
                    if se > start:
                        start = se
                for h in geom['lanes']:
                    hs, he = h['start'], h['end']
                    if he > hs:
                        m = max(core_free[hs:he])
                        if m > start:
                            start = m
                if cost['sharedUs'] > 0:
                    start = max(start, ports['shared'])
                if cost['coldUs'] > 0:
                    start = max(start, ports['cold'])
                if cost['dispatchUs'] > 0:
                    start = max(start, ports['dispatch'])
                if cost['combineUs'] > 0:
                    start = max(start, ports['combine'])
                finish = start + cost['duration']
                for h in geom['lanes']:
                    hs, he = h['start'], h['end']
                    if he > hs:
                        core_free[hs:he] = [finish] * (he - hs)
                if cost['sharedUs'] > 0:
                    ports['shared'] = finish
                if cost['coldUs'] > 0:
                    ports['cold'] = finish
                if cost['dispatchUs'] > 0:
                    ports['dispatch'] = finish
                if cost['combineUs'] > 0:
                    ports['combine'] = finish
                row = None
                if detail:
                    row = {'wave': wave['id'], 'id': op['id'], 'kind': op['kind'], 'scope': op['scope']}
                    row.update(cost)
                task = None
                if capture:
                    claims = [p for p in PORT_NAMES if cost[p + 'Us'] > 0]
                    task = record(block_index, wave['id'], [head] + [e['source']['task'] for e in incoming], start,
                                  cost['duration'], geom['lanes'], claims, row)
                    tail_parents.append(task)
                values[qualified] = {'geom': geom, 'end': finish, 'task': task}
                if finish > end:
                    end = finish
                if detail:
                    rows.append(row)
            wait_us = 0
            if layer:
                peers = cfg['N'] - 1 if strict else wait_set(
                    wait_cfg, 1 if cfg['waitModel'] == 'sequence' else wave['n'])
                wait_us = fx['net'] + jitter(cfg, peers)
            if capture:
                wave['tail'] = record(block_index, wave['id'], tail_parents, end, wait_us, [], [],
                                      boundary['tail'] if boundary else None)
            wave['ready'] = end + wait_us
        if detail:
            summary = {'block': name, 'id': blk['id'], 'mode': blk.get('mode', name),
                       'waveLatencyUs': [], 'boundaries': boundaries, 'ops': rows}
            (layers if layer else globals_).append(summary)
            block_results.append(summary)
    fixed_us = max(w['ready'] for w in waves)
    if not capture:
        return {'tpot': fixed_us, 'throughput': _per_second(n_seqs, fixed_us), 'layers': layers, 'globals': globals_,
                'waveFinishUs': [w['ready'] for w in waves]}
    segment = [0] * (K + 1)
    for i in range(1, K + 1):
        segment[i] = segment[i - 1] + cuts[i]
    segments = segment[K]
    seen = [0] * segments
    for i, t in enumerate(tasks):
        resources = []
        for h in t['lanes']:
            for j in range(segment[h['start']], segment[h['end']]):
                if seen[j] == i + 1:
                    continue
                seen[j] = i + 1
                resources.append(j)
        for port in t['claims']:
            resources.append(segments + PORT_NAMES.index(port))
        t['resources'] = resources
    chosen = choose_schedule(tasks, segments + len(PORT_NAMES), fixed_us, sched if sched is not None else None)
    if detail:
        for i, task in enumerate(tasks):
            task['trace']['startUs'] = chosen['starts'][i]
            task['trace']['endUs'] = chosen['starts'][i] + task['duration']
        previous = [0] * W
        for blkr in block_results:
            wl = [None] * W
            for bd in blkr['boundaries']:
                wv, tail = bd['wave'], bd['tail']
                wl[wv] = tail['endUs'] - previous[wv]
                previous[wv] = tail['endUs']
            blkr['waveLatencyUs'] = wl
            blkr['latencyUs'] = max(wl)
    wave_finish = [chosen['starts'][w['tail']] + tasks[w['tail']]['duration'] for w in waves]
    out = {}
    if sched:
        p = dict(plan)
        p['schedule'] = chosen['policy']
        out['plan'] = p
    out.update({'tpot': chosen['end'], 'throughput': _per_second(n_seqs, chosen['end']), 'layers': layers,
                'globals': globals_, 'waveFinishUs': wave_finish, 'scheduling': chosen['scheduling']})
    return out


def evaluate_graph(cfg, manifest, plan_in, detail=False):
    plan = {'W': 1, 'sync': 'strict', 'slotMode': 'equal', 'mtp': False}
    plan.update(plan_in)
    rk = resolve_plan_kernels(plan)
    kernels, kernel_error = rk['kernels'], rk['reason']
    plan.pop('attention', None)
    if kernels:
        plan['kernels'] = kernels
    else:
        plan.pop('kernels', None)

    def reject(reason):
        return {'plan': plan, 'feasible': False, 'reasons': [reason], 'tpot': None, 'throughput': 0,
                'capacity': {'excessBytes': math.inf}, 'placements': [], 'layers': [], 'globals': []}

    if kernels is None:
        return reject(kernel_error)
    if plan.get('mtp'):
        return reject('目标模型单 token 图未包含草稿模型与验收开销')
    if not valid_schedule(plan.get('schedule')):
        return reject('未知排程策略或无效的优先级参数')
    ctx = plan.get('ctx')
    if not isinstance(ctx, list) or not ctx or not all(n == manifest['context'] for n in ctx):
        return reject('此清单按给定上下文实例化，每条序列的上下文须与清单一致')
    if not is_safe_int(cfg.get('N')) or cfg['N'] < 1 or not is_safe_int(cfg.get('K')) or cfg['K'] < 1:
        return reject('节点数与核数必须为正整数')
    if plan['sync'] not in ('strict', 'relaxed') or plan['slotMode'] not in ('equal', 'proportional'):
        return reject('未知同步方式或专家槽分配方式')
    W = plan['W']
    if not is_safe_int(W) or W < 1 or W > len(ctx) or (plan['sync'] == 'strict' and W > 1):
        return reject('波次数必须介于 1 与序列数之间，严格同步使用单波次')
    group_count = math.ceil(len(ctx) / W) if plan.get('groupMode') == 'wave-shared' else len(ctx)
    sizes = plan.get('groups')
    if sizes is None:
        sizes = integer_sizes(cfg['K'], [1] * group_count)
    if (not isinstance(sizes, list) or len(sizes) != group_count
            or not all(is_safe_int(n) and n > 0 for n in sizes) or jsum(sizes) != cfg['K']):
        return reject('每个物理核组至少需要一个整数核，同波序列须分组，所有核组应覆盖节点')
    kernel_problem = validate_kernels(kernels, {'K': cfg['K'], 'cfg': cfg, 'manifest': manifest,
                                                'plan': dict(plan, groups=sizes)})
    if kernel_problem:
        return reject(kernel_problem)
    env = prepare(cfg, manifest, plan)
    if not env:
        return reject('节点工人核数不足以放置本地专家槽')
    for id_, c in (plan.get('placements') or {}).items():
        opts = env['choices'].get(id_)
        key = (str(c.get('scope')) if isinstance(c, dict) else 'undefined') + '/' + \
              (str(c.get('axis')) if isinstance(c, dict) else 'undefined')
        if not opts or key not in opts:
            return reject('未知或不可独立切分的权重配置 ' + id_)
    homes = intervals(sizes)
    groups = []
    for w in range(W):
        first, end = (w * len(ctx)) // W, ((w + 1) * len(ctx)) // W
        for i in range(first, end):
            groups.append(homes[i if group_count == len(ctx) else i - first])
    kernel_layout = (layout_kernels(manifest, kernels, groups, W, cfg['K'],
                                    {'plan': plan, 'slots': env['layout']['slots']}) if kernels else None)
    estimate_only = []
    if kernel_layout:
        for claim in kernel_layout['claims'].values():
            spec = claim['record'].get('spec') if isinstance(claim['record'], dict) else None
            if spec and spec.get('estimateOnly') and claim['family']['name'] not in estimate_only:
                estimate_only.append(claim['family']['name'])
    key = (stringify(plan.get('placements') or {})
           if not detail and not (kernel_layout and kernel_layout['weightRules']) else None)
    if key is not None and env['last'] and env['last']['key'] == key:
        allocation = env['last']['allocation']
    else:
        allocation = place(env, cfg, plan, detail, kernel_layout['weightRules'] if kernel_layout else None)
        if key is not None:
            env['last'] = {'key': key, 'allocation': allocation}
    capacity = memory(cfg, manifest, plan, allocation, groups, kernel_layout)
    reasons = []
    if capacity['localExcessBytes'] > 0:
        reasons.append('最满核心的本地常驻数据超过私有内存')
    if capacity['coldRequired'] > capacity['coldLimitBytes']:
        reasons.append('宿主常驻表与溢出缓存超过冷仓容量')
    slots_src = env['layout']['slots']
    slots = []
    for i, h in enumerate(slots_src):
        s = dict(h)
        last = i == len(slots_src) - 1
        s['kind'] = 'shared' if last else 'routed'
        s['load'] = 1 if last else env['layout']['lam']
        slots.append(s)
    times = ({'tpot': None, 'throughput': 0, 'layers': [], 'globals': []} if reasons else
             schedule(cfg, manifest, plan, env, allocation, capacity, groups, detail, kernel_layout))
    lay = {'slots': slots, 'groups': groups, 'groupCount': group_count}
    if kernel_layout and kernel_layout['ranges']:
        lay['kernels'] = dict(kernel_layout['ranges'])
    out = {'plan': plan, 'feasible': not reasons, 'reasons': reasons, 'capacity': capacity, 'layout': lay}
    if estimate_only:
        out['estimateOnlyKernels'] = estimate_only
    out['placements'] = allocation['placements']
    out.update(times)
    return out
