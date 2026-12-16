"""求解器侧的逻辑 DAG 视图（graphdomains.mjs 的移植）。

输入记录保持可序列化，不写入核号、波次或 tile 大小；提交的图视为不可变。
"""
from ._js import is_safe_int, is_finite, stringify

_compiled = {}   # id(manifest) -> (manifest, result)
SCOPES = ['all', 'routed', 'shared']


def _positive(n):
    return is_safe_int(n) and n > 0


def _cost(n):
    return is_finite(n) and n >= 0


def _require(ok, name, field):
    if not ok:
        raise TypeError(name + ' 缺少或含有无效的' + field + '标注')


def check_tensor(t, name):
    copies = t.get('copies', 1)
    copies = 1 if copies is None else copies
    _require(t.get('id') and _positive(copies) and is_safe_int(t.get('bytes')) and t['bytes'] >= 0,
             name, ' bytes/copies ')
    _require(t.get('scope') in SCOPES + ['dense', 'sequence', 'host'] and isinstance(t.get('axes'), list),
             name, ' scope/axes ')
    if t.get('scopes') is not None:
        _require(isinstance(t['scopes'], list) and all(s in SCOPES for s in t['scopes']), name, ' scopes ')
    for axis in t['axes']:
        _require(axis in ('input', 'output') and _positive((t.get('dims') or {}).get(axis))
                 and _positive((t.get('grain') or {}).get(axis)), name, ' dims/grain ' + axis + ' ')


def domain(t, consumers, name, has_experts):
    """张量可用 scopes 收窄池；每个消费者可经 split.{axes,scopes} 再限制主权重。"""
    pools = [t['scope']] if t['scope'] in ('routed', 'shared') else SCOPES if has_experts else ['all']
    axes = t['axes'] if t['axes'] else ['none']
    choices = []
    for scope in pools:
        for axis in axes:
            if t.get('scopes') is not None and scope not in t['scopes']:
                continue
            ok = True
            for op in consumers:
                split = op.get('split') or {}
                if split.get('scopes') is not None and scope not in split['scopes']:
                    ok = False
                    break
                if split.get('axes') is not None and axis not in split['axes']:
                    ok = False
                    break
            if ok:
                choices.append({'scope': scope, 'axis': axis})
    _require(len(choices), name, '合法切分')
    return choices


def compile_block(blk, name, upstream, external, has_experts):
    tensors, replicas, consumers = {}, {}, {}
    for t in blk['tensors']:
        check_tensor(t, name + '/' + t['id'])
        if t['id'] in tensors:
            raise ValueError('重复张量 ' + name + '/' + t['id'])
        tensors[t['id']] = t
        consumers[t['id']] = []
    ops = []
    for op in blk['ops']:
        id_ = name + '/' + str(op.get('id'))
        _require(op.get('id') and op.get('kind') and op.get('scope') in SCOPES + ['dense', 'sequence', 'host'],
                 id_, ' kind/scope ')
        for field in ('inputBytes', 'outputBytes', 'flops'):
            _require(_cost(op.get(field)), id_, ' ' + field + ' ')
        _require(isinstance(op.get('access'), list) and all(
            a.get('tier') and _cost(a.get('read')) and _cost(a.get('write', 0) if a.get('write') is not None else 0)
            for a in op['access']), id_, ' access ')
        _require(isinstance(op.get('edges'), list) and isinstance(op.get('weights'), list), id_, ' edges/weights ')
        if op.get('split') is not None:
            _require(isinstance(op['split'], dict), id_, ' split ')
            for field, legal in (('axes', ['input', 'output', 'none']), ('scopes', SCOPES)):
                lst = op['split'].get(field)
                if lst is not None:
                    _require(isinstance(lst, list) and all(x in legal for x in lst), id_,
                             '合法切分 split.' + field + ' ')
        if id_ in upstream:
            raise ValueError('重复算子 ' + id_)
        edges = [{'from': name + '/' + e['from'], 'bytes': e['bytes']} for e in op['edges']]
        edges.extend(external.get(id_, []))
        for e in edges:
            if e['from'] not in upstream:
                raise ValueError('清单引用尚未执行的上游 ' + e['from'] + ' → ' + id_)
            _require(_cost(e['bytes']), id_, ' edge.bytes ')
        if op.get('deps') is not None:
            _require(isinstance(op['deps'], list) and len(op['deps']) == len(op['edges'])
                     and all(frm == op['edges'][i]['from'] for i, frm in enumerate(op['deps'])), id_, ' deps/edges ')
        upstream.add(id_)
        for i, weight in enumerate(op['weights']):
            t = tensors.get(weight)
            if not t:
                raise ValueError('未声明权重 ' + name + '/' + weight)
            if op['scope'] == 'host' or t.get('shardWith'):
                continue
            if op['scope'] == 'sequence':
                replicas[weight] = 'sequence'
            elif i > 0:
                replicas[weight] = op['weights'][0]
            else:
                consumers[weight].append(op)
        ops.append({'op': op, 'id': id_, 'edges': edges})

    choices = {}
    for t in tensors.values():
        if t.get('shardWith') or t['id'] in replicas or t['scope'] == 'host':
            continue
        choices[t['id']] = domain(t, consumers[t['id']], name + '/' + t['id'], has_experts)
    weights = []
    for t in blk['tensors']:
        replica = replicas.get(t.get('shardWith') or t['id'])
        base_id = t.get('shardWith') or (replica if replica and replica != 'sequence' else t['id'])
        base = tensors.get(base_id)
        if not base or (t.get('shardWith') and base.get('shardWith')) or (replica and base.get('shardWith')):
            raise ValueError('无效的关联权重 ' + name + '/' + t['id'])
        if t.get('shardWith'):
            _require(t['scope'] == base['scope'] and (t.get('copies') or 1) == (base.get('copies') or 1)
                     and all(a in t['axes'] and t['dims'][a] == base['dims'][a] and t['grain'][a] == base['grain'][a]
                             for a in base['axes']), name + '/' + t['id'], ' shardWith ')
        weights.append({'t': t, 'base': base, 'replica': replica, 'choices': choices.get(base['id'])})
    return {'name': name, 'block': blk, 'ops': ops, 'weights': weights, 'choices': choices}


def cache_totals(layers):
    """缓存记录按层级有固定放置规则；每个 owner 的 bank 每序列只计一次。"""
    totals = {'window': 0, 'index': 0, 'history': 0, 'state': 0}
    for layer in layers:
        nbytes = {'window': 0, 'index': 0, 'history': 0, 'state': 0}
        for t in layer.get('cacheTensors') or []:
            _require(t.get('tier') in nbytes and is_safe_int(t.get('bytes')) and t['bytes'] >= 0
                     and (t.get('owner') is None or t['owner'] == layer['id']),
                     'L' + str(layer['id']) + '/' + t['id'], ' tier/bytes/owner ')
            nbytes[t['tier']] += t['bytes']
        for tier in totals:
            declared = (layer.get('cacheBytes') or {}).get(tier)
            if declared is None:
                declared = nbytes[tier]
            _require(is_safe_int(declared) and declared >= 0 and
                     (not layer.get('cacheTensors') or nbytes[tier] == declared),
                     'L' + str(layer['id']), ' cacheBytes.' + tier + ' ')
            totals[tier] += declared
    return totals


def compile_graph(manifest):
    hit = _compiled.get(id(manifest))
    if hit and hit[0] is manifest:
        return hit[1]
    external, upstream = {}, set()
    for e in manifest.get('dependencies') or []:
        external.setdefault(e['to'], []).append(e)
    has_experts = (manifest['config'].get('experts') or 0) > 0
    blocks = []
    for b in [manifest['input']] + manifest['layers'] + [manifest['output']]:
        name = 'input' if b is manifest['input'] else 'output' if b is manifest['output'] else 'L' + str(b['id'])
        blocks.append(compile_block(b, name, upstream, external, has_experts))
    for to in external:
        if to not in upstream:
            raise ValueError('未知下游算子 ' + to)
    by_id = {}
    for blk in blocks:
        for id_, options in blk['choices'].items():
            by_id.setdefault(id_, []).append({'id': blk['name'] + '/' + id_, 'choices': options})
    domains = []
    for id_, entries in by_id.items():
        choices = entries[0]['choices']
        key = stringify(choices)
        if all(stringify(e['choices']) == key for e in entries):
            domains.append({'id': id_, 'choices': choices})
        else:
            domains.extend(entries)
    result = {'blocks': blocks, 'domains': domains, 'cacheBytes': cache_totals(manifest['layers'])}
    _compiled[id(manifest)] = (manifest, result)
    return result


def tensor_domains(manifest):
    return compile_graph(manifest)['domains']
