"""内核族注册表与通用布局（kernels.mjs 的移植）。

内核族是一个 dict，键与 JS 版相同：
  claims(op) / prepare(op, config, ctx) / legal(config, ctx) / seeds(plan, ctx) / grid(plan, ctx)
  fit(plan, config, ctx) / order(config) / cores(config) / activeCores(record) / scratch(record)
  price(args)；可选 spans(config, ctx)、slices(config, ctx)、spanPolicy='shared'、replicated、
  inputFraction(record, i)、refinements(plan, ctx)。
评估器只通过本模块查找内核族；求解器通过 seeds/grid/legal/fit 读取调优空间。
"""
import json

from ._js import is_safe_int, stringify

_families = {}
_registry_version = 0

REQUIRED = ['claims', 'legal', 'seeds', 'grid', 'fit', 'order', 'prepare',
            'cores', 'scratch', 'activeCores', 'price']


class Family(dict):
    """只读内核族；支持 family['name'] 与 family.name 两种写法。"""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:
            raise AttributeError(key) from exc

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other


def register_kernel_family(family):
    global _registry_version
    if not isinstance(family, dict) or not isinstance(family.get('name'), str) or not family['name']:
        raise TypeError('内核族须提供非空字符串 name')
    for key in REQUIRED:
        if not callable(family.get(key)):
            raise TypeError(f"内核族 {family['name']} 缺少 {key}()")
    frozen = Family({'replicated': False})
    frozen.update(family)
    _families[frozen['name']] = frozen
    _registry_version += 1
    return frozen


def unregister_kernel_family(name):
    global _registry_version
    if name not in _families:
        return False
    del _families[name]
    _registry_version += 1
    return True


def kernel_family(name):
    return _families.get(name)


_scans = {}


def families_in(manifest):
    """每个清单上各族认领的算子及其所在块：{族名: {'family', 'ops': [{'op','block'}]}}。"""
    memo = _scans.get(id(manifest))
    if not memo or memo['manifest'] is not manifest or memo['version'] != _registry_version:
        entries = {}
        blocks = [manifest.get('input')] + (manifest.get('layers') or []) + [manifest.get('output')]
        for family in _families.values():
            ops = []
            for blk in blocks:
                if not blk:
                    continue
                for op in blk['ops']:
                    if family['claims'](op):
                        ops.append({'op': op, 'block': blk})
            if ops:
                entries[family['name']] = {'family': family, 'ops': ops}
        memo = {'manifest': manifest, 'version': _registry_version, 'entries': entries}
        _scans[id(manifest)] = memo
    return memo['entries']


def resolve_plan_kernels(plan):
    """plan['kernels'] 为正式写法；plan['attention'] 是 sparse_attention 的历史别名
    （两者同时给出时以 kernels 为准）。键不存在等同于 JS 的 undefined。"""
    kernels = {}
    plan = plan or {}
    if 'kernels' in plan:
        source = plan['kernels']
        if not isinstance(source, dict):
            return {'kernels': None, 'reason': '内核配置须按内核族命名：plan.kernels[族] 给出该族的配置'}
        kernels.update(source)
    if 'attention' in plan and 'sparse_attention' not in kernels:
        kernels['sparse_attention'] = plan['attention']
    return {'kernels': kernels, 'reason': None}


def validate_kernels(kernels, ctx):
    for name, config in kernels.items():
        family = _families.get(name)
        if not family:
            return '未知的内核族 ' + name
        problem = family['legal'](config, ctx)
        if problem:
            return problem
    return None


_record_caches = {}


def records_for(manifest, family, config):
    cache = _record_caches.get(id(manifest))
    if not cache or cache['manifest'] is not manifest or cache['version'] != _registry_version:
        cache = {'manifest': manifest, 'version': _registry_version, 'map': {}}
        _record_caches[id(manifest)] = cache
    key = family['name'] + '::' + stringify(config)
    if key in cache['map']:
        return cache['map'][key]
    width = family['cores'](config)
    scratch = [0] * width
    by_op = {}
    entry = families_in(manifest).get(family['name'])
    for item in (entry['ops'] if entry else []):
        op, blk = item['op'], item['block']
        record = family['prepare'](op, config, {'manifest': manifest, 'block': blk})
        if not record:
            continue
        by_op[id(op)] = (op, record)
        nbytes = family['scratch'](record)
        for rank in range(width):
            v = nbytes[rank] if rank < len(nbytes) and nbytes[rank] is not None else 0
            scratch[rank] = max(scratch[rank], v)
    result = {'family': family, 'config': config, 'byOp': by_op, 'scratch': scratch}
    cache['map'][key] = result
    return result


def _span_ok(s, width, K):
    return (isinstance(s, dict) and is_safe_int(s.get('start')) and is_safe_int(s.get('end'))
            and s['start'] >= 0 and s['end'] <= K and s['end'] - s['start'] == width)


def check_spans(name, family, config, spans, homes, waves, K):
    width = family['cores'](config)
    if not isinstance(spans, list) or len(spans) != len(homes):
        got = (str(len(spans)) + ' 段') if isinstance(spans, list) else type(spans).__name__
        raise ValueError(f'内核族 {name} 的 spans() 须返回每序列一个区间（期望 {len(homes)} 段，实际 {got}）')
    for i, s in enumerate(spans):
        if not _span_ok(s, width, K):
            raise ValueError(f'内核族 {name} 的 spans() 第 {i} 段须为 [0, {K}) 内的整数区间且宽度须为 '
                             f'cores(config) = {width}，实际 {stringify(s)}')
    if family.get('spanPolicy') == 'shared':
        first = spans[0]
        for i in range(1, len(spans)):
            if spans[i]['start'] != first['start'] or spans[i]['end'] != first['end']:
                raise ValueError(f"内核族 {name} 声明了 spanPolicy: 'shared'，spans() 第 {i} 段 "
                                 f"{stringify(spans[i])} 与第 0 段 {stringify(first)} 不是同一段区间")
        return spans
    for w in range(waves):
        first = (w * len(homes)) // waves
        end = ((w + 1) * len(homes)) // waves
        for i in range(first, end):
            for j in range(i + 1, end):
                a, b = spans[i], spans[j]
                if a['start'] < b['end'] and b['start'] < a['end']:
                    raise ValueError(f"内核族 {name} 的 spans() 在第 {w} 波次的区间 [{a['start']}, {a['end']}) "
                                     f"与 [{b['start']}, {b['end']}) 重叠")
    return spans


def check_slices(name, family, rules, owned, pins):
    if rules is None:
        return
    if not isinstance(rules, dict):
        raise ValueError(f'内核族 {name} 的 slices() 须返回 张量 id → {{ scope, axis }} 的映射或 None')
    for id_, rule in rules.items():
        if not isinstance(rule, dict) or not isinstance(rule.get('scope'), str) or not isinstance(rule.get('axis'), str):
            raise ValueError(f'内核族 {name} 的 slices() 为权重 {id_} 给出的切分须为 {{ scope, axis }} 字符串')
        if rule['scope'] == 'kernel' and family.get('spanPolicy') != 'shared':
            raise ValueError(f"内核族 {name} 的 slices() 为权重 {id_} 使用了 kernel 切分，但该族未声明 spanPolicy: 'shared'")
        if id_ not in owned:
            raise ValueError(f'内核族 {name} 的 slices() 指定了该族未认领的权重 {id_}')
        prior = pins.get(id_)
        if not prior:
            pins[id_] = {'scope': rule['scope'], 'axis': rule['axis'], 'family': name}
        elif prior['scope'] != rule['scope'] or prior['axis'] != rule['axis']:
            raise ValueError(f"内核族 {prior['family']} 与 {name} 对权重 {id_} 的 slices() 切分不一致："
                             f"{prior['scope']}/{prior['axis']} 与 {rule['scope']}/{rule['axis']}")


def layout_kernels(manifest, kernels, homes, waves, K, ctx=None):
    """每序列一段连续核组，靠近其持久缓存的主核。返回 claims（id(op) → 认领）、ranges、
    physicalScratch 与 weightRules。"""
    ctx = ctx or {}
    claims, ranges, weight_rules = {}, {}, {}
    physical_scratch = [0.0] * K
    for name, config in (kernels or {}).items():
        family = _families.get(name)
        if not family:
            continue
        rec = records_for(manifest, family, config)
        by_op, scratch = rec['byOp'], rec['scratch']
        if not by_op:
            continue
        for key, (op, record) in by_op.items():
            claims[key] = {'family': family, 'config': config, 'record': record,
                           'active': family['activeCores'](record)}
        width = family['cores'](config)
        kctx = {'plan': ctx.get('plan'), 'K': K, 'homes': homes, 'slots': ctx.get('slots'), 'waves': waves}
        picked = family['spans'](config, kctx) if callable(family.get('spans')) else None
        if picked is not None:
            custom = check_spans(name, family, config, picked, homes, waves, K)
        elif family.get('spanPolicy') == 'shared':
            custom = [{'start': 0, 'end': width} for _ in homes]
        else:
            custom = None
        if callable(family.get('slices')):
            owned = set()
            for op, _ in by_op.values():
                for wid in op.get('weights') or []:
                    owned.add(wid)
            check_slices(name, family, family['slices'](config, dict(kctx)), owned, weight_rules)
            if family.get('spanPolicy') == 'shared':
                for rule in weight_rules.values():
                    if rule['family'] == name and rule['scope'] == 'kernel' and not rule.get('span'):
                        rule['span'] = custom[0]
        spans = []
        nh = len(homes)
        for w in range(waves):
            first = (w * nh) // waves
            end = ((w + 1) * nh) // waves
            free = 0
            for i in range(first, end):
                if custom is not None:
                    start = custom[i]['start']
                else:
                    last_start = K - width * (end - i)
                    start = max(free, min(homes[i]['start'], last_start))
                free = start + width
                spans.append({'start': start, 'end': free})
                for rank in range(len(scratch)):
                    if scratch[rank] > physical_scratch[start + rank]:
                        physical_scratch[start + rank] = scratch[rank]
        ranges[name] = spans
    return {'claims': claims, 'ranges': ranges, 'physicalScratch': physical_scratch, 'weightRules': weight_rules}
