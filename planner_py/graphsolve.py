"""放置、波次与内核配置的搜索（graphsolve.mjs 的移植）。

选项沿用 JS 版的键名：maxEvaluations、maxWaves、scheduleTrials、seedPlans、kernelScreen、
fixedKernels、kernelTuning、attentionTuning、kernelRefinements、kernelRefineEvaluations。
"""
import functools
import math

from ._js import is_safe_int, is_finite, stringify
from . import graphcost
from .graphcost import evaluate_graph, tensor_domains
from .kernels import families_in, resolve_plan_kernels


def _positive_integer(value, label):
    if not is_safe_int(value) or value < 1:
        raise ValueError(f'{label} must be a positive integer')


def _js_truthy(x):
    if x is None or x is False:
        return False
    if isinstance(x, (int, float)):
        return x == x and x != 0
    return bool(x)


def _js_or(*xs):
    for x in xs[:-1]:
        if _js_truthy(x):
            return x
    return xs[-1]


def _cmp_sort(items, cmp):
    return sorted(items, key=functools.cmp_to_key(lambda a, b: _sign(cmp(a, b))))


def _sign(v):
    if v != v:  # NaN：Array.prototype.sort 视为相等
        return 0
    return -1 if v < 0 else 1 if v > 0 else 0


def _merge(base, **extra):
    out = dict(base)
    out.update(extra)
    return out


def group_choices(K, ctx, fixed):
    if fixed is not None:
        if (not isinstance(fixed, list) or len(fixed) != len(ctx)
                or any(not is_safe_int(k) or k < 1 for k in fixed) or sum(fixed) != K):
            raise ValueError('groups must allocate every core once, with a positive integer per sequence')
        return [{'groupMode': 'fixed', 'groups': list(fixed)}]
    S = len(ctx)
    if S > K:
        return []
    groups = [K // S + (1 if i < K % S else 0) for i in range(S)]
    return [{'groupMode': 'equal', 'groups': groups}]


def slot_groups(widths, S):
    """每个专家槽至少分一条序列，再在槽内独立分核，避免序列跨槽边界。"""
    if not widths or len(widths) > S or S > sum(widths):
        return None
    per_slot = [1] * len(widths)
    for _ in range(len(widths), S):
        nxt = -1
        for i in range(len(widths)):
            if per_slot[i] < widths[i] and (nxt < 0 or widths[i] / per_slot[i] > widths[nxt] / per_slot[nxt]):
                nxt = i
        per_slot[nxt] += 1
    out = []
    for i, k in enumerate(widths):
        for j in range(per_slot[i]):
            out.append(k // per_slot[i] + (1 if j < k % per_slot[i] else 0))
    return out


def structural_plans(cfg, manifest, scenario, max_waves, attach_kernels=None):
    layouts = group_choices(cfg['K'], scenario['ctx'], scenario.get('groups'))
    sync_modes = [{'sync': 'strict', 'W': 1}]
    if graphcost.graph_capabilities.get('relaxedSync') is not False:
        for W in range(1, max_waves + 1):
            sync_modes.append({'sync': 'relaxed', 'W': W})
    plans = []
    for slot_mode in ('equal', 'proportional'):
        aligned = None if scenario.get('groups') is not None else slot_groups(
            graphcost.expert_slot_widths(cfg, manifest, slot_mode), len(scenario['ctx']))
        assignments = list(layouts)
        if aligned and all(any(k != l['groups'][i] for i, k in enumerate(aligned)) for l in assignments):
            assignments.append({'groupMode': 'expert-aligned', 'groups': aligned})
        for timing in sync_modes:
            candidates = list(assignments)
            if scenario.get('groups') is None and timing['W'] > 1:
                n = math.ceil(len(scenario['ctx']) / timing['W'])
                if n <= cfg['K']:
                    candidates.append({'groupMode': 'wave-shared',
                                       'groups': [cfg['K'] // n + (1 if i < cfg['K'] % n else 0) for i in range(n)]})
            for layout in candidates:
                plan = {'ctx': scenario['ctx']}
                plan.update(layout)
                plan.update(timing)
                plan.update({'slotMode': slot_mode, 'mtp': False, 'placements': {}})
                if attach_kernels:
                    kernels = attach_kernels(plan)
                    if kernels:
                        plan['kernels'] = kernels
                plans.append(plan)
    return plans


def seed_kernels(cfg, manifest):
    """各族调优空间的种子配置：调参对照与 tiled 初筛都用它。"""
    families = families_in(manifest)

    def attach(plan):
        kernels = {}
        for entry in families.values():
            family = entry['family']
            config = family['seeds'](plan, {'K': cfg['K'], 'cfg': cfg, 'manifest': manifest, 'plan': plan})
            if config is not None:
                kernels[family['name']] = config
        return kernels
    return attach


def _same_choice(a, b):
    return a['scope'] == b['scope'] and a['axis'] == b['axis']


def _set_choice(placements, domain, choice):
    if _same_choice(choice, domain['choices'][0]):
        placements.pop(domain['id'], None)
    else:
        placements[domain['id']] = choice


def performance_order(a, b):
    if a['feasible'] != b['feasible']:
        return -1 if a['feasible'] else 1
    if not a['feasible'] and a['excess'] != b['excess']:
        return -1 if a['excess'] < b['excess'] else 1
    if a['tpot'] != b['tpot']:
        return -1 if a['tpot'] < b['tpot'] else 1
    return a['overrides'] - b['overrides']


def coupled_seeds(domains):
    """联合种子让相互作用的矩阵在坐标下降前一起变化。"""
    seeds = []
    scopes = list(dict.fromkeys(c['scope'] for d in domains for c in d['choices']))
    axes = list(dict.fromkeys(c['axis'] for d in domains for c in d['choices']))
    for key in ('scope', 'axis'):
        for value in (scopes if key == 'scope' else axes):
            placements = {}
            for d in domains:
                baseline = d['choices'][0]
                if baseline[key] == value:
                    continue
                other = 'axis' if key == 'scope' else 'scope'
                trial = next((c for c in d['choices'] if c[key] == value and c[other] == baseline[other]), None)
                if trial:
                    _set_choice(placements, d, trial)
            if len(placements) > 1:
                seeds.append(placements)
    return seeds


def family_moves(domains, base):
    """按张量轮转，使有限前缀先在多个权重上试第一个备选。"""
    alternatives = [[c for c in d['choices'] if not _same_choice(c, base.get(d['id']) or d['choices'][0])]
                    for d in domains]
    rounds = max([len(a) for a in alternatives] + [0])
    for i in range(rounds):
        for j, d in enumerate(domains):
            if i >= len(alternatives[j]):
                continue
            yield {'domain': d, 'choice': alternatives[j][i]}


def layer_moves(manifest, domains, base):
    """先交错不同的层变体，再回到等价层；每层先试最大的权重。"""
    by_id = {d['id']: d for d in domains}
    types = {}
    for layer in manifest['layers']:
        tensors = sorted([t for t in layer['tensors'] if t['id'] in by_id], key=lambda t: -t['bytes'])
        kind = stringify([layer.get('mode'), [t['id'] for t in tensors]])
        types.setdefault(kind, []).append({'layer': layer, 'tensors': tensors})
    variants = list(types.values())
    largest_class = max([len(xs) for xs in variants] + [0])
    for copy in range(largest_class):
        selected = [xs[copy] for xs in variants if copy < len(xs)]
        coordinates = []
        for item in selected:
            coords = []
            for t in item['tensors']:
                d = by_id[t['id']]
                qualified = 'L' + str(item['layer']['id']) + '/' + d['id']
                inherited = base.get(d['id']) or d['choices'][0]
                effective = base.get(qualified) or inherited
                coords.append({'qualified': qualified, 'inherited': inherited,
                               'choices': [c for c in d['choices'] if not _same_choice(c, effective)]})
            coordinates.append(coords)
        max_count = max([len(cs) for cs in coordinates] + [0])
        for rank in range(max_count):
            for coords in coordinates:
                if rank >= len(coords):
                    continue
                coord = coords[rank]
                for c in coord['choices']:
                    yield {'qualified': coord['qualified'], 'inherited': coord['inherited'], 'choice': c}


def placement_entries(placements):
    return [[id_, placements[id_]['scope'], placements[id_]['axis']] for id_ in sorted(placements)]


def kernel_entries(plan):
    kernels = resolve_plan_kernels(plan)['kernels']
    if kernels is None:
        return None
    names = sorted(kernels)
    return [[name, kernels[name]] for name in names] if names else None


def key_of(plan):
    return stringify([plan.get('groups'), plan.get('slotMode'), plan.get('sync'), plan.get('W'),
                      placement_entries(plan['placements']), kernel_entries(plan)])


def solve_independent(cfg, manifest, scenario, options, incumbent_plan=None):
    """独立放置搜索，作为每个批量的现任解与参照。"""
    ctx = (scenario or {}).get('ctx')
    if not isinstance(ctx, list) or not ctx or any(not is_safe_int(n) or n < 1 for n in ctx):
        raise ValueError('ctx must be a nonempty list of positive integer context lengths')
    _positive_integer(cfg['K'], 'K')
    _positive_integer(cfg['N'], 'N')
    max_evaluations = options.get('maxEvaluations')
    max_evaluations = 1024 if max_evaluations is None else max_evaluations
    wave_limit = options.get('maxWaves')
    wave_limit = 4 if wave_limit is None else wave_limit
    _positive_integer(max_evaluations, 'maxEvaluations')
    _positive_integer(wave_limit, 'maxWaves')
    max_waves = min(wave_limit, len(ctx)) if graphcost.graph_capabilities.get('multiwave') else 1
    kernel_screen = ('fixed' if options.get('fixedKernels') else
                     'tiled' if options.get('kernelScreen') == 'tiled' else 'aggregate')
    if kernel_screen == 'fixed':
        fixed = options['fixedKernels']
        attach_kernels = lambda plan: fixed  # noqa: E731
    elif kernel_screen == 'tiled':
        attach_kernels = seed_kernels(cfg, manifest)
    else:
        attach_kernels = None
    domains = tensor_domains(manifest)
    movable = [d for d in domains if len(d['choices']) > 1]
    reasons = {}
    visited = {}
    search = {
        'method': 'deterministic coordinate search with joint seeds',
        'evaluations': 0, 'feasibleCandidates': 0, 'maxEvaluations': max_evaluations, 'hitBudget': False,
        'structuralCandidates': 0, 'placementFamilies': len(domains), 'movableFamilies': len(movable),
        'layerTrials': 0,
        'allowedWaves': list(range(1, max_waves + 1)), 'allowMtp': False, 'kernelScreen': kernel_screen,
        'notes': ['目标为可行候选中的最低估算 TPOT。相同代价优先保留默认放置。',
                  '使用清单的原生精度；每步解码一个位置。'],
    }
    if math.ceil(len(ctx) / max_waves) > cfg['K'] or any(n != manifest['context'] for n in ctx):
        reason = ('波次上限不足以给同一波的每条序列分配独立核组。' if math.ceil(len(ctx) / max_waves) > cfg['K']
                  else '此清单按给定上下文实例化，每条序列的上下文须与清单一致。')
        return {'best': None, 'baseline': None, 'closestInfeasible': None, 'feasible': False,
                'reasons': [reason], 'search': search}

    structures = structural_plans(cfg, manifest, scenario, max_waves, attach_kernels)
    search['structuralCandidates'] = len(structures)
    search['groupCounts'] = list(dict.fromkeys(len(p['groups']) for p in structures))
    search['allowedWaves'] = list(dict.fromkeys(p['W'] for p in structures))
    state = {'leader': None}

    def evaluate(plan):
        key = key_of(plan)
        if key in visited:
            return visited[key]
        if len(visited) >= max_evaluations:
            search['hitBudget'] = True
            return None
        r = evaluate_graph(cfg, manifest, plan, detail=False)
        if r['feasible'] and (not is_finite(r['tpot']) or r['tpot'] <= 0):
            raise RuntimeError('invalid feasible TPOT')
        tpot = r['tpot'] if r['tpot'] is not None else math.inf
        cap = r.get('capacity') or {}
        excess = cap.get('excessBytes')
        row = {'plan': plan, 'feasible': r['feasible'], 'tpot': tpot,
               'excess': excess if excess is not None else math.inf, 'overrides': len(plan['placements'])}
        visited[key] = row
        if r['feasible']:
            search['feasibleCandidates'] += 1
        else:
            for message in r['reasons']:
                reasons[message] = reasons.get(message, 0) + 1
        if not state['leader'] or performance_order(row, state['leader']) < 0:
            state['leader'] = row
        return row

    baseline_plan = structures[0]
    if incumbent_plan:
        incumbent = {k: v for k, v in incumbent_plan.items() if k != 'schedule'}
        baseline_plan = incumbent
        evaluate(incumbent)
    else:
        for plan in structures:
            if not evaluate(plan):
                break
        seed_plan = state['leader']['plan']
        for placements in coupled_seeds(movable):
            if not evaluate(_merge(seed_plan, placements=placements)):
                break

    layer_budget = ((max_evaluations - len(visited)) // 8
                    if len(manifest['layers']) > 1 and movable else 0)
    family_limit = max_evaluations - layer_budget
    while movable and len(visited) < family_limit:
        start = state['leader']
        reserve = min(len(structures) - 1, (family_limit - len(visited)) // 4)
        for move in family_moves(movable, start['plan']['placements']):
            if len(visited) >= family_limit - reserve:
                search['hitBudget'] = True
                break
            placements = dict(state['leader']['plan']['placements'])
            _set_choice(placements, move['domain'], move['choice'])
            evaluate(_merge(state['leader']['plan'], placements=placements))
        if state['leader'] is start:
            break
        placements = state['leader']['plan']['placements']
        for plan in structures:
            if len(visited) >= family_limit or not evaluate(_merge(plan, placements=placements)):
                break
    if layer_budget > 0 and len(visited) < max_evaluations:
        start = state['leader']
        for move in layer_moves(manifest, movable, start['plan']['placements']):
            previous = len(visited)
            placements = dict(state['leader']['plan']['placements'])
            if _same_choice(move['choice'], move['inherited']):
                placements.pop(move['qualified'], None)
            else:
                placements[move['qualified']] = move['choice']
            if not evaluate(_merge(state['leader']['plan'], placements=placements)):
                break
            search['layerTrials'] += len(visited) - previous
    search['evaluations'] = len(visited)
    if len(visited) == max_evaluations:
        search['hitBudget'] = True

    def detail(plan):
        out = evaluate_graph(cfg, manifest, plan, detail=True)
        out['plan'] = plan
        return out

    leader = state['leader']
    baseline = detail(baseline_plan)
    selected = baseline if key_of(leader['plan']) == key_of(baseline_plan) else detail(leader['plan'])
    ok = selected['feasible']
    return {
        'best': selected if ok else None,
        'baseline': baseline, 'closestInfeasible': None if ok else selected, 'feasible': ok,
        'reasons': [] if ok else sorted(reasons, key=lambda m: -reasons[m]),
        'search': search,
    }


def stage_metrics(result, donor_s, evaluations):
    cap = (result or {}).get('capacity') or {}
    return {
        'feasible': bool(result and result.get('feasible')), 'plan': (result or {}).get('plan'),
        'tpot': (result or {}).get('tpot'), 'peakCoreBytes': cap.get('peakCoreBytes'),
        'indexSpill': cap.get('indexSpill'), 'donorS': donor_s, 'evaluations': evaluations,
    }


def refine_batch(cfg, manifest, scenario, cold, donors, schedule_trials):
    batch_size = len(scenario['ctx'])
    transferred = cold['best']
    donor_s, evaluations, feasible_candidates = None, 0, 0
    if any(d['sourceBatchSize'] != batch_size for d in donors) and cold['search']['structuralCandidates'] > 0:
        structures = structural_plans(cfg, manifest, scenario, cold['search']['allowedWaves'][-1],
                                      seed_kernels(cfg, manifest) if cold['search']['kernelScreen'] == 'tiled' else None)
        seen_placements = set()
        for donor in donors:
            if donor['sourceBatchSize'] == batch_size:
                continue
            placements = donor['plan']['placements']
            key = donor['placementKey']
            if key in seen_placements:
                continue
            seen_placements.add(key)
            for structure in structures:
                plan = _merge(structure, placements=placements)
                r = evaluate_graph(cfg, manifest, plan)
                evaluations += 1
                if not r['feasible']:
                    continue
                feasible_candidates += 1
                if (not transferred or r['tpot'] < transferred['tpot'] or
                        (r['tpot'] == transferred['tpot'] and
                         r['capacity']['peakCoreBytes'] < transferred['capacity']['peakCoreBytes'])):
                    transferred = r
                    donor_s = donor['sourceBatchSize']
    best = transferred
    if transferred and schedule_trials > 0:
        best = evaluate_graph(cfg, manifest, _merge(transferred['plan'],
                                                    schedule={'policy': 'search', 'trials': schedule_trials}),
                              detail=True)
        if not best['feasible'] or best['tpot'] > transferred['tpot'] + 1e-9:
            raise RuntimeError('schedule refinement lost the feasible input schedule')
    elif transferred and transferred is not cold['best']:
        best = evaluate_graph(cfg, manifest, transferred['plan'], detail=True)
    tr = stage_metrics(transferred, donor_s, evaluations)
    tr['feasibleCandidates'] = feasible_candidates
    stages = {
        'independent': stage_metrics(cold['best'], None, cold['search']['evaluations']),
        'transferred': tr,
        'scheduled': stage_metrics(best, donor_s, ((best or {}).get('scheduling') or {}).get('trials', 0)),
    }
    out = dict(cold)
    out.update({'best': best, 'feasible': bool(best), 'reasons': [] if best else cold['reasons'],
                'closestInfeasible': None if best else cold['closestInfeasible'], 'stages': stages})
    return out


def kernel_order(a, b, families=None):
    """按整步预测排序，再看峰值内存与内核占用。"""
    if a['feasible'] != b['feasible']:
        return -1 if a['feasible'] else 1
    if not a['feasible']:
        return a['capacity']['excessBytes'] - b['capacity']['excessBytes']

    def order(r):
        total = 0
        for name, config in (r['plan'].get('kernels') or {}).items():
            entry = families.get(name) if families else None
            family = entry['family'] if entry else None
            if family and config is not None:
                total += family['order'](config)
        return total
    return _js_or(a['tpot'] - b['tpot'], a['capacity']['peakCoreBytes'] - b['capacity']['peakCoreBytes'],
                  order(a) - order(b))


def tune_kernels(cfg, manifest, scenario, result, schedule_trials, options=None):
    """A 轮：固定各结构的放置、枚举已注册的调优空间；B 轮：按获胜配置重新下探放置。"""
    options = options or {}
    families = families_in(manifest)
    if not result['best'] or not families:
        return result
    legacy = result['best']['plan']
    ctx = {'K': cfg['K'], 'cfg': cfg, 'manifest': manifest}
    quick_trials = min(3, schedule_trials)
    candidates, grids, grid_keys = {}, [], set()
    counters = {'graphEvaluations': 0, 'priorityTrials': 0}

    def seeds_for(plan):
        kernels = {}
        for entry in families.values():
            family = entry['family']
            config = family['seeds'](plan, _merge(ctx, plan=plan))
            if config is not None:
                kernels[family['name']] = config
        return kernels

    def legal_configs(family, plan, method='grid'):
        context = _merge(ctx, plan=plan, ops=families[family['name']]['ops'])
        return [config for config in family[method](plan, context)
                if not family['legal'](config, context) and family['fit'](plan, config, context)]

    def clip(kernels, plan):
        out = seeds_for(plan)
        for entry in families.values():
            family = entry['family']
            config = (kernels or {}).get(family['name'])
            if config is not None and not family['legal'](config, _merge(ctx, plan=plan)) and \
                    family['fit'](plan, config, _merge(ctx, plan=plan)):
                out[family['name']] = config
        return out

    def rank_order(a, b):
        return kernel_order(a, b, families)

    def price(plan, schedule, detail=False):
        request = dict(plan)
        if schedule:
            request['schedule'] = schedule
        else:
            request.pop('schedule', None)
        r = evaluate_graph(cfg, manifest, request, detail=detail)
        counters['graphEvaluations'] += 1
        counters['priorityTrials'] += (r.get('scheduling') or {}).get('trials', 0)
        return r

    def assess(layout, kernels):
        plan = _merge(layout, kernels=kernels)
        id_ = key_of(plan)
        if id_ in candidates:
            return candidates[id_]
        short_search = {'policy': 'search', 'trials': quick_trials} if quick_trials else None
        best = price(plan, short_search)
        ls = legacy.get('schedule') or {}
        if best['feasible'] and ls.get('policy') == 'priority' and ls.get('trial', 0) > quick_trials:
            replay = price(plan, legacy['schedule'])
            if rank_order(replay, best) < 0:
                best = replay
        candidate = {'best': best, 'refined': False}
        candidates[id_] = candidate
        return candidate

    def grid(layout):
        key = key_of(layout)
        if key in grid_keys:
            return
        grid_keys.add(key)
        seen, refinements = {}, {}
        state = {'incumbent': assess(layout, clip(layout.get('kernels'), layout))}
        for entry in families.values():
            family = entry['family']

            def sweep(configs, family=family):
                base = state['incumbent']['best']['plan'].get('kernels')
                for config in configs:
                    kern = dict(base or {})
                    kern[family['name']] = config
                    candidate = assess(layout, kern)
                    if rank_order(candidate['best'], state['incumbent']['best']) < 0:
                        state['incumbent'] = candidate
                return len(configs)
            seen[family['name']] = sweep(legal_configs(family, layout))
            if family.get('refinements') and options.get('kernelRefinements') is not False:
                refinements[family['name']] = sweep(
                    legal_configs(family, state['incumbent']['best']['plan'], 'refinements'))
        grids.append({'W': layout['W'], 'slotMode': layout['slotMode'], 'groupWidths': layout['groups'],
                      'families': seen, 'refinements': refinements})

    def ranked():
        return _cmp_sort(list(candidates.values()), lambda a, b: rank_order(a['best'], b['best']))

    def leaders_by_wave():
        leaders = {}
        for candidate in ranked():
            waves = candidate['best']['plan']['W']
            if waves not in leaders:
                leaders[waves] = candidate
        return list(leaders.values())

    def refine(candidate):
        if candidate['refined']:
            return
        candidate['refined'] = True
        if candidate['best']['feasible'] and schedule_trials > quick_trials:
            r = price(candidate['best']['plan'], {'policy': 'search', 'trials': schedule_trials})
            if rank_order(r, candidate['best']) < 0:
                candidate['best'] = r

    reference = assess(legacy, seeds_for(legacy))
    refine(reference)
    grid(legacy)
    first = ranked()[0]['best']
    layouts = {}
    for stage in (result['stages']['scheduled'], result['stages']['independent']):
        if stage['feasible']:
            layouts[stringify(placement_entries(stage['plan']['placements']))] = stage['plan']['placements']
    structures = structural_plans(cfg, manifest, scenario, result['search']['allowedWaves'][-1])

    def probes(plan):
        for entry in families.values():
            family = entry['family']
            configs = legal_configs(family, plan)
            if not configs:
                continue
            picks = list(dict.fromkeys([0, (len(configs) - 1) // 2, len(configs) - 1]))
            base = seeds_for(plan)
            for i in picks:
                assess(plan, _merge(base, **{family['name']: configs[i]}))

    for placements in layouts.values():
        for structure in structures:
            plan = _merge(structure, placements=placements)
            assess(plan, clip(first['plan'].get('kernels'), plan))
            assess(plan, seeds_for(plan))
            probes(plan)
    for candidate in leaders_by_wave():
        grid(candidate['best']['plan'])

    baseline_plan = _merge(result['baseline']['plan'], kernels=seeds_for(result['baseline']['plan']))
    baseline = price(baseline_plan, None, True)
    assess(baseline_plan, baseline_plan['kernels'])
    finalists = [c for c in ranked() if c['best']['feasible']][:3]
    unique = []
    for c in finalists + leaders_by_wave():
        if not any(c is u for u in unique):
            unique.append(c)
    for candidate in unique:
        refine(candidate)
    winner = ranked()[0]['best']
    round_a = price(winner['plan'], winner['plan'].get('schedule'), True)

    refine_budget = options.get('kernelRefineEvaluations')
    if refine_budget is None:
        me = options.get('maxEvaluations')
        refine_budget = max(8, min(96, (1024 if me is None else me) // 8))
    recheck = None
    overall = round_a if round_a['feasible'] else None
    if overall and refine_budget > 0:
        recheck = solve_independent(cfg, manifest, scenario, {
            'maxEvaluations': refine_budget, 'maxWaves': result['search']['allowedWaves'][-1],
            'fixedKernels': winner['plan']['kernels'],
        }, winner['plan'])
        counters['graphEvaluations'] += recheck['search']['evaluations']
        if recheck['best'] and rank_order(recheck['best'], overall) < 0:
            assess(recheck['best']['plan'], recheck['best']['plan'].get('kernels'))
            grid(recheck['best']['plan'])
            again = ranked()[0]['best']
            final = price(again['plan'], again['plan'].get('schedule'), True)
            if final['feasible'] and rank_order(final, overall) < 0:
                overall = final

    best_by_waves = []
    for c in leaders_by_wave():
        if not c['best']['feasible']:
            continue
        r = c['best']
        best_by_waves.append({'W': r['plan']['W'], 'groupCount': len(r['plan']['groups']),
                              'kernels': r['plan'].get('kernels'), 'tpot': r['tpot'],
                              'peakCoreBytes': r['capacity']['peakCoreBytes']})
    best_by_waves.sort(key=lambda x: x['W'])
    stats = {
        'families': list(families.keys()),
        'screen': result['search'].get('kernelScreen') or 'aggregate',
        'grids': grids,
        'candidates': len(candidates),
        'feasibleCandidates': sum(1 for c in candidates.values() if c['best']['feasible']),
        'graphEvaluations': counters['graphEvaluations'], 'priorityTrials': counters['priorityTrials'],
        'quickTrials': quick_trials, 'fullScheduleBudget': schedule_trials,
        'refinedCandidates': sum(1 for c in candidates.values() if c['refined'] and c['best']['feasible']),
        'placementRecheck': {
            'budget': refine_budget, 'evaluations': recheck['search']['evaluations'] if recheck else 0,
            'improved': overall is not round_a, 'tpot': overall['tpot'] if overall else None,
        },
        'bestByWaves': best_by_waves,
    }
    stages = dict(result['stages'])
    stages.update({
        'kernelReference': stage_metrics(reference['best'], None, 1),
        'kernelTuned': stage_metrics(round_a, None, len(candidates)),
        'kernelRefined': stage_metrics(overall, None, recheck['search']['evaluations'] if recheck else 0),
    })
    out = dict(result)
    search = dict(result['search'])
    search['kernels'] = stats
    out.update({'best': overall, 'baseline': baseline, 'feasible': bool(overall),
                'reasons': [] if overall else round_a['reasons'], 'closestInfeasible': None if overall else round_a,
                'stages': stages, 'search': search})
    return out


def solve_graph_batches(cfg, manifest, scenarios, options=None):
    """独立求解所有批量，交换可行的张量放置，再优化发射顺序。结果按输入顺序返回。"""
    options = options or {}
    schedule_trials = options.get('scheduleTrials')
    schedule_trials = 200 if schedule_trials is None else schedule_trials
    if not is_safe_int(schedule_trials) or schedule_trials < 0:
        raise ValueError('scheduleTrials must be a nonnegative integer')
    donors = list(options.get('seedPlans') or [])
    for donor in donors:
        _positive_integer(donor.get('sourceBatchSize'), 'sourceBatchSize')
        pl = (donor.get('plan') or {}).get('placements')
        if not isinstance(pl, dict) or any(not isinstance(c, dict) or not isinstance(c.get('scope'), str)
                                           or not isinstance(c.get('axis'), str) for c in pl.values()):
            raise TypeError('seed plan requires tensor placements with scope and axis')
    independent = [solve_independent(cfg, manifest, s, options) for s in scenarios]
    for i, r in enumerate(independent):
        if r['best']:
            donors.append({'sourceBatchSize': len(scenarios[i]['ctx']), 'plan': r['best']['plan']})
    # JS 用 localeCompare 打破同批量的平局；放置键只含 ASCII，这里用码位序。
    ordered = sorted([_merge(d, placementKey=stringify(placement_entries(d['plan']['placements']))) for d in donors],
                     key=lambda d: (d['sourceBatchSize'], d['placementKey']))
    out = []
    for i, scenario in enumerate(scenarios):
        result = refine_batch(cfg, manifest, scenario, independent[i], ordered, schedule_trials)
        if options.get('kernelTuning') is False or options.get('attentionTuning') is False:
            out.append(result)
        else:
            out.append(tune_kernels(cfg, manifest, scenario, result, schedule_trials, options))
    return out


def solve_graph(cfg, manifest, scenario, options=None):
    """单个批量也可通过 seedPlans: [{sourceBatchSize, plan}] 复用布局。"""
    return solve_graph_batches(cfg, manifest, [scenario], options)[0]


def compare_tensor_scopes(cfg, manifest, plan, left_id, right_id, block_name=None):
    """对两个权重的每一对合法核池重新估价；切轴与其余决策保持不变。"""
    if left_id == right_id:
        raise ValueError('scope comparison requires two different weights')
    blocks = {'input': manifest['input']}
    for l in manifest['layers']:
        blocks['L' + str(l['id'])] = l
    blocks['output'] = manifest['output']
    if block_name and block_name not in blocks:
        raise ValueError('unknown block ' + block_name)
    choices = tensor_domains(manifest)
    placements_in = plan.get('placements') or {}
    pair = []
    for id_ in (left_id, right_id):
        domain = next((d for d in choices if d['id'] == id_ or (block_name and d['id'] == block_name + '/' + id_)), None)
        if not domain or (block_name and not any(t['id'] == id_ for t in blocks[block_name]['tensors'])):
            raise ValueError('unknown or non-independent weight ' + id_)
        key = block_name + '/' + id_ if block_name else id_
        current = placements_in.get(key) or placements_in.get(id_) or domain['choices'][0]
        if block_name:
            scopes = [current['scope']]
        else:
            scopes = [((placements_in.get(name + '/' + id_) or {}).get('scope') or current['scope'])
                      for name, blk in blocks.items() if any(t['id'] == id_ for t in blk['tensors'])]
        pair.append({'key': key, 'axis': current['axis'], 'scopes': scopes,
                     'choices': [c for c in domain['choices'] if c['axis'] == current['axis']]})
    rows = []
    for left in pair[0]['choices']:
        for right in pair[1]['choices']:
            relation = ('same-domain' if left['scope'] == right['scope'] else
                        'overlap' if left['scope'] == 'all' or right['scope'] == 'all' else 'disjoint')
            selected = (all(s == left['scope'] for s in pair[0]['scopes']) and
                        all(s == right['scope'] for s in pair[1]['scopes']))
            placements = dict(placements_in)
            placements[pair[0]['key']] = left
            placements[pair[1]['key']] = right
            if not block_name:
                for k in list(placements.keys()):
                    for i, id_ in enumerate((left_id, right_id)):
                        if k.endswith('/' + id_):
                            placements[k] = _merge(placements[k], scope=[left, right][i]['scope'])
            r = evaluate_graph(cfg, manifest, _merge(plan, placements=placements), detail=False)
            rows.append({'leftScope': left['scope'], 'rightScope': right['scope'],
                         'relation': relation, 'selected': selected, 'feasible': r['feasible'], 'reasons': r['reasons'],
                         'tpot': r['tpot'] if r['feasible'] else None,
                         'excessBytes': (r.get('capacity') or {}).get('excessBytes')})
    return {'block': block_name or 'all', 'leftId': left_id, 'rightId': right_id,
            'leftAxis': pair[0]['axis'], 'rightAxis': pair[1]['axis'], 'rows': rows}
