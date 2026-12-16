"""逐张量解码规划的报告与方案导出（graphreport.mjs 的移植）。

差异：JS 版报告里“旧汇总模型严格同步”一列来自论文汇总层（model.mjs），该层尚未移植，
这里显示为“—”，方案 JSON 中的 paperStrictSingleToken 为 null。
"""
import json
import os
import sys

from ._js import to_fixed, to_json, is_finite, stringify
from .params import default_config, HOSTS, uniform_ctx
from .manifest import build_manifest
from .graphsolve import compare_tensor_scopes, solve_graph_batches


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(str(h) for h in headers) + ' |',
                      '|' + '|'.join('---' for _ in headers) + '|'] +
                     ['| ' + ' | '.join(str(c) for c in row) + ' |' for row in rows])


def fmt(x, digits=1):
    return to_fixed(x, digits) if is_finite(x) else '—'


def signed(x, digits=3):
    return ('+' if x > 0 else '') + fmt(x, digits)


def timing(r):
    return fmt(r['tpot']) if r and r.get('feasible') else '不可行'


def write_json(file, value):
    with open(file, 'w', encoding='utf-8') as fh:
        fh.write(to_json(value, indent=1) + '\n')


COST_ASSUMPTIONS = [
    '节点内的张量切片由持核计算。每个路由专家的期望负载按均匀路由估计。宿主 Engram 按节点分片，并按均匀访问计远端流量。',
    '各数据类型暂用机器的 FP8 标称算力估时。对算术、收发、权重读取与跨层存取分别计费，单算子允许带宽与计算重叠。随机访问、实际内核启动和链路争用有待硬件标定。',
    '保留原有每核工作空间。可调 attention 的 KV 块、分数和归约状态使用单独计费的工作区，在同一个核上跨层、跨波复用。实际部署若能复用原有预留，新增占用可能更低。',
]


def describe_run(cfg, manifest, ctx, result):
    q = compare_tensor_scopes(cfg, manifest, result['best']['plan'], 'wq_a', 'wq_b', 'L20') if result['best'] else None
    # 论文汇总层尚未移植到 Python；这一列留空。
    return {'S': len(ctx), 'result': result, 'qComparison': q, 'paper': None}


def row_for(run):
    best, baseline, search = run['result']['best'], run['result']['baseline'], run['result']['search']
    change = (fmt(100 * (best['tpot'] / baseline['tpot'] - 1)) + '%'
              if baseline and baseline.get('feasible') and best else '—')
    return [run['S'], timing(run['paper']) if run['paper'] else '—', timing(baseline), timing(best), change,
            fmt(best['throughput'] if best else None, 0),
            str(search['feasibleCandidates']) + ' / ' + str(search['evaluations'])]


def stage_rows(run):
    S, stages = run['S'], run['result']['stages']
    base = stages['independent']
    rows = []
    for name, stage in (('本批独立搜索', base), ('比较跨批量布局', stages['transferred']), ('优化排程', stages['scheduled'])):
        ok = stage['feasible']
        delta = fmt(stage['tpot'] - base['tpot'], 3) if base['feasible'] and ok else '—'
        rows.append([S, name, (stage['donorS'] if stage['donorS'] is not None else S) if ok else '—',
                     fmt(stage['tpot'], 3) if ok else '不可行', delta,
                     fmt(stage['peakCoreBytes'] / 1e6, 3) if ok else '—',
                     fmt(stage['indexSpill'] / 1e6, 3) if ok else '—', stage['evaluations']])
    return rows


def attention_comparison(runs):
    rows = []
    for run in runs:
        S, st = run['S'], run['result']['stages']
        scheduled = st['scheduled']
        for name, stage in (('聚合 attention', scheduled), ('内核种子配置', st.get('kernelReference')),
                            ('同内核调参', st.get('kernelTuned')), ('放置回降', st.get('kernelRefined'))):
            if not stage:
                continue
            ok = stage.get('feasible')
            kernel = ((stage.get('plan') or {}).get('kernels') or {}).get('sparse_attention') or {}
            rows.append([S, name, kernel.get('cores', '—'), kernel.get('blockRows', '—'),
                         (stage.get('plan') or {}).get('W', '—'),
                         fmt(stage['tpot'], 3) if ok else '不可行', fmt(stage['peakCoreBytes'] / 1e6, 3) if ok else '—',
                         signed(stage['tpot'] - scheduled['tpot']) if ok and scheduled['feasible'] else '—',
                         signed((stage['peakCoreBytes'] - scheduled['peakCoreBytes']) / 1e6)
                         if ok and scheduled['feasible'] else '—'])
    return table(['每节点序列', '方案', 'attention 核数/序列', '行/块', '波次', '步长 μs', '峰值 MB/核',
                  '比聚合 attention Δμs', '比聚合 attention ΔMB/核'], rows)


def serialize_plan(cfg, manifest, run):
    """同一分片可在多层重复出现：只存一次精确整数分配并按下标引用。"""
    layouts, layout_index = [], {}

    def encode(result):
        if not result:
            return None
        metrics = {k: v for k, v in result.items() if k != 'placements'}
        placements = []
        for p in result.get('placements') or []:
            tensor = {k: v for k, v in p.items() if k != 'shards'}
            key = stringify(p['shards'])
            if key not in layout_index:
                layout_index[key] = len(layouts)
                layouts.append(p['shards'])
            tensor['shardLayout'] = layout_index[key]
            placements.append(tensor)
        metrics['placements'] = placements
        return metrics

    res = run['result']
    machine_fields = ['N', 'K', 'regions', 'coresPerRegion', 'coreMem', 'reserveMem', 'memRate', 'flops',
                      'nocRate', 'sioLatency', 'uplink', 'shared', 'cold', 'fix', 'jitterPts', 'waitModel', 'busyScope']
    machine = {k: cfg.get(k) for k in machine_fields}
    return {
        'schemaVersion': 4, 'source': manifest['source'], 'context': manifest['context'], 'sequences': run['S'],
        'units': {'time': 'us', 'storage': 'bytes', 'throughput': 'tokens/s/node'},
        'machine': machine, 'paperStrictSingleToken': run['paper'], 'search': res['search'],
        'reasons': res['reasons'], 'stages': res['stages'], 'qComparison': run['qComparison'],
        'baseline': encode(res['baseline']), 'best': encode(res['best']),
        'closestInfeasible': encode(res['closestInfeasible']),
        'shardLayouts': layouts, 'limits': list(manifest['limits']) + COST_ASSUMPTIONS,
    }


AXIS_NAMES = {'input': '输入维', 'output': '输出维', 'none': '整份'}
SCOPE_NAMES = {'all': '全部核', 'shared': '共享槽', 'routed': '路由槽'}


def placement_table(m, best):
    ids = ['wq_a', 'wkv', 'wq_b', 'index_wq_b', 'wo_a', 'wo_b', 'gate_weight',
           'shared_w1', 'shared_w2', 'routed_w1', 'routed_w2', 'lm_head']
    rows = []
    for id_ in ids:
        head = id_ == 'lm_head'
        rec = next(t for t in best['placements'] if t['block'] == ('output' if head else 'L20') and t['id'] == id_)
        tensor = next(t for t in (m['output'] if head else m['layers'][20])['tensors'] if t['id'] == id_)
        ranges = [f"[{runs[0]['start']},{runs[-1]['end']})" for runs in rec['shards']]
        rows.append([id_, ' × '.join(str(x) for x in tensor['logicalShape']), AXIS_NAMES.get(rec['axis'], rec['axis']),
                     '、'.join(ranges)])
    return table(['张量', '逻辑形状（组 × 输出 × 输入，单组省略组维）', '切分轴', '持有分片的核 [起, 止)'], rows)


def detail(m, run):
    S, res, q = run['S'], run['result'], run['qComparison']
    best, closest, search, reasons, stages = (res['best'], res['closestInfeasible'], res['search'],
                                              res['reasons'], res['stages'])
    out = [f'### 每节点 {S} 条序列', '']
    r = best or closest
    if not best:
        out += ['本次搜索没有找到可行方案。' + (reasons[0] if reasons else ''), '']
    if not r:
        return '\n'.join(out)
    if best:
        p = best['plan']
        out += [f"选择{'严格同步' if p['sync'] == 'strict' else '按依赖同步'}、{p['W']} 波次。每步每条序列解码一个 token。", '']
        slots = '，'.join(f"{'共享' if s['kind'] == 'shared' else '路由'} [{s['start']}, {s['end']})"
                         for s in best['layout']['slots'])
        group_text = (f"每条序列分到 {p['groups'][0]} 核" if len(set(p['groups'])) == 1
                      else '各序列核数为 ' + '、'.join(str(g) for g in p['groups']))
        out += [f'专家槽的核编号为 {slots}。持久 KV 缓存按序列分组存放，{group_text}。', '']
        kernel = (p.get('kernels') or {}).get('sparse_attention')
        if kernel:
            cores, block_rows = kernel['cores'], kernel['blockRows']
            stat, control = search.get('kernels'), stages.get('kernelReference')
            out += [f"稀疏 attention 每条序列最多使用 {cores} 核，每块最多 {block_rows} 行 KV，{len(m['layers'])} 层共用此配置。"
                    f"块数少于所配核数时，多出的核可执行其他工作。专用工作区最大 "
                    f"{fmt(best['capacity']['kernelScratchBytes'] / 1024, 1)} KiB/核。", '']
            workloads = {}
            for layer in best['layers']:
                op = next((o for o in layer['ops'] if o['kind'] == 'sparse_attention'), None)
                if not op or not op.get('kernel'):
                    continue
                k = op['kernel']
                key = (k['totalBlocks'], k['activeCores'], k['maxRows'])
                row = workloads.setdefault(key, {'layers': [], 'kernel': k})
                row['layers'].append(layer['id'])
            out += [table(['代表层（从 0 起）', '同类层数', '每序列 KV 块数', '实际用核/序列', '最忙核的 KV 行数'],
                          [['L' + str(w['layers'][0]), len(w['layers']), w['kernel']['totalBlocks'],
                            w['kernel']['activeCores'], w['kernel']['maxRows']] for w in workloads.values()]), '']
            if control and control.get('feasible'):
                out += [f"按相同分块内核估价，相对种子配置节省 {fmt(control['tpot'] - best['tpot'], 3)} μs"
                        f"（{fmt(100 * (control['tpot'] - best['tpot']) / control['tpot'], 2)}%），峰值每核变化 "
                        f"{signed((best['capacity']['peakCoreBytes'] - control['peakCoreBytes']) / 1e6)} MB。", '']
            if stat:
                space = ('调优空间覆盖 ' + '、'.join('W' + str(g['W']) for g in stat['grids']) +
                         ' 波次布局，按各族声明的合法配置枚举。') if stat['grids'] else ''
                out += [f"搜索比较了 {stat['candidates']} 个不同的内核与布局组合，{stat['feasibleCandidates']} 个满足容量约束。"
                        f"{space}在入围布局上交叉枚举合法配置并优化排程，再按选中配置做第二轮放置下探"
                        f"（{stat['placementRecheck']['evaluations']} 次估价"
                        f"{'，有所改进' if stat['placementRecheck']['improved'] else ''}）。", '']
                if len(stat['bestByWaves']) > 1:
                    out += [table(['波次', '该波次入选核数/序列', '行/块', '步长 μs'], [
                        [w['W'], ((w.get('kernels') or {}).get('sparse_attention') or {}).get('cores', '—'),
                         ((w.get('kernels') or {}).get('sparse_attention') or {}).get('blockRows', '—'),
                         fmt(w['tpot'], 3)] for w in stat['bestByWaves']]), '']
        out += ['下表列出第 20 层与全局输出头的实际分片。路由专家每个本地实例各占一段核。', '', placement_table(m, best), '']
    c = r['capacity']
    out += [f"每节点核内常驻权重 {fmt(c['nodeWeightBytes'] / 1e9, 3)} GB，峰值每核占用 {fmt(c['peakCoreBytes'] / 1e6, 2)} MB，"
            f"核容量 {fmt(c['coreLimitBytes'] / 1e6, 0)} MB。宿主权重份额 {fmt(c['hostWeightBytes'] / 1e9, 3)} GB。", '']
    if c.get('cacheBytes'):
        b = c['cacheBytes']
        out += ['本节点的滑窗、索引、压缩历史和压缩器状态分别占 ' +
                '、'.join(fmt(n / 1e6, 2) for n in (b['window'], b['index'], b['history'], b['state'])) + ' MB。', '']
        if c['indexSpill'] > 0:
            out += [f"其中 {fmt(c['indexSpill'] / 1e6, 2)} MB 索引溢出核内存，已计入外层容量与扫描时间。", '']
    out += [f"搜索中可改变放置的权重族有 {search['movableFamilies']} 个，波次数候选为 "
            f"{'、'.join(str(w) for w in search['allowedWaves'])}。预算上限 {search['maxEvaluations']} 次。", '']
    sched = (best or {}).get('scheduling')
    if sched and sched.get('verified'):
        out += [f"最终时刻表已检查 {sched['taskCount']} 个任务（含层边界）的依赖、核与端口互斥。固定布局下经重排从 "
                f"{fmt(sched['fixedUs'], 3)} μs 到 {fmt(best['tpot'], 3)} μs。", '']
    if q:
        out += [f"固定其余决策，只调整第 20 层 Q 的两个低秩矩阵。Q-A 按{AXIS_NAMES[q['leftAxis']]}切，"
                f"Q-B 按{AXIS_NAMES[q['rightAxis']]}切。表中时间是全网步长。", '',
                table(['Q-A 候选核组', 'Q-B 候选核组', '估算 μs', '搜索选中'], [
                    [SCOPE_NAMES[row['leftScope']], SCOPE_NAMES[row['rightScope']],
                     fmt(row['tpot'], 2) if row['feasible'] else '不可行', '是' if row['selected'] else '']
                    for row in q['rows']]), '']
    return '\n'.join(out)


def render(cfg, m, runs, report):
    blocks = [m['input']] + m['layers'] + [m['output']]

    def count(prop):
        return sum(len(b[prop]) for b in blocks)

    mode_counts = {}
    for l in m['layers']:
        key = 'SWA' if l['ratio'] == 0 else f"C{l['ratio']}A {l['mode']}"
        mode_counts.setdefault(key, []).append(l['id'])
    src = m['source']
    out = [
        '# DeepSeek-V4.1-Flash 逐张量解码规划', '',
        f"在 WSE-lite 的 {cfg['N']} 节点、每节点 {cfg['K']} 核配置上，按上下文 {m['context']} 个 token 对文本解码主干求解。"
        f"权重、层序和缓存持有关系取自 pypto-lib 提交 `{src['commit'][:12]}`。"
        f"[上游实现]({src['repo']}/tree/{src['commit']}/models/deepseek_v4_1_flash)", '',
        '（本报告由 Python 移植版 planner_py 生成。旧汇总模型一列依赖论文汇总层，尚未移植，显示为“—”。）', '',
        '## 可调稀疏 attention', '',
        attention_comparison(runs), '',
        '四种方案使用同一张解码图。内核种子配置沿用聚合 attention 方案的权重布局、缓存归属和波次，在原核组上按每块 32 行估价；调参方案再按整步时延选择配置，最后按选中配置重新下探权重放置。两列差值均以本次图上的聚合 attention 为基准。', '',
        'Q-B 投影直接向稀疏 attention 提供未旋转的 BF16 查询。attention 用当前位置的角度旋转每个头的查询尾部，再与已旋转的 KV 计算注意力。输出侧继续计逆向 RoPE。窗口 KV 在 window_publish 写缓存前旋转，索引查询沿用自己的旋转路径。', '',
        '## 跨批量布局与排程的分步对照', '',
        table(['每节点序列数', '步骤', '布局来源（序列数）', '步长 μs', '相对本批原解 Δμs', '峰值每核 MB', '索引溢出 MB/节点', '本步试算数'],
              [row for run in runs for row in stage_rows(run)]), '',
        '每条序列每步生成一个 token。先让各批量按旧算法独立搜索，再把其他批量的张量放置放进本批可用的槽分配、序列核组和波次数组合中重新估价。最后固定选中的布局，比较可行时刻表。三步的试算数依次计本批放置候选、额外的复用候选、排程优先次序。峰值内存计最满一核，MB 按 10⁶ 字节换算。', '',
        '## 严格同步基线与吞吐', '',
        table(['每节点序列数', '旧汇总模型严格同步 μs', '真实图严格同步基线 μs', '最终方案 μs', '相对真实图基线', '每节点 token/s', '独立搜索可行 / 已试候选'],
              [row_for(run) for run in runs]), '',
        '两列基线都采用等分专家槽、单波次、单 token。真实图以整批完成一个解码步的时间计 TPOT。吞吐由每步完成的序列数除以步长得到。百分比只比较同一真实图上的方案。', '',
        '## 网络清单', '',
        f"清单包含 {len(m['layers'])} 层、{count('tensors')} 条权重与常量记录、"
        f"{sum(len(l['cacheTensors']) for l in m['layers'])} 个持久缓存张量和 {count('ops')} 个逻辑算子。"
        f"路由专家的同形权重按份数记录。每条算子的依赖、向量字节数和估算 FLOP 可在清单中追踪。", '',
        table(['注意力路径', '层号（从 0 起）', '层数'],
              [[k, ', '.join(str(i) for i in ids), len(ids)] for k, ids in mode_counts.items()]), '',
        '## 搜索结果', '', *[detail(m, run) for run in runs], '',
        '## 估算口径', '',
        '芯片带宽、核算力和同步开销沿用 WSE-lite 参数。在全部核、共享专家核组、路由专家核组之间搜索放置，先调整同名权重，再尝试单层改动。搜索按每核容量筛选，并按数据依赖和资源占用排程。', '',
        '每次求解实例化同一上下文长度。DSpark 的接受率和草稿网络耗时会改变推测解码的 TPOT，本报告只给普通解码结果。', '',
        *['- ' + line for line in COST_ASSUMPTIONS + list(m['limits'])],
    ]
    if report:
        out += ['', '## 复现', '',
                '运行 `python -m planner_py.run pypto` 会生成此报告及以下文件。', '',
                f"- [逐层张量和算子清单](manifest-ctx{m['context']}.json)",
                *[f"- [每节点 {run['S']} 条序列的方案与逐算子排程](plan-S{run['S']}.json)" for run in runs], '',
                '单独复现 16 条序列的结果可运行 `python -m planner_py.run solve --net pypto --S 16 --reuse-from 4 --ctx 131072 --out plan.json`。']
    return '\n'.join(out) + '\n'


def run_tensor_planner(cmd, args, out_dir):
    over = {'net': 'pypto', 'N': int(args.get('N') or 128)}
    if args.get('no_shared'):
        over['shared'] = None
    if args.get('host'):
        over['cold'] = HOSTS[args['host']]
    cfg = default_config(over)
    manifest = build_manifest(int(args.get('ctx') or 131072))
    report = cmd == 'report'
    targets = [4, 16] if report else [int(args.get('S') or 16)]
    counts = list(dict.fromkeys(targets + [int(x) for x in (args.get('reuse_from') or [])]))
    if any(n > cfg['K'] for n in counts):
        raise ValueError(f"整数序列核组最多支持每节点 {cfg['K']} 条并行序列")
    options = {'maxEvaluations': int(args['budget'])} if args.get('budget') else {}
    scenarios = [{'ctx': uniform_ctx(S, manifest['context'])} for S in counts]
    results = solve_graph_batches(cfg, manifest, scenarios, options)
    runs = [describe_run(cfg, manifest, scenarios[i]['ctx'], results[i]) for i in range(len(targets))]
    output = render(cfg, manifest, runs, report)
    if report:
        os.makedirs(out_dir, exist_ok=True)
        write_json(os.path.join(out_dir, f"manifest-ctx{manifest['context']}.json"), manifest)
        for run in runs:
            write_json(os.path.join(out_dir, f"plan-S{run['S']}.json"), serialize_plan(cfg, manifest, run))
        with open(os.path.join(out_dir, 'report.md'), 'w', encoding='utf-8') as fh:
            fh.write(output)
    elif args.get('out'):
        write_json(args['out'], serialize_plan(cfg, manifest, runs[0]))
    sys.stdout.write(output)
    return runs
