"""命令行入口（run.mjs 中算子图口径部分的移植）。

  python -m planner_py.run pypto                         逐张量求解，比较 4/16 条序列，写到 planner_py/out/pypto-attention/
  python -m planner_py.run solve --net pypto --S 16 --reuse-from 4 --out plan.json
  python -m planner_py.run replay plan.json              按导出方案的 best.plan 重新估价（核对与 JS 一致）
      可选：--N 128  --ctx 131072  --no-shared  --host 1:8  --budget 1024
"""
import argparse
import json
import os
import sys

from .graphreport import run_tensor_planner
from .graphcost import evaluate_graph
from .manifest import build_manifest
from .params import default_config

HERE = os.path.dirname(os.path.abspath(__file__))


def replay(paths, ctx):
    manifest = build_manifest(ctx)
    for path in paths:
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
        plan_holder = data.get('best') or data.get('closestInfeasible')
        cfg = default_config(dict(data.get('machine') or {}, net='pypto'))
        r = evaluate_graph(cfg, manifest, plan_holder['plan'], detail=True)
        stored = plan_holder.get('tpot')
        print(f"{path}: 重放 TPOT = {r['tpot']!r} μs（文件记录 {stored!r}）")


def main(argv=None):
    parser = argparse.ArgumentParser(prog='python -m planner_py.run', description='WSE-lite 算子图求解器（Python 版）')
    parser.add_argument('cmd', choices=['pypto', 'solve', 'replay'])
    parser.add_argument('files', nargs='*')
    parser.add_argument('--net', default='pypto')
    parser.add_argument('--S')
    parser.add_argument('--ctx')
    parser.add_argument('--N')
    parser.add_argument('--host')
    parser.add_argument('--no-shared', dest='no_shared', action='store_true')
    parser.add_argument('--budget')
    parser.add_argument('--reuse-from', dest='reuse_from', action='append')
    parser.add_argument('--out')
    args = parser.parse_args(argv)
    if args.cmd == 'replay':
        replay(args.files, int(args.ctx or 131072))
        return
    if args.cmd == 'solve' and args.net != 'pypto':
        parser.error('Python 版目前只移植了算子图口径（--net pypto）')
    run_tensor_planner('report' if args.cmd == 'pypto' else 'solve', vars(args),
                       os.path.join(HERE, 'out', 'pypto-attention'))


if __name__ == '__main__':
    main()
