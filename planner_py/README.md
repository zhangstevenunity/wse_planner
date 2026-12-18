# planner_py：图求解器的 Python 移植

`planner/` 中逐算子图求解器（pypto 层）的纯 Python 实现，只用标准库（Python ≥ 3.9）。
原 `.mjs` 文件未改动；`pypto-source.json` 随包附带（与 `../planner/` 里那份相同），包内没有时才读 `../planner/` 里那份。

## 对应关系

| Python | JS |
|---|---|
| `params.py` `sync.py` | params.mjs（仅 defaultConfig 等）、sync.mjs |
| `manifest.py` `graphdomains.py` | manifest.mjs、graphdomains.mjs |
| `kernels.py` `attention_kernel.py` `graphattention.py` `dsv41.py` | 内核族注册表与 sparse_attention / dsv41 C1、C2 |
| `graphcost.py` `graphschedule.py` `graphsolve.py` | graphcost.mjs、graphschedule.mjs、graphsolve.mjs |
| `graphreport.py` `run.py` | graphreport.mjs、run.mjs 的 pypto 部分 |
| `_js.py` `_jsmath.py` | JS 语义辅助（Math.round、toFixed、整除、imul……）与 V8 的 fdlibm log/pow |

## 用法（在 `planner_py/` 的上一级目录运行）

```
python3 -m planner_py.run pypto --S 16                 # 同 node planner/run.mjs pypto
python3 -m planner_py.run solve --S 16 --reuse-from 4 --out plan.json
python3 -m planner_py.run replay planner/out/wse-chip/plan-mixed.json   # 重算已导出方案
python3 -m unittest discover -s planner_py/tests -t .
python3 -m planner_py.examples.tensor_ir_demo                  # 张量级 IR → manifest → 求解的小例子
python3 -m planner_py.examples.deepseek_ir ir.txt              # 整个实例的张量级 IR 序列，逐条与 manifest 核对
python3 -m planner_py.examples.deepseek_mlir decode.mlir       # 同一实例的 MLIR 表达（含权重切分标注）
```

库调用：`evaluate_graph(cfg, manifest, plan, detail)`、`solve_graph(cfg, manifest, scenario, options)`，
options 沿用 JS 的驼峰键名（maxEvaluations、scheduleTrials、seedPlans……）。

## 与 JS 的一致性

- 回放 out/wse-chip/plan-mixed/head/rows、out/pypto-attention/plan-S4/S16、out/pypto/plan-S16：TPOT 逐位相同，
  详细结果（每个算子的起止时间）JSON 深比较 0 差异。
- `solve --S 16 --reuse-from 4` 全流程：最优 1764.9282760105837 μs、各阶段 TPOT、内核参数、1024 次评估全部相同。
- 为做到逐位一致，Math.log / Math.pow 用 V8 同款 fdlibm 重写（glibc 末位会差 1 ulp，进而改变搜索路径）。

## 已知差异

- 纸面汇总层（model/solve/periodic/schedule）与逐张量层（network/layerspec）未移植：报告里 paper 列显示“—”，
  导出 JSON 的 `paperStrictSingleToken` 为 null。
- JS 中 RangeError 对应 Python 的 ValueError。
- 捐赠方排序用码位顺序代替 localeCompare（键均为 ASCII，结果相同）。
- 速度约为 Node 的 1/7：S16 全量求解约 9 分钟（Node 74 秒），单次评估约 0.1 s。
- out/pypto/plan-S16.json 里存的 1412.01 μs 是旧值，现行 JS 与 Python 都得 1217.75 μs。
