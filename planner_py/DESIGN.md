# 算子图求解器设计文档：问题与求解思路

## 概述

算子图求解器要回答一个问题：把 DeepSeek-V4.1-Flash 的一步解码（1023 个逻辑算子、40 层）摆到一个 WSE-lite 节点的 144 个核上，怎样切权重、怎样分核、怎样排时间，才能让整批序列走完一步的时间（TPOT）最短。它是一个估算型规划器，不跑数值，只用解析代价模型给每个候选方案打分，再用启发式搜索挑出最好的方案。

项目里有三层模型：论文汇总口径（model/solve/periodic）、按张量的一层（network/layerspec），以及本文讨论的逐算子图层。逐算子图层最贴近真实网络，也是目前唯一带内核族调优的一层。

本仓库是逐算子图层的 Python 实现（包名 `planner_py`）：只用标准库，要求 Python ≥ 3.9。它由 JS 原版（`planner/*.mjs`，不在本仓库）逐模块移植而来，导出方案的重放和 S16 全量求解都与 JS 逐位一致。另外两层只有 JS 实现，没有移植（见“Python 实现说明”）。

| 模块 | 职责 | JS 原文件 |
| --- | --- | --- |
| `params.py`、`sync.py` | 机器与程序参数（`default_config()`）；层边界的固定开销、抖动和等待对端数 | `params.mjs`、`sync.mjs` |
| `manifest.py` | 从 pypto 快照（`pypto-source.json`）构建算子 DAG：张量、算子、依赖边、缓存，并与上游内核 ABI 逐一核对形状，入口 `build_manifest(ctx)` | `manifest.mjs` |
| `graphdomains.py` | 域编译：校验清单，推导每个权重的合法切分（核池 × 切轴），把跨层同形权重合并成一个搜索坐标，入口 `compile_graph`、`tensor_domains` | `graphdomains.mjs` |
| `graphcost.py` | 评估器：权重放置、内存账本、几何与流量、roofline 计价、固定顺序排程，入口 `evaluate_graph` | `graphcost.mjs` |
| `kernels.py` | 内核族注册表：族声明调优空间与计价函数，评估器和求解器都不为具体算子写特判 | `kernels.mjs` |
| `graphattention.py`、`attention_kernel.py` | `sparse_attention` 族：按 KV 块、head 分组、head\_dim 分片的 tile 级代价；`attention_kernel.py` 另含数值参考实现 | `graphattention.mjs`、`attention-kernel.mjs` |
| `dsv41.py` | C1/C2 压缩器族：整节点共享核区间的投影 + 有序 SUM 链 | `dsv41.mjs` |
| `graphsolve.py` | 搜索：结构枚举、联合种子、坐标下降、跨批量复用、内核调优两轮，入口 `solve_graph`、`solve_graph_batches` | `graphsolve.mjs` |
| `graphschedule.py` | 列表调度：核与端口的非抢占预约，多次随机化优先级试算并独立验证 | `graphschedule.mjs` |
| `graphreport.py`、`run.py` | 报告、方案导出与命令行入口（`pypto`、`solve`、`replay` 三个子命令） | `graphreport.mjs`、`run.mjs` 的算子图部分 |
| `_js.py`、`_jsmath.py` | 复现 JS 数值语义的辅助：`Math.round`、`toFixed`、整除、`Math.imul`、规范 JSON 键；V8 同款 fdlibm `log`、`pow` | 无 |
| `tests/` | `unittest` 单元测试 | `test-*.mjs` |

### 运行方式

所有命令都在仓库根目录（`planner_py/` 包的上一级）运行：

```
python3 -m planner_py.run pypto                                   # 求解 S4 与 S16，报告与方案写到 planner_py/out/pypto-attention/
python3 -m planner_py.run solve --S 16 --reuse-from 4 --out plan.json
python3 -m planner_py.run replay plan.json                        # 按导出方案的 best.plan 重新估价
python3 -m unittest discover -s planner_py/tests -t .
```

可选参数：`--N`（节点数）、`--ctx`（上下文长度，默认 131072）、`--no-shared`（不带白鹭）、`--host 1:1|1:4|1:8`（宿主配比）、`--budget`（即 `maxEvaluations`）。

作为库调用时，入口是 `evaluate_graph(cfg, manifest, plan, detail=False)` 和 `solve_graph(cfg, manifest, scenario, options)`：

```python
from planner_py.params import default_config
from planner_py.manifest import build_manifest
from planner_py.graphcost import evaluate_graph
from planner_py.graphsolve import solve_graph

cfg = default_config({'net': 'pypto'})
manifest = build_manifest(131072)
res = solve_graph(cfg, manifest, {'ctx': [131072] * 16}, {'maxEvaluations': 1024})  # 要跑几分钟
detail = evaluate_graph(cfg, manifest, res['best']['plan'], detail=True)
print(detail['tpot'])
```

`manifest.py` 在导入时读取 pypto 快照 `planner_py/pypto-source.json`，它随包一起提交，克隆后即可运行。快照记录 pypto-lib（提交 `b001a22b8c6c`）的模型配置、常量和内核签名，由 JS 仓库的 `planner/import-pypto.py` 生成，与 JS 版用的是同一份。包目录里没有这个文件时，会退而读仓库根目录下的 `planner/pypto-source.json`；两处都没有就在导入时报 `FileNotFoundError`。

## 第一部分 问题：WSE-lite 机器模型

WSE-lite 是一个没有共享内存的众核机器：128 个节点，每节点 144 个有效核，每个核只能直接读自己的 142 MB 私有 SRAM，其余数据都要走片上网络（NOC）或节点外链路搬运。所以"放在哪个核"直接决定"要传多少字节"，这是整个问题的根源。

每个节点分 4 个区（reticle），每区 36 核。消息跨区要多付一次 SIO 时延。节点之外有两级远端存储：白鹭（共享存储层）和宿主内存。求解器只对一个节点建模，128 个节点被视为对称，跨节点只出现在专家分发/合并的上行链路和层末同步上。

| 参数 | 取值 | 含义 |
| --- | --- | --- |
| N | 128 | 节点数 |
| K | 144 | 每节点有效核数（4 区 × 36 核） |
| coreMem | 142 MB | 每核私有 SRAM 容量 |
| reserveMem | 8 MB | 每核预留（栈、内核表、收件箱、通用激活） |
| memRate | 1.375 MB/μs | 每核读本地 SRAM 的速率（220 TB/s ÷ 160 核） |
| flops | 22.5 MFLOP/μs | 每核 FP8 算力（3.6 PFLOPS ÷ 160 核） |
| nocRate | 0.245 MB/μs | 每核 NOC 收信速率（7.84 TB/s ÷ 32 核） |
| sioLatency | 0.3 μs | 消息跨一次区的附加时延 |
| 白鹭 shared | 128 GB，2.56 MB/μs | 节点共享存储，放压缩历史与溢出的索引 |
| 宿主 cold | 512 GB，0.384 MB/μs | 宿主内存，放 Engram 表和再溢出的缓存 |
| 上行 uplink | 分发 0.32 MB/μs，合并 0.30 MB/μs | 节点间全对全的实测吞吐 |
| 层固定开销 fix | local 1.0、header 1.05、prop 2.5、forward 1.0、sio 0.45 μs | 每层的本地开销、报头、传播、转发、跨区（论文表 17） |
| jitter | (1, 1.0)、(6, 2.0)、(127, 7.0) μs | 等齐 n 个对端的抖动，对 ln n 插值 |

参数在 `params.py` 的 `default_config()` 里，键名沿用 JS 的驼峰写法（如 `coreMem`、`nocRate`），取自论文的 PV690 V100 DCP 口径；标"假设"的几项（如抖动中点、busyScope）是论文没给、工具补的，都可以用 `default_config(over)` 覆盖。命令行的 `--N`、`--no-shared`、`--host` 也是改这里的参数。

这组数字带来两个直接后果。第一，单核 NOC 收信速率只有本地读速的约 1/5.6，所以搬激活很贵，能本地算就本地算。第二，单核算力与读速之比约 16 FLOP/B，而解码阶段的 GEMV 只有约 2 FLOP/B，几乎所有矩阵算子都受访存限制，时间约等于"最满那个核要读的权重字节 ÷ memRate"。

## 第一部分 问题：DeepSeek-V4.1-Flash 解码算子图

输入是一张逐位置的解码 DAG：从 token ID 到 FP32 logits，40 层，1023 个逻辑算子，1461 条权重与常量记录，55 个持久缓存张量（上下文 131072 时）。`manifest.py` 的 `build_manifest(ctx)` 从 pypto-lib 快照（提交 `b001a22b8c6c`）读出模型配置和内核签名，按真实数据依赖把融合内核拆回逻辑算子，并逐个与上游 ABI 核对张量形状和精度，对不上就直接抛错。

模型的关键尺寸：hidden 5120，64 个注意力头、head\_dim 512、RoPE 64 维；q\_lora 1280、o\_lora 1024（8 组）；384 个路由专家取 top-6，外加 1 个共享专家，专家中间维 2304；词表 129280；四流超连接（HC=4）；滑窗 128 行，索引器 32 头、top-512。权重保留原生精度：注意力投影为 MXFP8（每 32 元素一个 ue8m0 scale），路由专家为 FP4 打包，部分小矩阵为 BF16。

### 每层的算子链

每层大致是一条 25 到 31 个算子的链：`hc_pre`（超连接混合 + RMS）→ Q/KV 低秩投影（`wq_a`、`wkv`、`q_norm`、`wq_b`）→ 写滑窗缓存 → 索引器（仅部分层）→ `sparse_attention` → `wo_a`（分组）、`wo_b` → `hc_post` → `hc_pre` → 门控 `gate` → `expert_dispatch` → 共享专家与路由专家各自的 w1/w3/SwiGLU/w2 → `moe_combine` → `hc_post`。第 1、14 层额外有 Engram 查表与投影，最后接 `final_norm` 和 `lm_head`。

不同层的注意力路径不同，这决定了哪些层有索引器和压缩器、要读多少缓存：

| 注意力路径 | 层号（从 0 起） | 层数 | 特点 |
| --- | --- | --- | --- |
| SWA | 0, 1 | 2 | 只有滑窗 |
| C2A full | 2, 8, 14 | 3 | 压缩比 2，自带压缩器、索引键与选择 |
| C2A reuse | 3–7, 9–13, 15–19 | 15 | 复用所属 full 层的缓存与选择结果 |
| C1A full | 20 | 1 | 压缩比 1，自带压缩器 |
| C1A reindex | 24, 28, 32, 36 | 4 | 复用缓存，但重新打分选行 |
| C1A reuse | 其余 21–39 | 15 | 复用缓存与选择 |

### 清单里每个记录带什么

- **张量**：形状、精度、字节数、`scope`（dense / sequence / routed / shared / host）、可切的逻辑轴（`output`、`input`）及每根轴的长度与对齐粒度。量化 scale 用 `shardWith` 绑定到主权重，必须同切。路由专家权重记一份并标 `copies = 384`。
- **算子**：种类（matmul、grouped\_matmul、sparse\_attention、score\_topk、dispatch、combine 等 17 种）、作用范围、所读权重、带字节数的入边、输出字节、FLOP，以及对各缓存层（window / index / history / state / host）的读写字节。
- **缓存**：每层按所有权记录滑窗、索引、压缩历史和压缩器状态的字节，复用层不重复计。

| 算子种类 | 个数 |
| --- | --- |
| matmul | 430 |
| hc\_pre、hc\_post | 各 80 |
| swiglu\_quant | 80 |
| cache\_write | 48 |
| sparse\_attention、grouped\_matmul、rms\_quant、router、dispatch、combine | 各 40 |
| rotary\_quant、score\_topk | 各 8 |
| 其他（lookup、hash、elementwise、hc\_collapse\_norm） | 9 |

清单只描述逻辑工作量，不含任何核编号、波次或 tile 大小，这些都是求解器的决策。整数哈希、排序、页表管理的指令时间没有标定。

## 第一部分 问题：决策变量

一个解就是一份可序列化、可重放的 `plan` 对象。给定每节点 S 条序列（`plan.ctx`，当前每条上下文都是 131072），求解器要决定下面五类变量：

| 变量 | plan 字段 | 取值范围 | 影响什么 |
| --- | --- | --- | --- |
| 专家槽划分 | `slotMode` | equal； proportional | 144 核切成 3 个路由槽和 1 个共享槽的方式 |
| 序列核组 | `groupMode`、`groups` | equal； expert-aligned； wave-shared； fixed | 每条序列的缓存主区间和序列级算子的计算核 |
| 同步与波次 | `sync`、`W` | strict 仅 W=1； relaxed 时 W=1..maxWaves | S 条序列分几批流水、层末等多少对端 |
| 权重切分与放置 | `placements` | 每个权重族一个 (核池, 切轴)，可按层覆盖 | 每个核常驻多少字节、算子在哪些核上跑、要不要归约 |
| 内核配置 | `kernels` | 每个内核族自己声明的网格 | 注意力与压缩器的 tile 切法、用几个核 |
| 发射顺序 | `schedule` | fixed； priority（trial + seed） | 同一布局下任务的先后 |

### 专家槽

384 个路由专家均分到 128 个节点，每节点每层 3 个本地专家，再加 1 个共享专家，所以节点被切成 4 个槽。均匀路由下每个本地路由专家平均承接 λ = N × topE / E = 2 倍于本节点序列数的 token。`equal` 把 4 槽等分（各 36 核，正好一槽一区）；`proportional` 按负载 2:2:2:1 分配，每槽至少 1 核，用最大余数法取整。

### 序列核组与波次

每条序列有一段连续的"主区间"，它的滑窗、索引和状态缓存都常驻在这段核上，注意力等序列级算子也默认在这里跑。`equal` 把 144 核等分给 S 条序列；`expert-aligned` 先给每个专家槽分序列再槽内切，保证序列不跨槽边；`wave-shared` 让不同波次的序列共用同一组核（各自的 KV 仍常驻），用容量换更宽的计算组。

W 把 S 条序列分成 W 批依次流过每一层。波次多，每波每条序列能用的核就多，不同波的算子也能交错重叠；代价是每波都要重新读一遍投影和专家权重，并付一次层边界开销。`strict` 每层末等齐全部 127 个对端；`relaxed` 只等本波实际发生路由的对端。

### 权重切分与放置

每个权重族选一个核池（`all` 全部 144 核 / `routed` 路由槽 / `shared` 共享槽）和一根切轴（`output` 按输出列切 / `input` 按归约维切）。切分按量化组对齐，用前缀和把字节精确分到各核。当前清单有 29 个可移动的权重族，每族 3 或 6 个选择。放置默认全网统一，也可以用 `L20/wq_b` 这样的键只改一层。路由专家和共享专家的权重只能放在各自的槽里；Engram 大表固定在宿主；序列级小张量（如 attn\_sink）在每个核组里复制。

### 内核配置

少数算子由 tile 级内核实现，它们的配置也是决策变量。`sparse_attention` 的配置是 `{ cores, blockRows, headParts, dimParts }`：每条序列用几个核、KV 块多少行（16/32/64/128）、头分几组、head\_dim 分几片。C1/C2 压缩器的配置是 `{ cores, pes, chunkCols }`，网格为 cores ∈ {64, 80, 128, 160}、pes ∈ {2, 4}、chunkCols ∈ {16, 32, 64}。一个配置对全网所有同族算子生效。

按这个定义，权重放置一项的全网组合数就是 29 个族各自选择数的乘积，再乘以结构、内核配置和按层覆盖，穷举不可行。

## 第一部分 问题：约束条件

约束分两类：结构合法性在计价前检查，不合法的方案直接拒绝；容量约束在放置后检查，超出的方案标为不可行并记录超出字节数（搜索在不可行方案之间按超出量排序，便于向可行区靠拢）。排程本身又带一组互斥约束。

### 结构合法性

1. 每个物理核组至少 1 核，核组不重叠且恰好覆盖 144 核；同一波的序列必须分在不同核组。
2. 1 ≤ W ≤ S；`strict` 只能单波；ceil(S / W) 不超过 K。
3. 节点核数至少要放下所有专家槽（K ≥ 本地路由专家数 + 1）。
4. 每个权重的 (核池, 切轴) 必须在它的合法域里；量化 scale 与主权重同切；切片边界落在量化组上（MXFP8 为 32 元素，INT16 配对 scale 为 64）。
5. 内核配置要过族的 `legal` 与 `fit`：例如注意力的 headParts、dimParts 必须是 2 的幂且整除头数和 head\_dim，cores 能被 headParts × dimParts 整除，切 head\_dim 时要保留完整量化组和 RoPE 配对，每波每序列的核数不超过 floor(K / ceil(S / W))。
6. 内核族自选的核区间在同一波内互不相交（整节点共享内核除外），自选的权重切片必须是该张量支持的切法，两个族不能对同一张量给出不同切法。
7. 每条序列的上下文必须与清单实例化时的上下文一致；不支持 MTP（单 token 图里没有草稿模型）。

### 容量

对每个核 i，常驻字节为：

```latex
\text{fixed}_i = w_i + p_i + \text{reserve} + \text{window}_i + \text{state}_i + \text{scratch}_i \le \text{coreMem}
```

其中 w\_i 是自由放置的权重分片，p\_i 是内核族自选切片（两本账合并一次，不重复计），window\_i 和 state\_i 是所属核组里各序列缓存按核均摊的份额（wave-shared 时一组里有几条序列就算几份），scratch\_i 是所有内核族、所有层、所有波在该核上的工作区最大值。超出即不可行。

缓存的去向是固定规则，不是搜索变量：滑窗与压缩器状态必须在核内；索引先填核内剩余空间，溢出部分进白鹭；压缩历史放白鹭（不带白鹭时先填核内）；白鹭放不下的再进宿主。宿主常驻的 Engram 表份额加上两类溢出不超过宿主容量 512 GB。

### 排程互斥

一个算子在它占用的所有核上非抢占地独占一段时间；白鹭端口、宿主端口、上行链路的分发与合并两个方向各是一个独占资源；算子必须在所有前驱完成后才能开始；每层每波有一个占核的层头（local + header）和一个不占核、只延迟后继的层尾等待（传播 + 转发 + 跨区 + 抖动）。

## 第一部分 问题：目标函数 TPOT

目标是在所有可行方案中最小化 TPOT，即本节点 S 条序列各生成一个 token 的整步时间（makespan）：

```latex
\text{TPOT}(\text{plan}) = \max_{w \in \text{waves}} \text{finish}_w
```

finish\_w 是第 w 波走完输入块、40 层和输出块、并付完最后一层层尾等待的时刻。吞吐由它派生：每节点 token/s = S × 10⁶ / TPOT。每条序列每步只解一个位置。

比较两个方案时的次序为：可行优先；都不可行时超出字节少的优先；然后比 TPOT；再比覆盖项数（同代价时保留更接近默认的放置）。内核调优阶段在 TPOT 相同时再比峰值每核内存和内核占核数。

这个目标有几个要点：

- 它是整批完成时间，不是单条序列的延迟。多波时第一波可能早得多完成，但只有最晚那一波算数。
- 一个方案的 TPOT 不是算子时间之和，而是排程后的关键路径。互不相交的核可以并行，所以放置和排程是耦合的：把两个小矩阵放到不相交的核池，单个算子变慢，整步却可能变快。
- 所有数字都是代价模型的估算值，不是实机或仿真结果。不同口径差别很大：S16 时论文汇总口径约 446 μs，逐算子图用聚合估价、不调内核约 1212 μs，注意力与压缩器改用 tile 级内核模型计价的 wse-chip 运行为 1764.93 μs。后两者同一套机器参数，差别来自计价口径，不能直接当作调优的收益或损失。

## 第二部分 思路：整体流程

求解器的思路是"便宜的解析评估 + 有界的启发式搜索"：先把清单编译成一组离散坐标，再在坐标空间里做确定性的坐标下降，每个候选方案都交给同一个评估器算出可行性和 TPOT，最后对胜出方案精排时刻表并逐项复核。

![求解流程：三个搜索阶段共用一个评估器](DESIGN-flow.png)

左列是外层流程，右侧评估器是唯一的打分入口；三个搜索阶段只改变 plan，从不绕过评估器自行估时，所以任何阶段的结果都能用序列化的 plan 重放复现。

## 第二部分 思路：域编译

域编译（`graphdomains.py` 的 `compile_graph`）把清单变成求解器能直接遍历的坐标系，并保证每个坐标的每个取值都合法。它只读清单、不改清单，结果按清单对象缓存，一次求解中上千次评估共用。

它做四件事：

1. **校验**。每个张量的字节、份数、作用范围、轴长与粒度，每个算子的字节、FLOP、访存记录，全部检查。跨块依赖（如复用层引用 full 层的选择结果）必须指向已执行的上游，这同时保证了清单顺序就是一个合法的拓扑序。
2. **区分主权重、附属权重和副本**。算子的第一个权重是主权重，它决定算子在哪些核上跑；后面的（如归一化 gamma、偏置）跟随主权重的持有核复制；序列级算子的权重在每个核组里复制；`shardWith` 的 scale 与主权重同切；宿主张量不进入搜索。只有主权重才成为搜索坐标。
3. **推导合法域**。候选是"核池 × 切轴"的笛卡尔积：专家张量只能在自己的池，其他张量可选 all/routed/shared；切轴取张量声明的轴。再用张量的 `scopes` 和各消费算子的 `split` 限制过滤。第一个候选是默认值。过滤后为空就报错，而不是留给搜索去撞。
4. **跨层绑定**。同名权重（如 40 层的 `wq_b`）合并成一个坐标，但只在各层合法域完全相同时才绑。只有部分层存在或域更窄的权重就拆成逐层坐标，不会把不支持的放置强加给某一层。

输出是 29 个可移动的权重族（每族 3 或 6 个选择）和按层累加的缓存总量。评估器（`graphcost.py`）的 `prepare` 再对每个 (张量, 选择) 预先算好分片：按量化组把轴均分到持有核，用前缀和精确分配字节，连续且份额相同的核压成一段 run。这一步也按机器和槽模式缓存，搜索时只是查表。

## 第二部分 思路：roofline 代价模型与内核族 tile 代价

评估器 `evaluate_graph(cfg, manifest, plan, detail=False)` 给一个 plan 打分，顺序是：结构校验 → 内核布局（族先选核区间和自选切片）→ 权重放置 → 内存账本与可行性 → 逐算子计价 → 排程。在 S16 的布局上，一次不带明细的评估在 Python 下约 0.1 s；JS 原版在 Node 上约 6 ms（聚合估价）到 12 ms（含 tile 级注意力），Python 整体约慢 7 倍。这决定了搜索只能承受几千次评估：S16 全量求解在 Python 下约 9 分钟，Node 约 74 秒。

### 放置与内存账本

`place` 把每个权重按选中的 (核池, 切轴) 落到具体核上，用差分数组累出每核常驻的权重字节；内核族自选的切片记在单独的 pinned 账本里。`memory` 把两本账合并，再加上预留、滑窗、状态和工作区，得到每核占用；索引先填核内余量，溢出部分进白鹭，再溢出进宿主。任何一核超过 142 MB，或宿主需求超过 512 GB，方案即不可行，不再计时。

### 每个算子的几何

`geometry` 决定算子在哪些核（lanes）上跑：被内核族认领的算子用族的核区间；序列级算子用本波各序列的核组；其他算子用主权重的持有核；没有权重的用作用范围对应的核池。矩阵按 input 轴切时，输出是各核的部分和，需要一次归约，输出视为已复制。

### 单算子的 roofline 计价

设 n 为本波序列数，perLane 是每个 lane 要处理的位置数（序列级为 1，路由专家为 n·λ，其余为 n），peak 是最满 lane 承担的份额，各项时间为：

```latex
\begin{aligned}
t_{\text{read}} &= \frac{B_{\text{weight}} + \text{perLane}\cdot B_{\text{local}}\cdot \text{peak}}{\text{memRate}} \\
t_{\text{compute}} &= \frac{\text{perLane}\cdot F\cdot \text{peak}}{\text{flops}} \\
t_{\text{net}} &= \frac{(B_{\text{recv}} + B_{\text{reduce}})\cdot \text{perLane}}{\text{nocRate}} + t_{\text{cross}} \\
t_{\text{shared}},\ t_{\text{cold}} &= \frac{B_{\text{tier}}\cdot n_{\text{total}}}{\text{rate}_{\text{tier}}} \\
t_{\text{uplink}} &= \frac{n(1-1/N)\cdot B_{\text{dispatch}}}{\text{uplink}_{\text{dispatch}}} + \frac{n(1-1/N)\cdot B_{\text{combine}}}{\text{uplink}_{\text{combine}}} \\
t_{\text{op}} &= \max(t_{\text{read}}, t_{\text{compute}}, t_{\text{net}}, t_{\text{shared}}, t_{\text{cold}}, t_{\text{uplink}})
\end{aligned}
```

各项的来源：

- **B\_weight**：算子读的每个权重取最满持有核的分片字节之和。
- **B\_recv**：每条入边的字节乘以 `remote_fraction`，即最忙的那个消费核有多少比例需要从别处收。生产者与消费者分片完全对齐时为 0，消费者需要完整输入时为 1 减去本地已有份额。分组矩阵 `wo_a` 只收它覆盖到的组。
- **B\_reduce**：按 input 轴切的 GEMV 用环形全归约，字节为 2(1 − 1/w) × 4 × 输出元素数，w 为参与核数；路由器归约 384 个打分，`hc_pre` 归约混合系数，`rms_quant` 归约平方和；未分块的注意力合并 64 × (512 + 2) 个 FP32 统计量；`score_topk` 用树形合并各核的局部 top-k。
- **t\_cross**：输入或集合通信跨区时，按次数加 0.3 μs 的 SIO 时延。
- **B\_tier**：按缓存去向的比例拆成本地、白鹭、宿主三部分；白鹭、宿主和上行两向在排程中是独占端口。
- **uplink**：只有 `dispatch`（每路由 5280 B 的分发包 × topE）和 `combine`（topE × hidden × 2 B）以及宿主查表用节点上行链路。

取各项最大值意味着假设读、算、收发可以完全重叠，这是 roofline 的乐观假设。注意力是例外：未分块时它分三段串行（收 Q 并做 RoPE → 扫描取最大值 → 输出逆旋转）。

### 内核族：tile 级计价

对少数由专门内核实现的算子，算子级公式太粗。`kernels.py` 定义了一个契约：族是一个 dict，用 `register_kernel_family` 注册，注册后冻结为只读的 `Family`，键名与 JS 版相同。族声明它认领哪些算子（`claims`）、合法配置（`legal`、`fit`）、种子与调优网格（`seeds`、`grid`、`refinements`）、每序列占几个核（`cores`、`activeCores`）、工作区（`scratch`），可选地自选核区间（`spans`）和权重切片（`slices`），最后由 `price` 返回与算子级相同结构的时间分解。评估器和求解器只通过这个契约访问族，不认识具体字段。

**sparse\_attention**（`graphattention.py`、`attention_kernel.py`，导入 `graphattention` 时自动注册）。把滑窗行和选中的压缩历史行切成 blockRows 行的 KV 块，块号循环分给 rowCores 个 worker；head 分成 headParts 组，head\_dim 分成 dimParts 片，rank = (行号 × headParts + 头组) × dimParts + 维片。时间按真实依赖串行拼接：

```latex
t = t_{\text{input}} + t_{\text{qrope}} + \underbrace{\max(t_{\text{read}}, t_{\text{compute}}, t_{\text{scanNet}}, t_{\text{shared}}, t_{\text{cold}}) + t_{\text{qk}}}_{\text{scan}} + \underbrace{\max(t_{\text{rowNet}}, t_{\text{merge}}) + t_{\text{gather}}}_{\text{merge}} + t_{\text{post}}
```

其中 t\_qk 是切 head\_dim 时 softmax 之前必须完成的 FP32 点积递归倍增归约，无法藏在扫描下面；t\_rowNet 是各行组合并 (最大值, 分母, 分子) 的树形归约；t\_gather 是把 BF16 上下文收集回每个 worker。KV 块读取按核区间与缓存主区间的实际重叠计算本地和 NOC 字节。只有按行切分（team = 1）有可移植数值内核实现，其余配置标为 estimateOnly。

**dsv41 C1/C2 压缩器**（`dsv41.py`，需调用 `register_dsv41_c1_compressor()`、`register_dsv41_c2_compressor()` 显式注册，默认求解不启用）。整节点共享核区间（`spanPolicy: 'shared'`），权重沿 K 切到 cores 个核上（`scope: 'kernel'`）。每次调用处理 8 行，时间为 invocations × (激活接收 + max(权重读, 投影计算, 有序 SUM 链) + 行主核复制)，调用次数为 ceil(序列数 / 8)（C2 为 ceil(序列数 / 4)）。

## 第二部分 思路：坐标下降搜索

搜索（`graphsolve.py`）是确定性的坐标下降加联合种子：先在少量结构上定下起点，再一次只改一个权重族的放置，有改进就立即采纳。所有评估按 plan 的规范键（核组、槽模式、同步、W、排序后的放置与内核配置）去重，预算按不同评估数计。同样的输入永远得到同样的结果，Python 实现与 JS 原版走出逐位相同的搜索路径。

`options` 沿用 JS 的驼峰键名，常用的有：`maxEvaluations`（默认 1024）、`maxWaves`（默认 4）、`scheduleTrials`（默认 200）、`seedPlans`（跨批量复用的捐赠方案）、`kernelScreen`（`'aggregate'` 或 `'tiled'`）、`kernelTuning`（设为 False 跳过阶段三）。

全流程分三个阶段。

### 阶段一：单批量独立搜索（solve\_independent）

1. **枚举结构**。结构 = 槽模式（equal / proportional）× 同步与波次（strict W=1，relaxed W=1..4）× 核组方案（equal，与之不同时加 expert-aligned，W>1 时加 wave-shared）。每个结构先用全默认放置评估一次，取最好的作为领先者。
2. **联合种子**。在领先结构上，对每个核池取值和每个切轴取值，把所有支持它的权重一起移过去（例如"全部改到共享槽""全部改按 input 切"）。这一步让相互耦合的矩阵有机会一起变，跳出单坐标移动看不到的局部最优。
3. **权重族坐标下降**。在 29 个族之间轮询：第一轮给每个族试它的第一个替代选择，第二轮试第二个，以此类推，这样预算被截断时每个族都已经试过。每个移动都从当前领先者出发，变好就更新领先者。一遍走完后，把当前放置套到所有结构上重新评估（放置变了，最优的波次和核组可能也变），然后再走一遍；某遍没有改进就停。预算不足时留出尾部给结构复查。
4. **按层覆盖**。用剩余预算的约 1/8，尝试只改某一层的某个权重。按层类型（注意力路径 + 权重集合）分组，先轮遍不同类型的代表层再回头试同类的其他层，层内先试最大的权重。

比较顺序为：可行 > 超出字节少 > TPOT 小 > 覆盖项少。不可行的方案也参与排序，所以从不可行起点出发也会先向"超得少"的方向走。

### 阶段二：跨批量复用与排程细化（refine\_batch）

对多个批量（例如 S4 与 S16）分别做完阶段一后，把其他批量的最优放置当作候选，套到本批量的所有结构上重新评估；只搬放置，槽、核组、波次和容量都按目标批量重建。历史报告里 S16 就是借 S4 的放置从 1430.1 降到 1416.5 μs。随后固定布局，用列表调度试 200 种优先级（见下一节）。

### 阶段三：内核调优（tune\_kernels）

有内核族认领算子时才进入。阶段一默认用算子级公式给注意力定价（`kernelScreen: 'aggregate'`），也可以从一开始就用族的种子配置（`'tiled'`）。

- **Round A**：先在聚合解的布局上用种子配置定一个对照。然后对各族做坐标下降：依次扫一个族的全部合法网格（注意力是 cores × blockRows），再扫它的细化空间（注意力是 2 的幂的 headParts × dimParts），保留前面族的改进。对阶段一、二的胜出放置 × 每个结构，试种子、裁剪后的当前最优配置和网格两端与中点；再给每个 W 的领先者各扫一遍网格，因为一个波次数可能在缓存主区间宽度下不占优势，却能借到空闲序列的核而反超。入围者再做完整的排程搜索。
- **Round B**：tile 内核的时间取决于它的核区间与权重、缓存的位置关系，所以固定 Round A 胜出的内核配置，从胜出方案出发重做一遍阶段一（预算 max(8, min(96, maxEvaluations/8))）。若放置变好，就在新放置上再扫一遍内核网格。

内核阶段在 TPOT 相同时依次比峰值每核内存和族的 `order`（注意力为占核数，压缩器为与部署默认值的偏差）。

## 第二部分 思路：列表调度

排程把每个算子的时长和占用的资源变成一张时刻表。搜索里的绝大多数评估只用快速的固定顺序排程，最终方案才用列表调度做多次试算。

### 固定顺序排程（graphcost.py 的 schedule）

按 块 → 波 → 清单拓扑序 发射。每个算子的开始时刻 = max(所有前驱完成, 它的每个核空闲, 它用到的端口空闲)，结束后把这些核和端口标为忙到结束时刻。资源包括 144 个核和 4 个端口：白鹭、宿主、上行分发、上行合并。不相交的核自然并行，不同波的算子也可以交错。

每层每波前后各插一个边界任务：层头占用该波涉及的核 local + header = 2.05 μs；层尾不占核，只把本波的下一层延后 prop + forward + sio + jitter(对端数)。strict 时对端数为 127，抖动 7 μs；relaxed 时取本波 n 个位置、每个去 top-6 专家时期望触及的节点数：

```latex
\text{peers}(n) = \min\Big(N-2,\ \max\big(1,\ N\,(1-(1-1/N)^{\,\text{topE}\cdot n})\big)\Big)
```

抖动在 (1, 1.0)、(6, 2.0)、(127, 7.0) 三个标定点之间对 ln n 线性插值。这就是 relaxed 与多波次的主要收益来源之一。

### 优先级列表调度（graphschedule.py）

需要精排时，固定顺序排程把每个算子记为一个任务（带父子关系、时长、资源集合），S16 两波时约 2134 个任务。核按所有 lane 端点切成若干段，同一段内的核总是被同一批任务占用，所以按段预约即可，资源数远小于 144。

调度器每步从就绪队列中挑一个任务，得分为：

```latex
\text{score} = t_{\text{earliest}}\cdot a - \text{tail}\cdot b + \text{block}\cdot c + \text{wave}\cdot d + \text{noise}\cdot u
```

t\_earliest 是它在前驱和资源都就绪后最早能开始的时刻，tail 是它到终点的最长依赖链长度（关键路径优先）。第 1 到 6 次试算用固定权重，之后由带种子的 LCG（`RandomStream`，用 `Math.imul` 语义保证与 JS 同序列）随机生成权重、块/波偏置和打破平局的噪声。固定顺序结果始终作为第一个入围者，只有严格更短才替换，所以精排不会变差。胜出的策略只记 `{ policy: 'priority', trial, seed }`，重放时跑这一次即可。

每张时刻表最后都交给 `verify` 独立复核：按开始时刻重放，检查没有任务早于前驱完成、没有两个任务同时占用同一资源、结束时刻与声称的 makespan 一致。实测中优先级精排相对固定顺序几乎没有收益（S4 为 0，S16 为 4.5 μs）。

## 第二部分 思路：验证

验证只保证"代价模型自洽、结果可重放"，不保证"估算值等于实机时间"。后者要靠仿真或实测标定，目前还没有做。

| 层次 | 检查内容 | 位置 |
| --- | --- | --- |
| 清单 | 每个张量的形状与精度对照 pypto 内核签名；QKV 打包字节、缓存各层字节与 ABI 一致 | `manifest.py` 的 `attach_native_bindings`、`attach_cache_tensors` |
| 域编译 | 字段合法、依赖指向已执行算子、scale 与主权重的轴/长度/粒度一致、每个权重至少有一个合法切分 | `graphdomains.py` |
| 评估 | 结构与内核配置在计价前拒绝；内核族的核区间与切片不合法时抛出带族名的错误；可行方案的 TPOT 必须是正的有限数 | `graphcost.py`、`kernels.py` |
| 排程 | 依赖、核与端口互斥、makespan 独立复核；精排不得比输入时刻表更差 | `graphschedule.py` 的 `verify`、`graphsolve.py` 的 `refine_batch` |
| 重放 | 序列化的 plan 重新评估，TPOT 与 JS 重放同一方案的结果逐位相同（JS 的 `out/pypto/plan-S16.json` 里存的 1412.01 μs 是旧值，现行 JS 与 Python 重放都得 1217.75 μs） | `python3 -m planner_py.run replay <plan.json>` |
| 单元测试 | 图、求解器、注意力代价与搜索、dsv41 C1/C2、内核族核区间与权重切片等 57 项测试，11 个文件与 JS 的同名 `test-*.mjs` 对应；JS 的 `test-periodic` 属于论文层，`test-kernelgen` 因 `kernelgen.mjs` 尚未实现，都没有移植 | `planner_py/tests/test_*.py` |
| 数值参考 | 注意力的数值参考实现（`run_attention_kernel`）与代价模型使用同一套循环分块；按行切分的 C++ 内核 `attention_smoke.cpp` 可编译，但它在 JS 仓库的 `planner/kernels/` 里，不在本仓库 | `attention_kernel.py` |
| 跨语言 | Python 与 JS 逐位一致：各导出方案重放、逐算子起止时间的详细结果 JSON 深比较，以及 S16 全量求解（最优 1764.9282760105837 μs、各阶段 TPOT、内核参数、1024 次评估）全部相同 | `replay` 子命令与 JS 输出对比 |

Python 实现要做到逐位一致并不容易。V8 的 `Math.log`、`Math.pow` 基于 fdlibm，末位与 glibc 不同，而搜索是"严格更小才替换"，一个末位差异就会改变搜索路径。因此 `_jsmath.py` 重写了 fdlibm，`_js.py` 模拟了 `Math.round`、`toFixed`、整除、`Math.imul` 等语义。这也说明搜索结果对浮点细节敏感，在近乎平局的候选之间，"最优"的归属并不稳健。

## 当前结果与已知局限

S16 上目前最好的估算是 1764.93 μs（wse-chip 运行，每节点约 9066 token/s）：8 个 18 核组、2 波、relaxed，注意力每序列 16 核、KV 块 64 行、head 4 组 × head\_dim 2 片，峰值每核 110.16 MB。若只用已有数值实现的按行切分注意力，最好为 1939.95 μs。这些结果来自 JS 版的 wse-chip 运行（报告在 JS 仓库的 `out/wse-chip/report.md`，导出方案也不在本仓库）；用 `replay` 子命令重放这些方案，Python 得到逐位相同的 TPOT。

| 方案 | 核组 × 核/组 | 波次 | 注意力核/序列 | KV 行/块 | head × dim 分片 | TPOT (μs) | 峰值 MB/核 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 混合切分 | 8 × 18 | 2 | 16 | 64 | 4 × 2 | 1764.92 | 110.16 |
| 只扩展 head 并行 | 8 × 18 | 2 | 16 | 64 | 8 × 1 | 1773.03 | 110.23 |
| 按行切分（有数值内核） | 16 × 9 | 1 | 8 | 16 | 1 × 1 | 1939.95 | 110.24 |

代码评审发现以下局限，前三条会让结果偏乐观或让搜索偏向特定解：

1. **集合通信只按带宽计，没有逐跳时延。** 环形归约、树形合并和收集都只用"字节 ÷ nocRate"计时，只在跨区时加 0.3 μs。w 个核的环形归约实际要走 2(w − 1) 步，每步都有固定时延；每层约 31 个算子里有 28 个不到 1 μs，这部分时延很可能占主导。后果是结果偏乐观，并且搜索偏向宽切（切得越宽每核读得越少，归约却没有变贵）。
2. **没有建模 NOC 链路争用。** 每个核的收信按独立的 nocRate 计，多个算子或多个波同时走同一条链路、跨区 SIO 带宽、二维网格上的路径长度都没有计入。排程只对核和 4 个端口做互斥，并行的算子之间不会抢带宽。
3. **roofline 的完全重叠假设。** 读、算、收发取最大值，假设它们完全重叠；实际内核往往只能部分重叠。注意力族已按依赖串行拼接，其他算子没有。
4. **搜索没有下界，并且很快收敛。** 坐标下降在约 2.5k 次评估处收敛（S16 聚合估价、不调内核时约 1212 μs；全量 wse-chip 运行为 1764.93 μs）。默认预算 1024 会截断，但结果相同；另加 2.9k 次随机扰动也没有改进。这说明在当前邻域下已到局部最优，但不知道离全局最优还有多远：求解器没有任何下界（例如"全部权重字节 ÷ 节点总读速"或关键路径下界）来评估最优性间隙。
5. **优先级精排几乎无收益。** 固定发射顺序已接近所有试算的最好值，说明在当前代价模型下算子链基本是串行的关键路径。
6. **标定与口径。** 机器参数取自论文，部分为假设；整数哈希、top-k 排序、页表管理的指令时间未标定；只支持所有序列同一上下文、单 token（不含 MTP）；注意力除按行切分外的配置都是 estimateOnly；JS 版 `out/wse-chip/` 的结果没有对应的生成脚本。

若要收紧这些局限，最直接的一步是给集合通信加上 α–β 模型（每步固定时延 α 加字节 ÷ 带宽），并给出一个简单的读带宽下界，用来报告每个解的最优性间隙。

## Python 实现说明

### 怎样做到与 JS 逐位一致

- **数学函数**。`_jsmath.py` 逐位移植了 V8（Node 22）的 fdlibm `Math.log`、`Math.pow`。`sync.py` 的抖动插值和等待对端数都用它，而不用 Python 的 `math.log`、`math.pow`（glibc 版本偶尔差一个末位）。
- **JS 语义**。`_js.py` 模拟了 `Math.round`（.5 向正无穷取整）、`toFixed`、整数除法、`Math.imul`、`Number.isSafeInteger`，以及与 `JSON.stringify` 相同的规范键。搜索的去重键和平局次序都依赖这些键。
- **命名**。函数名改为 Python 的蛇形写法（`evaluateGraph` → `evaluate_graph`），但 plan、配置、`options` 和内核族契约里的键名都与 JS 相同（`slotMode`、`maxEvaluations`、`activeCores` 等），所以 JS 导出的方案可以直接交给 Python 重放。
- **错误类型**。JS 的 `RangeError` 对应 Python 的 `ValueError`。
- **排序**。跨批量复用里捐赠方案的平局，JS 用 `localeCompare` 打破，Python 用码位序；放置键只含 ASCII，结果相同。

### 没有移植的部分

- 论文汇总层（model/solve/periodic/schedule）和逐张量层（network/layerspec）没有移植。报告里 paper 列显示“—”，导出 JSON 的 `paperStrictSingleToken` 为 null；`solve` 子命令只支持 `--net pypto`。
- JS 的论文数字校验 `validate.mjs`、flash 口径报告 `flashreport.mjs`、示例脚本 `example-*.mjs`、测试 `test-periodic` 与 `test-kernelgen`，以及 C++ 数值内核 `planner/kernels/`。

### 性能

Python 约为 Node 速度的 1/7：单次评估约 0.1 s，S16 全量求解约 9 分钟（Node 74 秒）。全量求解适合在后台跑；调试时可以用 `--budget` 或 `maxEvaluations` 缩小预算，或在 `options` 里设 `kernelTuning: False` 跳过阶段三。

## 附：清单的张量级 IR 与 MLIR 表达

求解器的输入是 `build_manifest()` 生成的清单。清单里激活只是带字节数的边，算子只有种类标签和预先算好的 FLOP、字节，只有权重是一等张量（带可切轴、轴长、粒度、`scope`、`copies`、`shardWith`）。`planner_py/examples/` 把同一份清单写成张量级 IR，方便对照真实网络，也作为以后接模型前端时的格式草案：

| 文件 | 内容 |
| --- | --- |
| `tensor_ir_demo.py` | 最小前端：把 MLIR 风格的文本 IR 降级成清单再求解。DeepSeek L0 的 `wq_a`、`wq_b` 降级后与手写记录逐字段一致；另带一个 28 层稠密模型的例子 |
| `deepseek_ir.py` → `deepseek_v41_flash_decode_ir.txt` | 整个实例（input、40 层、output）的 IR 序列，983 条语句 |
| `deepseek_mlir.py` → `deepseek_v41_flash_decode.mlir` | 同一实例的 MLIR 模块，可以被 MLIR 解析和验证 |

MLIR 模块的写法：

- 权重是 `ml_program.global`，`#ml_program.extern` 表示数据由运行时提供；KV 缓存是 `mutable` 全局量，标 `dsv4.tier`。
- 算子放在自定义方言 `dsv4` 里。方言没有注册，所以用 MLIR 的通用格式 `"dsv4.matmul"(...) {...} : (...) -> ...`。
- 量化值拆成载荷（f8E4M3FN，路由专家是 f4E2M1FN）和缩放（f8E8M0FNU）两个张量，缩放的 SSA 名字加 `.s` 后缀。
- 写缓存的算子返回更新后的缓存，读缓存的算子直接用这个值，所以算子之间经由缓存的先写后读依赖都是显式的 SSA 边。
- 每块一个函数（`@input`、`@layer_0` … `@layer_39`、`@output`），由 `@decode_step` 依次调用；跨层复用的值（源层的压缩缓存和选中行、L20 给 reindex 层的候选集与索引缓存）走参数和返回值。
- 路由支路用自然形状 `[6, …]`。清单里每个路由只记一次，所以核对时这部分字节除以 6。

权重全局量上的切分标注，就是“权重切分与放置”一节的决策空间：

| 标注 | 含义 | 对应的清单字段 |
| --- | --- | --- |
| `dsv4.split = {output = {dims, grain}, input = {dims, grain}}` | 只有列出的轴能切。`dims` 是该轴对应的张量维，多维时按行优先合成一个轴，几维不相邻时是分组矩阵（如 `wo_a` 的 `[0, 2]`，8 组 × 1024）；`grain` 是最小切片；`used` 表示轴尾有填充 | `axes`、`dims`、`grain`、`logicalShape` |
| `dsv4.copies = 384` | 路由专家的第 0 维是 384 个独立专家，每个专家按同一根轴各自切 | `copies` |
| `dsv4.scope` | routed、shared 只能放进对应的专家槽；未标的稠密权重可放 all、routed 或 shared 核池；host 留在宿主，不切 | `scope` |
| `dsv4.shard_with = @载荷` | 缩放与载荷同切 | `shardWith` |
| `dsv4.replicate_with = @主权重` 或 `"seq"` | 小向量不单独切：前者在持有主权重切片的每个核上放一整份，后者在每个核上放一整份（供按序列执行的算子使用） | 由算子的权重顺序和 sequence 作用范围推出（`graphdomains`） |

KV 缓存按字节均摊到序列所在的核组，不是切分决策，所以只标层级。整个实例有 1461 个权重全局量：637 个有自己的切分（跨层合并成 29 个搜索坐标），452 个缩放跟随载荷，370 个小向量整份复制，2 个 Engram 表留在宿主。

两个生成脚本都会逐条核对：每个算子的结果字节、按生产者分组的入边字节、输入总字节、权重列表和缓存层级都与清单一致。切分标注另做反向核对：只读 MLIR 文本，把每个权重的轴、轴长、粒度、副本数、输出元素数、分组结构和跟随关系反推回来，再按 `graphdomains` 的规则重建决策域，与求解器的结果比较。装了 MLIR 的 Python 绑定（如 `pip install iree-base-compiler`）时，`deepseek_mlir.py` 还会解析并验证整个模块，并确认 MLIR 读出的属性与脚本解析的一致。

这些 IR 目前是由清单生成的，还不是前端。要从真实模型的 IR 生成清单，还需要补上部署语义（scope、缓存层级、专家）、op 到算子种类的映射、非矩阵乘算子的 FLOP 规则，以及符号维的绑定。
