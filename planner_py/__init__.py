"""WSE-lite 解码规划器的 Python 移植（算子图求解器部分）。

与 ../planner/*.mjs 一一对应，仅依赖标准库。模块：
  params         机器与程序参数（params.mjs）
  sync           同步与抖动（sync.mjs）
  manifest       DeepSeek-V4.1-Flash 解码清单（manifest.mjs）
  graphdomains   清单编译与切分域（graphdomains.mjs）
  kernels        内核族注册表（kernels.mjs）
  attention_kernel / graphattention   稀疏 attention 内核与代价（attention-kernel.mjs / graphattention.mjs）
  dsv41          dsv41 压缩器内核族（dsv41.mjs）
  graphschedule  列表调度（graphschedule.mjs）
  graphcost      逐算子估价（graphcost.mjs）
  graphsolve     放置、波次与内核搜索（graphsolve.mjs）
  graphreport    报告与方案导出（graphreport.mjs）
  run            命令行入口
"""
