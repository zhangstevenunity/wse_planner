"""WSE-lite 解码规划器 —— 参数（params.mjs 的移植）。

单位：字节（B）、微秒（us）、FLOP。数值取自论文（PV690 V100 DCP 口径）。
注释里标「假设」的是论文没给、本工具补的，都可以在 default_config(over) 里覆盖。
"""
import copy

KB = 1e3
MB = 1e6
GB = 1e9


def deep_merge(base, over):
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = deep_merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


_BASE = {
    # ---------- 机器 ----------
    'N': 128,                 # 节点（芯片）数
    'K': 144,                 # 每节点有效工人（核）数
    'regions': 4,             # 每节点的区（reticle）数
    'coresPerRegion': 36,     # 每区有效核数
    'coreMem': 142e6,         # 每核私有内存
    'memRate': 1.375e6,       # 每核私有内存读速：220 TB/s ÷ 160 核
    'flops': 22.5e6,          # 每核算力：3.6 PFLOPS ÷ 160 核（FP8）
    'nocRate': 245e3,         # 每核 NOC 收信速率：7.84 TB/s ÷ 32 核
    'sioLatency': 0.3,        # 消息跨一次区的附加时延
    'shared': {'bytes': 128e9, 'rate': 2.56e6},   # 白鹭；None = 不带白鹭
    'cold': {'bytes': 512e9, 'rate': 0.384e6},    # 宿主内存
    'uplink': {'nominal': 896e3, 'dispatch': 320e3, 'combine': 300e3},
    # 每层固定开销（论文表 17）
    'fix': {'prop': 2.5, 'local': 1.0, 'header': 1.05, 'forward': 1.0, 'sio': 0.45},
    # 等齐 n 个远端对端的抖动：(n, us) 标定点，对 ln n 线性插值/外推。「假设」
    'jitterPts': [[1, 1.0], [6, 2.0], [127, 7.0]],
    'waitModel': 'wave',
    'busyScope': 'involved',
    'reserveMem': 8e6,
    'stagingSlots': 2,
    'hitLocality': 1,
    'noSharedAttendPenalty': 1.2,
    'projSplit': 0.5,
    'mtpDedup': True,
    # ---------- 网络口径 ----------
    'net': 'paper',
    'flash': {'template': 'mean'},
    # ---------- 程序（DeepSeek V4.1 Flash，论文第 4、5 节）----------
    'model': {
        'L': 40, 'E': 384, 'topE': 6, 'inter': 2304, 'H': 5120, 'vocab': 130000,
        'wAttn': 0.8e8, 'wIndexer': 0.14e8, 'wGate': 0.02e8,
        'wExpert': 3 * 5120 * 2304,
        'wHead': 130000 * 5120,
        'fProj': 0.19e9, 'fAttn': 0.07e9, 'fScanRef': 0.27e9, 'ctxRef': 131072,
        'fExpert': 2 * 3 * 5120 * 2304,
        'fHead': 2 * 130000 * 5120,
        'fPaperTotal': 1.03e9,
        'kvB': 576, 'idxB': 32, 'window': 128, 'topk': 512, 'page': 128,
        'act': {
            'h': 10240, 'qLatent': 3100, 'q': 73728, 'topkCand': 4096,
            'partial': 65664, 'headGroup': 8192, 'expIn': 10240, 'expOut': 10240,
        },
        'mtp': {'p': 8, 'a': 4.5},
    },
}


def default_config(over=None):
    return deep_merge(copy.deepcopy(_BASE), over or {})


# 三种宿主配比（论文表 3）
HOSTS = {
    '1:1': {'bytes': 512e9, 'rate': 0.384e6},
    '1:4': {'bytes': 128e9, 'rate': 0.256e6},
    '1:8': {'bytes': 96e9, 'rate': 0.112e6},
}


def uniform_ctx(S, c):
    return [c] * S
