"""机器时序假设（sync.mjs 的移植）。"""
from . import _jsmath as jsmath  # V8 的 fdlibm log/pow，保证与 JS 逐位一致


def fix_parts(cfg):
    f = cfg['fix']
    busy = f['local'] + f['header']
    net = f['prop'] + f['forward'] + f['sio']
    return {'busy': busy, 'net': net, 'total': busy + net}


def jitter(cfg, n):
    """按远端对端数做对数线性插值。"""
    pts = cfg['jitterPts']
    x = max(1, n)
    if x <= pts[0][0]:
        return pts[0][1]
    i = 1
    while i < len(pts) - 1 and x > pts[i][0]:
        i += 1
    n0, j0 = pts[i - 1]
    n1, j1 = pts[i]
    return j0 + (j1 - j0) * jsmath.log(x / n0) / jsmath.log(n1 / n0)


def wait_set(cfg, positions):
    """论文的均匀路由估计：全局屏障保留 N-1 个对端。"""
    N = cfg['N']
    n = N * (1 - jsmath.pow(1 - 1 / N, cfg['model']['topE'] * positions))
    return min(N - 2, max(1, n))
